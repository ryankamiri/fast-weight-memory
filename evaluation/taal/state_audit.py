from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import TypedDict

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
from jaxtyping import Float, Int, Shaped
import torch
from transformers import AutoTokenizer
import yaml

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from architectures.taal.qwen.configuration import TaalQwen3Config
from architectures.taal.qwen.state import NeuralMemoryStates, TaalModelState
from architectures.titans.state import NeuralMemoryState
from evaluation.scoring import grouped_score_summary, score_logits
from evaluation.storage import append_result, ensure_manifest, read_results
from evaluation.taal.prefix_store import PrefixStore, PrefixTrace, checkpoint_fingerprint
from evaluation.taal.lifecycle import lifecycle_boundaries, lifecycle_stores, save_lifecycle_prefixes
from evaluation.taal.query_write_replay import QueryWriteReplay
from evaluation.taal.read_cross import ReadCrossReplay
from evaluation.taal.read_acquisition import FinalReadReplay, assert_same_state, evolve_shadow_writer
from evaluation.taal.interventions import (
    AUDIT_CONDITIONS,
    MemoryComponentSources,
    audit_conditions,
    compose_memory_states,
    donor_label_scores,
    memory_execution_controls,
    validate_component_boundary,
)
from evaluation.taal.trace_contract import TraceComparison, TraceEpisode
from evaluation.taal.trace_export import (
    TaalTraceExporter,
    TaalTraceRecorder,
    make_trace_tokens,
    trace_greedy_prediction,
)
from utils.seed import seed_everything
from training.taal_timing import TaalEvaluationTimings, TaalKernelSampler


class StateAuditExample(TypedDict):
    example_id: str
    fact_id: int
    answer: str
    condition: str
    query_variant: str
    input_ids: list[int]
    final_query_position: int
    target_token_id: int
    candidate_token_ids: list[int]


def _map_optional(
    value: Shaped[torch.Tensor, "B *axes"] | None, transform
) -> Shaped[torch.Tensor, "B_out *axes"] | None:
    return None if value is None else transform(value)


def map_neural_state(state: NeuralMemoryState, transform) -> NeuralMemoryState:
    """Apply one tensor transform while preserving the recurrent state structure."""
    return NeuralMemoryState(
        weights={name: transform(value) for name, value in state.weights.items()},
        momentum={name: transform(value) for name, value in state.momentum.items()},
        pending_gradient=(
            None
            if state.pending_gradient is None
            else {
                name: transform(value)
                for name, value in state.pending_gradient.items()
            }
        ),
        pending_input_sum=_map_optional(state.pending_input_sum, transform),
        pending_count=state.pending_count,
        query_conv_history=_map_optional(state.query_conv_history, transform),
        key_conv_history=_map_optional(state.key_conv_history, transform),
        value_conv_history=_map_optional(state.value_conv_history, transform),
    )


def clone_memory_states(
    memory_states: NeuralMemoryStates,
    device: torch.device | str | None = None,
) -> NeuralMemoryStates:
    def clone(value: Shaped[torch.Tensor, "*axes"]) -> Shaped[torch.Tensor, "*axes"]:
        value = value.detach()
        if device is not None:
            value = value.to(device)
        return value.clone()

    return {
        layer_index: map_neural_state(state, clone)
        for layer_index, state in memory_states.items()
    }


def select_memory_session(
    memory_states: NeuralMemoryStates,
    batch_index: int,
    device: torch.device | str | None = None,
) -> NeuralMemoryStates:
    def select(value: Shaped[torch.Tensor, "B *axes"]) -> Shaped[torch.Tensor, "1 *axes"]:
        value = value[batch_index:batch_index + 1].detach()
        if device is not None:
            value = value.to(device)
        return value.clone()

    return {
        layer_index: map_neural_state(state, select)
        for layer_index, state in memory_states.items()
    }


def fork_session_state(
    state: TaalModelState,
    memory_states: NeuralMemoryStates,
) -> TaalModelState:
    """Keep this episode's KV while replacing only its NeuralMemory state."""
    if state.past_key_values is None:
        raise ValueError("State audit requires a populated KV cache")
    return TaalModelState(
        past_key_values=copy.deepcopy(state.past_key_values),
        tokens_seen=state.tokens_seen,
        memory_states=clone_memory_states(memory_states),
    )


def split_episode(
    example: StateAuditExample,
) -> tuple[list[int], list[int]]:
    input_ids = list(example["input_ids"])
    final_query_position = int(example["final_query_position"])
    if not 0 < final_query_position < len(input_ids):
        raise ValueError(
            "final_query_position must split a nonempty prefix and query suffix"
        )
    return input_ids[:final_query_position], input_ids[final_query_position:]


def select_examples(dataset, settings) -> list[StateAuditExample]:
    start = settings.get("start", 0)
    end = settings.get("end")
    conditions = set(settings.get("conditions") or ())
    query_variants = set(settings.get("query_variants") or ())
    selected = [
        example
        for example in dataset
        if int(example["fact_id"]) >= start
        and (end is None or int(example["fact_id"]) < end)
        and (not conditions or example["condition"] in conditions)
        and (not query_variants or example["query_variant"] in query_variants)
    ]
    selected.sort(key=lambda example: (
        int(example["fact_id"]),
        example["condition"],
        example["query_variant"],
    ))
    ids = [example["example_id"] for example in selected]
    if not selected:
        raise ValueError("State-audit selection is empty")
    if len(ids) != len(set(ids)):
        raise ValueError("State-audit selection contains duplicate example IDs")
    for example in selected:
        split_episode(example)

    if end is not None and conditions and query_variants:
        expected = (end - start) * len(conditions) * len(query_variants)
        if len(selected) != expected:
            raise ValueError(
                f"Expected {expected} audit examples from the configured "
                f"record range and filters, received {len(selected)}"
            )
    return selected


def swap_sources(
    examples: list[StateAuditExample], group_field: str | None
) -> dict[str, StateAuditExample]:
    """Select the other member of a matched pair, or the standard cyclic donor."""
    if group_field is None:
        return {
            example["example_id"]: examples[(index + 1) % len(examples)]
            for index, example in enumerate(examples)
        }
    if not group_field:
        raise ValueError("swap_group_field must be a nonempty field name")

    groups: dict[str, list[StateAuditExample]] = {}
    for example in examples:
        group = example.get(group_field)
        if not isinstance(group, str) or not group:
            raise ValueError(f"Every example needs a nonempty {group_field!r}")
        groups.setdefault(group, []).append(example)

    donors: dict[str, StateAuditExample] = {}
    for group, pair in groups.items():
        if len(pair) != 2:
            raise ValueError(f"Swap group {group!r} must contain exactly two examples")
        first, second = pair
        if first["target_token_id"] == second["target_token_id"]:
            raise ValueError(f"Swap group {group!r} must have opposing answers")
        donors[first["example_id"]] = second
        donors[second["example_id"]] = first
    return donors


def example_batches_by_prefix_length(examples, batch_size):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("state_bank_batch_size must be a positive integer")
    groups = {}
    for example in examples:
        prefix_ids, _ = split_episode(example)
        groups.setdefault(len(prefix_ids), []).append((example, prefix_ids))
    for group in groups.values():
        for start in range(0, len(group), batch_size):
            yield group[start:start + batch_size]


def shared_prefix_examples(examples, group_field):
    """Validate explicit query groups before reusing their exact pre-query state."""
    if group_field is None:
        return {row["example_id"]: [row] for row in examples}
    if not isinstance(group_field, str) or not group_field:
        raise ValueError("prefix_group_field must be a nonempty string")
    groups = {}
    for row in examples:
        name = row.get(group_field)
        if not isinstance(name, str) or not name:
            raise ValueError(f"Missing prefix group for {row['example_id']}")
        groups.setdefault(name, []).append(row)
    aliases = {}
    for group in groups.values():
        prefix, _ = split_episode(group[0])
        if any(split_episode(row)[0] != prefix for row in group):
            raise ValueError("Shared query states require identical prefix token IDs")
        for row in group:
            aliases[row["example_id"]] = group
    return aliases


def configure_write_clipping(model, cap):
    """Explicit evaluation override; the resolved value is recorded in the manifest."""
    if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0:
        raise ValueError("memory_max_write_grad_norm override must be finite and positive")
    model.config.memory_max_write_grad_norm = cap
    for layer in model.model.layers:
        memory = layer.taal.neural_memory
        memory.config = replace(memory.config, max_write_grad_norm=cap)
        layer.taal.config = replace(layer.taal.config, memory=memory.config)


def paired_differences(rows, conditions=AUDIT_CONDITIONS):
    by_example = {}
    for row in rows:
        by_example.setdefault(row["example_id"], {})[
            row["audit_condition"]
        ] = row
    comparisons = {}
    for condition in conditions:
        if condition.name == "correct_full":
            continue
        pairs = [
            (conditions["correct_full"], conditions[condition.name])
            for conditions in by_example.values()
            if "correct_full" in conditions and condition.name in conditions
        ]
        if not pairs:
            continue
        comparisons[condition.name] = {
            "examples": len(pairs),
            "correct_full_minus_condition_candidate_accuracy": sum(
                int(correct["candidate_correct"])
                - int(intervened["candidate_correct"])
                for correct, intervened in pairs
            )
            / len(pairs),
            "correct_full_minus_condition_target_log_probability": sum(
                correct["target_log_probability"]
                - intervened["target_log_probability"]
                for correct, intervened in pairs
            )
            / len(pairs),
        }
    return comparisons


def summarize(rows, conditions=AUDIT_CONDITIONS):
    rows = list(rows)
    summary = {
        "metrics": grouped_score_summary(rows, ("audit_condition",)),
        "paired_vs_correct_full": paired_differences(rows, conditions),
    }
    swapped = [row for row in rows if row["audit_condition"] == "swapped"]
    if swapped:
        eligible = [row for row in swapped if row["swapped_target_in_candidates"]]
        summary["swapped_source"] = {
            "examples": len(swapped),
            "candidate_eligible_examples": len(eligible),
            "candidate_choice_rate_when_eligible": (
                None
                if not eligible
                else sum(
                    row["candidate_choice_token_id"]
                    == row["swapped_target_token_id"]
                    for row in eligible
                )
                / len(eligible)
            ),
            "mean_log_probability": sum(
                row["swapped_target_log_probability"] for row in swapped
            )
            / len(swapped),
            "vocabulary_top_1_rate": sum(
                row["swapped_target_vocabulary_top_1"] for row in swapped
            )
            / len(swapped),
        }
    if rows and all("own_minus_donor_label_log_probability" in row for row in rows):
        summary["label_preferences"] = {}
        by_example = {}
        for row in rows:
            by_example.setdefault(row["example_id"], {})[row["audit_condition"]] = row
        for condition in conditions:
            selected = [row for row in rows if row["audit_condition"] == condition.name]
            if not selected:
                continue
            group_shifts = {}
            for row in selected:
                baseline = by_example[row["example_id"]].get("correct_full")
                if baseline is not None:
                    group_shifts.setdefault(row["record_group"], []).append(
                        baseline["own_minus_donor_label_log_probability"]
                        - row["own_minus_donor_label_log_probability"]
                    )
            summary["label_preferences"][condition.name] = {
                "examples": len(selected),
                "mean_own_minus_donor_label_log_probability": sum(
                    row["own_minus_donor_label_log_probability"] for row in selected
                ) / len(selected),
                "donor_vocabulary_top_1_rate": sum(
                    row["donor_target_vocabulary_top_1"] for row in selected
                ) / len(selected),
                "record_group_baseline_minus_variant_label_margin": {
                    str(group): sum(shifts) / len(shifts)
                    for group, shifts in group_shifts.items()
                },
            }
        summary["matched_memory_contrasts"] = {}
        for own_condition in conditions:
            if own_condition.memory_source != "correct":
                continue
            own_policy = asdict(own_condition)
            own_policy.pop("name")
            own_policy["memory_source"] = "swapped"
            donor_condition = next((condition for condition in conditions if {
                key: value for key, value in asdict(condition).items() if key != "name"
            } == own_policy), None)
            if donor_condition is None:
                continue
            pairs = [
                (variants[own_condition.name], variants[donor_condition.name])
                for variants in by_example.values()
                if own_condition.name in variants and donor_condition.name in variants
            ]
            if not pairs:
                continue
            group_shifts = {}
            for own, donor in pairs:
                group_shifts.setdefault(own["record_group"], []).append(
                    own["own_minus_donor_label_log_probability"]
                    - donor["own_minus_donor_label_log_probability"]
                )
            summary["matched_memory_contrasts"][own_condition.name] = {
                "donor_condition": donor_condition.name,
                "examples": len(pairs),
                "mean_own_minus_donor_target_log_probability": sum(
                    own["target_log_probability"] - donor["target_log_probability"]
                    for own, donor in pairs
                ) / len(pairs),
                "mean_label_margin_shift": sum(
                    own["own_minus_donor_label_log_probability"]
                    - donor["own_minus_donor_label_log_probability"]
                    for own, donor in pairs
                ) / len(pairs),
                "record_group_label_margin_shifts": {
                    str(group): sum(shifts) / len(shifts)
                    for group, shifts in group_shifts.items()
                },
            }
    return summary


def load_model(checkpoint: Path, dtype: torch.dtype = torch.bfloat16) -> TaalQwen3ForCausalLM:
    source = str(checkpoint.resolve())
    config = TaalQwen3Config.from_pretrained(source)
    model, loading = TaalQwen3ForCausalLM.from_pretrained(
        source,
        config=config,
        dtype=dtype,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    errors = {
        name: loading.get(name)
        for name in (
            "missing_keys",
            "unexpected_keys",
            "mismatched_keys",
            "error_msgs",
        )
        if loading.get(name)
    }
    if errors:
        raise ValueError(f"Checkpoint did not load exactly: {errors}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("evaluation/legacy/configs/taal/delayed_recall_state_audit.yaml"),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    suite = settings.get("audit_suite", "standard")
    checkpoint_layers = None
    acquisition = suite in ("read_snapshots", "writer_cross")
    if suite in ("query_layer_reads", "layer_sources", "read_cross") or acquisition:
        checkpoint_layers = TaalQwen3Config.from_pretrained(args.checkpoint).num_hidden_layers
    persistent_writes_enabled = settings.get("persistent_writes_enabled", True)
    query_updates_enabled = settings.get("query_updates_enabled", True)
    for name, value in (("persistent_writes_enabled", persistent_writes_enabled),
                        ("query_updates_enabled", query_updates_enabled)):
        if type(value) is not bool:
            parser.error(f"{name} must be true or false")
    if (suite in ("query_layer_reads", "layer_sources", "read_cross") or acquisition) and (
        not persistent_writes_enabled or not query_updates_enabled
    ):
        parser.error("Query-layer read ablations require normal prefix and query write rules")
    save_traces = settings.get("save_traces", True)
    if type(save_traces) is not bool:
        parser.error("save_traces must be true or false")
    state_bank_batch_size = settings.get("state_bank_batch_size", 1)
    if type(state_bank_batch_size) is not int or state_bank_batch_size < 1:
        parser.error("state_bank_batch_size must be a positive integer")
    if save_traces and state_bank_batch_size != 1:
        parser.error("save_traces requires state_bank_batch_size=1")
    dataset_settings = settings["dataset"]
    local_path = dataset_settings.get("path")
    if local_path is not None:
        local_path = Path(local_path)
        metadata = json.loads(local_path.with_suffix(".metadata.json").read_text())
        revision = hashlib.sha256(local_path.read_bytes()).hexdigest()
        dataset = load_dataset("json", data_files=str(local_path), split="train")
    else:
        revision = dataset_settings.get("revision")
        if revision is None:
            revision = HfApi().dataset_info(dataset_settings["repo_id"]).sha
        metadata_file = hf_hub_download(
            dataset_settings["repo_id"],
            f"{dataset_settings['variant']}/metadata.json",
            repo_type="dataset",
            revision=revision,
        )
        metadata = json.loads(Path(metadata_file).read_text())
        dataset = load_dataset(
            dataset_settings["repo_id"],
            dataset_settings["variant"],
            split=dataset_settings.get("split", "test"),
            revision=revision,
        )
    examples = select_examples(dataset, dataset_settings)
    query_lengths = {len(split_episode(example)[1]) for example in examples}
    if acquisition and (len(query_lengths) != 1 or max(query_lengths) > settings.get("execution_block_size", 0)):
        raise ValueError("Read acquisition requires equal query lengths in one execution block")
    conditions = audit_conditions(
        suite, layer_groups=settings.get("layer_groups"),
        read_layers_off=settings.get("query_read_layers_off"),
        num_layers=checkpoint_layers,
        target_layer=settings.get("target_layer"),
        query_token_count=next(iter(query_lengths)),
    )
    if len(examples) < 2:
        raise ValueError("Swapped-state evaluation requires at least two episodes")
    swap_group_field = settings.get("swap_group_field")
    if swap_group_field is not None and not isinstance(swap_group_field, str):
        parser.error("swap_group_field must be a string")
    swapped_sources = swap_sources(examples, swap_group_field)
    prefix_aliases = shared_prefix_examples(examples, settings.get("prefix_group_field"))
    if settings.get("prefix_group_field") is not None and (suite != "standard" or state_bank_batch_size != 1):
        parser.error("Shared-prefix query groups require the standard audit with batch size 1")
    example_ids = {example["example_id"] for example in examples}
    expected_result_ids = {
        f"{example_id}/{condition.name}"
        for example_id in example_ids
        for condition in conditions
    }
    checkpoint = str(args.checkpoint.resolve())
    checkpoint_sha256 = checkpoint_fingerprint(args.checkpoint.resolve())
    ensure_manifest(args.output_dir / "manifest.json", {
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "config": settings,
        "dataset_revision": revision,
        "dataset_metadata": metadata,
        "conditions": [
            {key: list(value) if key == "read_layers" and value is not None else value
             for key, value in asdict(condition).items()
             if (key not in ("components", "read_layers", "layer_sources", "read_cross", "read_snapshot", "writer_cross") or value is not None)
             and (key != "replay_query_writes" or value)}
            for condition in conditions
        ],
        # Pilot 1A treated each record as one segment. The resumed query must
        # therefore continue that segment rather than insert TaaL tokens again.
        "query_prepends_memory_tokens": False,
        "swapped_pairing": (
            "cyclic_next_episode" if swap_group_field is None
            else f"matched_by_{swap_group_field}"
        ),
    })
    results = read_results(
        args.output_dir / "results.jsonl",
        id_field="evaluation_id",
    )
    if not set(results) <= expected_result_ids:
        raise ValueError("Saved results contain unknown state-audit IDs")
    if save_traces and results:
        trace_manifest_path = args.output_dir / "memory_traces" / "manifest.json"
        if not trace_manifest_path.exists():
            raise ValueError("Saved results have no memory trace manifest")
        trace_index = json.loads(trace_manifest_path.read_text())["episodes"]
        missing_traces = set(results) - set(trace_index)
        if missing_traces:
            raise ValueError(
                "Saved results are missing memory traces; use a fresh output "
                "directory or resume the original run without tracing"
            )
    if set(results) == expected_result_ids:
        output = summarize(results.values(), conditions)
        (args.output_dir / "summary.json").write_text(
            json.dumps(output, indent=2) + "\n"
        )
        print(json.dumps(output, indent=2), flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("TaaL state audit expects a CUDA GPU")

    seed_everything(settings["seed"])
    device = torch.device("cuda", 0)
    tokenizer = AutoTokenizer.from_pretrained(
        metadata["tokenizer"],
        revision=metadata["tokenizer_revision"],
    )
    parameter_dtype = settings.get('parameter_dtype', 'bfloat16')
    if parameter_dtype not in ('float32', 'bfloat16'):
        raise ValueError('parameter_dtype must be float32 or bfloat16')
    if parameter_dtype == 'float32':
        model = load_model(args.checkpoint, dtype=torch.float32).to(device).eval()
    else:
        model = load_model(args.checkpoint).to(device).eval()
    if "memory_max_write_grad_norm" in settings:
        configure_write_clipping(model, settings["memory_max_write_grad_norm"])
    if settings.get("audit_suite") == "layer_access":
        configured_layers = sorted(index for group in settings["layer_groups"].values() for index in group)
        if configured_layers != list(range(len(model.model.layers))):
            raise ValueError("layer_groups must partition every checkpoint memory layer")
    if (settings.get("audit_suite", "standard") != "standard" or not query_updates_enabled):
        if model.config.memory_chunk_size != 1:
            raise ValueError("Component/fixed-weight audits require memory_chunk_size=1")
    print(f"Evaluating on {torch.cuda.get_device_name(device)}: {len(examples)} episodes, {len(conditions)} conditions each.", flush=True)
    timings = TaalEvaluationTimings(
        model, device, os.environ.get("TAAL_TIMING_FIRST_BATCH") == "1"
    )
    trace_layers = list(range(len(model.model.layers))) if save_traces else []
    trace_exporter = (
        TaalTraceExporter(
            args.output_dir / "memory_traces",
            run_metadata={
                "checkpoint": checkpoint,
                "dataset_revision": revision,
                "tokenizer": metadata["tokenizer"],
                "tokenizer_revision": metadata["tokenizer_revision"],
                "layers": trace_layers,
                "capture": "all_examples_all_layers_compact_scalars",
                **({
                    "evaluation_config": settings,
                    "checkpoint_sha256": checkpoint_sha256,
                } if "audit_suite" in settings else {}),
            },
        )
        if save_traces else None
    )
    execution_block_size = settings.get(
        "execution_block_size",
        model.config.working_memory_size,
    )
    prefix_identity = {
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "model_config": model.config.to_dict(),
        "evaluation_config": settings,
        "dataset_revision": revision,
        "tokenizer": metadata["tokenizer"],
        "tokenizer_revision": metadata["tokenizer_revision"],
    }
    prefix_store = PrefixStore(args.output_dir / "prefix_states", prefix_identity)
    lifecycle = settings.get("audit_suite") in ("encoding", "retention", "layer_access", "read_snapshots")
    stage_stores = lifecycle_stores(args.output_dir / "lifecycle_states", prefix_identity) if lifecycle else {}
    if lifecycle and (not save_traces or state_bank_batch_size != 1):
        raise ValueError("Lifecycle audits require save_traces=true and state_bank_batch_size=1")

    built = 0

    def ensure_prefixes(required_examples):
        nonlocal built
        if lifecycle:
            required_stages = {condition.snapshot_stage for condition in conditions} - {"final"}
            if suite == "read_snapshots":
                required_stages.update(("label", "fact"))
            for example in required_examples:
                if prefix_store.contains(example) and all(
                    stage_stores[stage].contains(example) for stage in required_stages
                ):
                    continue
                with timings.phase("lifecycle_snapshot_prefill"):
                    save_lifecycle_prefixes(
                        model, tokenizer, example, prefix_store, stage_stores,
                        device=device, layers=trace_layers,
                        execution_block_size=execution_block_size,
                        persistent_writes_enabled=persistent_writes_enabled,
                        capture_gap_frozen="gap_frozen" in required_stages,
                    )
                built += 1
                print(f"Saved lifecycle snapshots: {example['example_id']}", flush=True)
            return
        # Prepare only this episode and its swap donor. A two-hour run can
        # produce scores without first completing the whole 64-prefix bank.
        missing = [example for example in required_examples if not prefix_store.contains(example)]
        for batch in example_batches_by_prefix_length(missing, state_bank_batch_size):
            if all(prefix_store.contains(example) for example, _ in batch):
                continue
            batch_ids: Int[torch.Tensor, "B S"] = torch.tensor(
                [prefix_ids for _, prefix_ids in batch], dtype=torch.long, device=device,
            )
            sampler = None
            if built == 0 and timings.enabled and os.environ.get("TAAL_KERNEL_SAMPLE") == "1":
                sampler = TaalKernelSampler(model, device, args.output_dir / "timing" / "bank-forward.json")
            prefix_trace = (
                TaalTraceRecorder(model, layers=trace_layers, token_count=len(batch[0][1]))
                if save_traces else None
            )
            with (
                memory_execution_controls(model, persistent_writes_enabled=persistent_writes_enabled),
                timings.phase("state_bank_prefill", tokens=len(batch[0][1]), detailed=built == 0),
                sampler if sampler is not None else nullcontext(),
                prefix_trace if prefix_trace is not None else nullcontext(),
            ):
                output = model.prefill(
                    batch_ids,
                    execution_block_size=execution_block_size,
                    memory_read_scale=1.0,
                    prepend_memory_tokens=True,
                )
            with timings.phase("prefix_snapshot_save"):
                for batch_index, (example, _) in enumerate(batch):
                    for alias in prefix_aliases[example["example_id"]]:
                        prefix_store.save(
                            alias,
                            output.state,
                            None if prefix_trace is None else PrefixTrace(
                                writes=prefix_trace.writes,
                                reads=prefix_trace.reads,
                                internal_prefixes=prefix_trace.internal_prefixes,
                            ),
                            batch_index=batch_index,
                        )
            built += len(batch)
            print(f"Saved {built} new prefix states this run", flush=True)
            del output

    for example_index, example in enumerate(examples):
        pending = [
            condition
            for condition in conditions
            if f"{example['example_id']}/{condition.name}" not in results
        ]
        if not pending:
            continue
        attribution = acquisition or any(c.layer_sources is not None or c.read_cross is not None for c in pending)
        swapped_example = swapped_sources[example["example_id"]]
        required_examples = [example]
        if attribution or any(condition.uses_donor for condition in pending):
            required_examples.append(swapped_example)
        ensure_prefixes(required_examples)
        prefix_ids, query_ids = split_episode(example)
        with timings.phase("prefix_snapshot_load"):
            saved_prefix = prefix_store.load(example, device)
        base_state = saved_prefix.state
        prefix_trace = saved_prefix.trace
        if save_traces and prefix_trace is None:
            raise ValueError("Saved prefix has no trace; use a fresh output directory")
        with timings.phase("control_states_and_swapped_copy"):
            reset = model.model.initial_memory_states(batch_size=1)
            zeroed = model.model.zero_memory_states(batch_size=1)
            swapped = (
                prefix_store.load_memory(swapped_example, device)
                if attribution or any(condition.uses_donor for condition in pending)
                else None
            )
        sources = {
            "correct": base_state.memory_states,
            "reset": reset,
            "zeroed": zeroed,
            "swapped": swapped,
        }

        query_references = {}
        reference_logits = {}
        reference_last_states = {}
        for source in ("correct", "swapped"):
            if not attribution and not any(
                condition.replay_query_writes and condition.memory_source == source
                for condition in pending
            ):
                continue
            reference = QueryWriteReplay(model, len(query_ids))
            with memory_execution_controls(model), reference, timings.phase(f"query_write_reference/{source}"):
                native = model.prefill(
                    torch.tensor([query_ids], dtype=torch.long, device=device),
                    execution_block_size=execution_block_size,
                    state=fork_session_state(base_state, sources[source]),
                    memory_read_scale=1.0, prepend_memory_tokens=False,
                )
            query_references[source] = reference
            reference_logits[source] = native.logits.detach().clone()
            if acquisition:
                reference_last_states[source] = clone_memory_states({
                    settings["target_layer"]: native.state.memory_states[settings["target_layer"]],
                })[settings["target_layer"]]
            del native

        shadow_writers = {}
        if suite == "writer_cross":
            target = settings["target_layer"]
            memory_module = model.model.layers[target].taal.neural_memory
            for initial_source in ("correct", "swapped"):
                for input_source in ("correct", "swapped"):
                    initial = clone_memory_states({target: sources[initial_source][target]})[target]
                    with memory_execution_controls(model), timings.phase("shadow_writer_evolution"):
                        shadow = evolve_shadow_writer(
                            memory_module, initial, query_references[input_source], target,
                            position_offset=len(prefix_ids),
                        )
                    if initial_source == input_source:
                        assert_same_state(shadow.state, reference_last_states[input_source])
                    shadow_writers[initial_source, input_source] = shadow

        for condition in pending:
            updates_enabled = query_updates_enabled and condition.updates_enabled
            layer_write_sources = None
            with timings.phase("fork_kv_and_memory"):
                if condition.layer_sources is not None:
                    policy = condition.layer_sources
                    layer_write_sources = {
                        layer: policy.target if layer == policy.target_layer else policy.other_layers
                        for layer in base_state.memory_states
                    }
                    bank = {"own": sources["correct"], "donor": sources["swapped"]}
                    memory = {layer: bank[source][layer] for layer, source in layer_write_sources.items()}
                elif condition.components is not None:
                    memory = compose_memory_states(base_state.memory_states, swapped, condition.components)
                elif condition.snapshot_stage != "final":
                    source_example = swapped_example if condition.uses_donor else example
                    memory = stage_stores[condition.snapshot_stage].load_memory(source_example, device)
                else:
                    memory = sources[condition.memory_source]
                if condition.recipient_convolution:
                    # Compare saved weights/momentum using identical final
                    # addressing history, not an old/donor convolution suffix.
                    memory = compose_memory_states(
                        base_state.memory_states, memory,
                        MemoryComponentSources(weights="donor", momentum="donor"),
                    )
                if not updates_enabled:
                    validate_component_boundary(memory)
                state = fork_session_state(base_state, memory)
            if condition.layer_sources is not None:
                component_sources = {str(layer): {name: source for name in ("weights", "momentum", "convolution")}
                                     for layer, source in layer_write_sources.items()}
            elif condition.recipient_convolution:
                component_sources = {
                    "weights": "donor" if condition.uses_donor else "own",
                    "momentum": "donor" if condition.uses_donor else "own",
                    "convolution": "own_final",
                }
            elif condition.components is not None:
                component_sources = asdict(condition.components)
            else:
                source_name = {"correct": "own", "swapped": "donor"}.get(
                    condition.memory_source, condition.memory_source,
                )
                component_sources = {
                    name: source_name for name in ("weights", "momentum", "convolution")
                }
            start = time.perf_counter()
            query_trace = (
                TaalTraceRecorder(
                    model,
                    layers=trace_layers,
                    token_count=len(query_ids),
                    position_offset=len(prefix_ids),
                )
                if save_traces else None
            )
            query_replay = None
            if layer_write_sources is not None:
                bank = {"own": query_references["correct"], "donor": query_references["swapped"]}
                query_replay = QueryWriteReplay(
                    model, len(query_ids),
                    references_by_layer={layer: bank[source] for layer, source in layer_write_sources.items()},
                )
            elif condition.replay_query_writes:
                query_replay = QueryWriteReplay(model, len(query_ids), query_references[condition.memory_source])
            crossed_read = None
            saved_weight_read = None
            acquisition_metadata = {}
            if condition.read_cross is not None:
                crossed_read = ReadCrossReplay(
                    model, len(query_ids), condition.read_cross,
                    {"own": query_references["correct"], "donor": query_references["swapped"]},
                )
            if condition.read_snapshot is not None or condition.writer_cross is not None:
                target = settings["target_layer"]
                background_reference = query_references[condition.memory_source]
                read_query = background_reference.events[target][-1].queries
                if condition.read_snapshot is not None:
                    policy = condition.read_snapshot
                    source = "correct" if policy.source == "own" else "swapped"
                    source_example = example if policy.source == "own" else swapped_example
                    if policy.stage == "query":
                        weights = query_references[source].events[target][policy.query_index].weights_after
                        boundary = len(prefix_ids) + policy.query_index + 1
                    elif policy.stage == "pre_query":
                        weights = sources[source][target].weights
                        boundary = len(prefix_ids)
                    else:
                        weights = stage_stores[policy.stage].load_memory(source_example, device)[target].weights
                        boundary = lifecycle_boundaries(source_example, tokenizer)[policy.stage]
                    acquisition_metadata = {
                        "read_snapshot": asdict(policy), "read_weight_text_boundary": boundary,
                    }
                else:
                    policy = condition.writer_cross
                    initial_source = "correct" if policy.initial == "own" else "swapped"
                    input_source = "correct" if policy.inputs == "own" else "swapped"
                    shadow = shadow_writers[initial_source, input_source]
                    weights = shadow.state.weights
                    acquisition_metadata = {
                        "writer_cross": asdict(policy),
                        "writer_input_stage": "memory_input_before_key_value_projection_and_convolution",
                        "writer_initial_components": "weights_momentum_all_convolution_histories",
                        "shadow_writer_native_endpoint_verified": initial_source == input_source,
                        "shadow_writer_writes": shadow.writes,
                        "shadow_writer_reads": "discarded_not_injected",
                        "read_weight_text_boundary": len(example["input_ids"]),
                    }
                saved_weight_read = FinalReadReplay(model, target, len(query_ids), weights, read_query)
            with (
                memory_execution_controls(
                    model, updates_enabled=updates_enabled,
                    momentum_enabled=condition.momentum_enabled,
                    forgetting_enabled=condition.forgetting_enabled,
                    read_layers=condition.read_layers,
                ),
                timings.phase(f"query/{condition.name}", tokens=len(query_ids), detailed=example_index == 0),
                query_trace if query_trace is not None else nullcontext(),
                query_replay if query_replay is not None else nullcontext(),
                crossed_read if crossed_read is not None else nullcontext(),
                saved_weight_read if saved_weight_read is not None else nullcontext(),
            ):
                output = model.prefill(
                    torch.tensor(
                        [query_ids],
                        dtype=torch.long,
                        device=device,
                    ),
                    execution_block_size=execution_block_size,
                    state=state,
                    write_mask=torch.full(
                        (1, len(query_ids)), condition.fresh_writes_enabled,
                        dtype=torch.bool, device=device,
                    ) if not condition.fresh_writes_enabled else None,
                    memory_read_scale=condition.read_scale,
                    prepend_memory_tokens=False,
                )
            if condition.name in ("correct_full", "swapped") and condition.memory_source in reference_logits:
                if not torch.equal(output.logits, reference_logits[condition.memory_source]):
                    raise ValueError("Native query write capture changed the full-read control")
            endpoint_source = None
            if condition.layer_sources is not None:
                policy = condition.layer_sources
                if policy.target == policy.other_layers:
                    endpoint_source = condition.memory_source
            if condition.read_cross is not None:
                background = "own" if condition.memory_source == "correct" else "donor"
                if condition.read_cross.weights == condition.read_cross.query == background:
                    endpoint_source = condition.memory_source
            if condition.read_snapshot is not None:
                policy = condition.read_snapshot
                background = "own" if condition.memory_source == "correct" else "donor"
                if policy.source == background and policy.stage == "query" and policy.query_index == len(query_ids) - 1:
                    endpoint_source = condition.memory_source
            if condition.writer_cross is not None:
                policy = condition.writer_cross
                background = "own" if condition.memory_source == "correct" else "donor"
                if policy.initial == policy.inputs == background:
                    endpoint_source = condition.memory_source
            if endpoint_source is not None and not torch.equal(output.logits, reference_logits[endpoint_source]):
                raise ValueError("Attribution reference endpoint changed native logits")
            attribution_metadata = {}
            if saved_weight_read is not None:
                attribution_metadata = {
                    **acquisition_metadata,
                    "saved_weight_read_events": saved_weight_read.events,
                    "read_intervention_scope": "prediction_token",
                    "read_intervention_changes_recurrent_weights": False,
                    "trace_write_role": "unchanged_background_not_saved_or_shadow_weights",
                    "native_endpoint_verified": endpoint_source is not None,
                    "generated_read_policy": "normal_unpatched",
                }
            if condition.layer_sources is not None or condition.read_cross is not None:
                attribution_metadata = {
                    "layer_state_sources": asdict(condition.layer_sources) if condition.layer_sources else None,
                    "query_write_sources_by_layer": layer_write_sources,
                    "read_cross": asdict(condition.read_cross) if condition.read_cross else None,
                    "read_cross_events": crossed_read.events if crossed_read else [],
                    "read_cross_weights_timing": "post_write" if crossed_read else None,
                    "read_cross_query_stage": "post_convolution_silu_normalization" if crossed_read else None,
                    "read_cross_changes_recurrent_weights": False,
                    "native_endpoint_verified": endpoint_source is not None,
                    "generated_read_policy": "normal_unpatched",
                }
            with timings.phase("scoring"):
                logits: Float[torch.Tensor, "vocab_size"] = output.logits[0, -1].float()
                if not logits.isfinite().all().item():
                    raise ValueError(f"Nonfinite logits: {example['example_id']}/{condition.name}")
                swapped_target = int(swapped_example["target_token_id"])
                swapped_log_probability = float(
                    (
                        logits[swapped_target]
                        - torch.logsumexp(logits, dim=0)
                    ).item()
                )
                donor_scores = donor_label_scores(logits, int(example["target_token_id"]), swapped_target)
                scores = score_logits(logits, example, tokenizer)
            result = {
                "evaluation_id": f"{example['example_id']}/{condition.name}",
                "example_id": example["example_id"],
                "fact_id": int(example["fact_id"]),
                "dataset_condition": example["condition"],
                "query_variant": example["query_variant"],
                "audit_condition": condition.name,
                "memory_source": condition.memory_source,
                "memory_read_scale": condition.read_scale,
                "persistent_writes_enabled": persistent_writes_enabled,
                "query_updates_enabled": updates_enabled,
                "query_fresh_writes_enabled": condition.fresh_writes_enabled,
                "query_momentum_enabled": condition.momentum_enabled,
                "query_forgetting_enabled": condition.forgetting_enabled,
                "snapshot_stage": condition.snapshot_stage,
                "recipient_convolution": condition.recipient_convolution,
                "query_read_layers": condition.read_layers,
                "query_write_replay": condition.replay_query_writes,
                "query_write_replay_scope": "prompt_query_only" if condition.replay_query_writes else None,
                "query_write_replay_verified": condition.replay_query_writes,
                "last_update_text_boundary": (
                    lifecycle_boundaries(example, tokenizer)["fact"]
                    if condition.snapshot_stage == "gap_frozen" else None
                ),
                "snapshot_text_boundary": (
                    lifecycle_boundaries(example, tokenizer).get(condition.snapshot_stage, len(prefix_ids))
                    if lifecycle else len(prefix_ids)
                ),
                "component_sources": component_sources,
                "record_group": example.get(swap_group_field) if swap_group_field else None,
                "prefix_tokens": len(prefix_ids),
                "query_tokens": len(query_ids),
                "seconds": time.perf_counter() - start,
                "swapped_from_example_id": (
                    swapped_example["example_id"]
                    if condition.uses_donor
                    else None
                ),
                "swapped_target_token_id": (
                    swapped_target
                    if condition.uses_donor
                    else None
                ),
                "swapped_target_in_candidates": (
                    swapped_target in example["candidate_token_ids"]
                    if condition.uses_donor
                    else None
                ),
                "swapped_target_log_probability": (
                    swapped_log_probability
                    if condition.uses_donor
                    else None
                ),
                "swapped_target_vocabulary_top_1": (
                    int(logits.argmax().item()) == swapped_target
                    if condition.uses_donor
                    else None
                ),
                **scores,
                **donor_scores,
                **attribution_metadata,
            }
            if save_traces:
                assert prefix_trace is not None and query_trace is not None
                assert trace_exporter is not None
                with (
                    memory_execution_controls(
                        model, updates_enabled=updates_enabled,
                        momentum_enabled=condition.momentum_enabled,
                        forgetting_enabled=condition.forgetting_enabled,
                        read_layers=condition.read_layers,
                    ),
                    timings.phase("trace_generated_token"),
                ):
                    prediction_trace = trace_greedy_prediction(
                        model,
                        tokenizer,
                        token_id=int(scores["vocabulary_top_token_id"]),
                        position=len(example["input_ids"]),
                        state=output.state,
                        layers=trace_layers,
                        memory_read_scale=condition.read_scale,
                        fresh_writes_enabled=condition.fresh_writes_enabled,
                    )
                with timings.phase("trace_export"):
                    query_reads = query_trace.reads
                    if saved_weight_read is not None:
                        query_reads = [
                            replace(event, state_timing="substituted")
                            if event.layer == settings["target_layer"] and event.position == len(example["input_ids"]) - 1
                            else event
                            for event in query_reads
                        ]
                    trace_exporter.export(TraceEpisode(
                        run_id=args.output_dir.name,
                        example_id=example["example_id"],
                        condition_id=condition.name,
                        checkpoint=checkpoint,
                        tokenizer_id=metadata["tokenizer"],
                        tokens=[
                            *make_trace_tokens(example["input_ids"], tokenizer),
                            prediction_trace.token,
                        ],
                        writes=(
                            prefix_trace.writes + query_trace.writes
                            + prediction_trace.writes
                        ),
                        reads=(
                            prefix_trace.reads + query_reads
                            + prediction_trace.reads
                        ),
                        internal_prefixes=(
                            prefix_trace.internal_prefixes + query_trace.internal_prefixes
                            + prediction_trace.internal_prefixes
                        ),
                        outcome={
                            **result,
                            "candidate_choice_token": tokenizer.decode(
                                [int(result["candidate_choice_token_id"])]
                            ),
                        },
                        metadata={
                            "query_start_position": len(prefix_ids),
                            "expected_answer": example.get("answer"),
                            "expected_token_id": int(example["target_token_id"]),
                            "memory_source_at_query": condition.memory_source,
                            "read_scale_at_query": condition.read_scale,
                            "persistent_writes_enabled": persistent_writes_enabled,
                            "query_updates_enabled": updates_enabled,
                            "query_fresh_writes_enabled": condition.fresh_writes_enabled,
                            "query_momentum_enabled": condition.momentum_enabled,
                            "query_forgetting_enabled": condition.forgetting_enabled,
                            "snapshot_stage": condition.snapshot_stage,
                            "recipient_convolution": condition.recipient_convolution,
                            "query_read_layers": condition.read_layers,
                            "query_write_replay": condition.replay_query_writes,
                            "query_write_replay_scope": result["query_write_replay_scope"],
                            "query_write_replay_verified": result["query_write_replay_verified"],
                            "generated_token_write_policy": "normal",
                            "last_update_text_boundary": result["last_update_text_boundary"],
                            "snapshot_text_boundary": result["snapshot_text_boundary"],
                            "prefix_trace_role": "recipient reference before state intervention",
                            "memory_intervention_at_position": len(prefix_ids),
                            "component_sources": result["component_sources"],
                            "record_group": result["record_group"],
                            "swapped_from_example_id": (
                                swapped_example["example_id"]
                                if condition.uses_donor else None
                            ),
                            **attribution_metadata,
                        },
                    ))
            with timings.phase("result_append"):
                append_result(args.output_dir / "results.jsonl", result)
            results[result["evaluation_id"]] = result
            print(
                f"Scored {len(results)}/{len(expected_result_ids)}: "
                f"{result['evaluation_id']}",
                flush=True,
            )
            del output, state
        if save_traces:
            assert trace_exporter is not None
            for condition in conditions:
                if condition.name == "correct_full":
                    continue
                variant = results[f"{example['example_id']}/{condition.name}"]
                baseline_condition = "correct_full"
                saved_read = condition.read_snapshot is not None or condition.writer_cross is not None
                if (condition.read_cross is not None or saved_read) and condition.memory_source == "swapped":
                    baseline_condition = "swapped"
                baseline = results[f"{example['example_id']}/{baseline_condition}"]
                baseline_logp = baseline["target_log_probability"]
                variant_logp = variant["target_log_probability"]
                intervention = "memory_state"
                if condition.read_cross is not None or saved_read:
                    intervention = "memory_read"
                elif condition.memory_source == "correct" and (
                    condition.read_scale != 1.0 or condition.read_layers is not None
                ):
                    intervention = "read_scale"
                trace_exporter.export_comparison(TraceComparison(
                    run_id=args.output_dir.name,
                    example_id=example["example_id"],
                    baseline_condition=baseline_condition,
                    variant_condition=condition.name,
                    intervention=intervention,
                    scope=("prediction_token" if saved_read else
                           condition.read_cross.scope if condition.read_cross else "whole_query"),
                    identical_text_prefix=True,
                    same_starting_kv=True,
                    same_starting_memory=(
                        condition.read_cross is not None or saved_read or (
                            condition.layer_sources is None and
                            condition.memory_source == "correct" and condition.snapshot_stage == "final"
                        )
                    ),
                    scored_position=len(example["input_ids"]) - 1,
                    scored_token_id=int(example["target_token_id"]),
                    baseline_log_probability=baseline_logp,
                    variant_log_probability=variant_logp,
                    difference_log_probability=baseline_logp - variant_logp,
                ))
        del saved_prefix, base_state, sources, reset, zeroed, swapped, query_references, reference_logits
        del reference_last_states, shadow_writers

    output = summarize(results.values(), conditions)
    (args.output_dir / "summary.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
