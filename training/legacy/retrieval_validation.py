"""Fixed family-complete train/val probes using the shared generation evaluator."""

import hashlib
import json
from pathlib import Path

import torch

from data.dataloader import CausalLMCollator
from data.retrieval import load_retrieval_splits
from evaluation.shared.backends import QwenBackend
from evaluation.shared.benchmarks import ControlledBenchmark
from evaluation.shared.runner import run
from evaluation.storage import file_sha256
from training.engine import precision_context, validate
from training.config import CausalLMLossConfig
from training.resume import restore_rng, rng_state
from training.taal_timing import training_timing


def select_probe_families(rows, count):
    families = []
    for row in rows:
        family = row["metadata"]["family_id"]
        if family not in families:
            families.append(family)
    if count > len(families):
        raise ValueError("Probe family budget exceeds available families")

    selected = set(families[:count])
    return [row for row in rows if row["metadata"]["family_id"] in selected]


def trainable_fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class RetrievalValidation:
    def __init__(self, config, tokenizer, directory):
        self.config = config
        self.tokenizer = tokenizer
        self.directory = Path(directory)
        splits, manifest = load_retrieval_splits(config.data)
        if json.loads(tokenizer.backend_tokenizer.to_str()) != manifest["tokenizer_backend"]:
            raise ValueError("Training tokenizer differs from dataset tokenizer")

        if tokenizer.special_tokens_map != manifest["special_tokens"]:
            raise ValueError("Training special tokens differ from dataset tokenizer")

        if config.model.max_persistent_kv_tokens != 0:
            raise ValueError("Retrieval recipes cannot pin prefix slots")
        if config.validation.context_access == "evicted":
            if config.model.working_memory_size != manifest["config"]["kv_window"]:
                raise ValueError("Retrieval recipe must preserve the verified recent-KV budget")
        else:
            for rows in splits.values():
                for row in rows:
                    required = max(len(row["input_ids"]), len(row["prompt_input_ids"]) + config.validation.probe_max_new_tokens)
                    if config.model.working_memory_size < required:
                        raise ValueError("Full-context reference must retain the whole episode")

        self.rows = {}
        self.examples = {}
        self.benchmark = ControlledBenchmark()
        for split, rows in splits.items():
            if split == "train" and not config.validation.include_train_probe:
                continue
            for row in rows:
                ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
                answer_text = row.get("supervised_answer_text", " " + row["answer"])
                answer = tokenizer.encode(answer_text, add_special_tokens=False)
                if ids != row["prompt_input_ids"] or row["input_ids"] != ids + answer + [tokenizer.eos_token_id]:
                    raise ValueError("Dataset tokens differ from prompt/answer rendering")

            count = config.validation.probe_families
            if split == "train" and config.validation.train_probe_families is not None:
                count = config.validation.train_probe_families
            selected = select_probe_families(rows, count)
            self.rows[split] = selected
            self.examples[split] = [self.benchmark.prepare(row, tokenizer) for row in selected]
        self.identity = {"manifest_sha256": file_sha256(Path(config.data.manifest_path))}

    def __call__(self, model, progress, should_stop):
        if should_stop():
            return None
        before_rng = rng_state()
        was_training = model.training
        device = next(model.parameters()).device
        metrics = {}
        try:
            fingerprint = trainable_fingerprint(model)
            for split, rows in self.rows.items():
                timing_path = self.directory / "probe-timings.jsonl"
                if self.config.validation.include_likelihood_probe:
                    batches = [CausalLMCollator()([row]) for row in rows]
                    with training_timing({
                        "kind": "probe_likelihood", "step": progress.step, "split": split,
                        "questions": len(rows), "physical_B": 1,
                    }, timing_path) as likelihood_timing:
                        losses = validate(model, batches, device, should_stop, [1.0], CausalLMLossConfig())
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        if losses is None:
                            likelihood_timing["status"] = "interrupted"
                    if losses is None:
                        return None

                    metrics[f"timing/{split}_probe_likelihood_wall_s"] = likelihood_timing["wall_s"]
                    metrics[f"{split}/probe_answer_and_eos_nll"] = losses["val/loss"]
                    metrics[f"{split}/probe_answer_and_eos_perplexity"] = losses["val/perplexity"]
                    if split == "val":
                        metrics["val/loss"] = losses["val/loss"]
                        metrics["val/records"] = len(rows)
                output = self.directory / "probes" / f"step-{progress.step}" / split
                backend = QwenBackend(
                    model, self.tokenizer,
                    {
                        "checkpoint": f"in-memory:{self.directory}:step-{progress.step}",
                        "tokenizer": self.config.model.model_id,
                        "tokenizer_revision": self.config.model.revision,
                        "trainable_sha256": fingerprint,
                        "precision": self.config.model.execution_precision,
                    },
                    {
                        "do_sample": False,
                        "max_new_tokens": self.config.validation.probe_max_new_tokens,
                        "eos_token_id": self.tokenizer.eos_token_id,
                    },
                )
                # This includes trace export, validation, and scoring. Prediction.seconds
                # separately measures synchronized generation with recorder hooks only.
                with training_timing({
                    "kind": "probe_generation_export_scoring", "step": progress.step,
                    "split": split, "questions": len(rows), "save_traces": self.config.training.save_traces,
                }, timing_path) as generation_timing, precision_context(device, self.config.model.execution_precision):
                    summary = run(
                        backend, self.benchmark, self.examples[split], output,
                        self.identity | {"split": split}, self.config.training.seed,
                        self.config.training.save_traces, should_stop=should_stop,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    if summary is None:
                        generation_timing["status"] = "interrupted"
                if summary is None:
                    return None

                metrics[f"timing/{split}_probe_generation_export_scoring_wall_s"] = generation_timing["wall_s"]
                metrics[f"{split}/probe_greedy_accuracy"] = summary["metrics"]["exact_match"]
                metrics[f"{split}/probe_group_all_correct"] = summary["group_all_correct"]
                metrics[f"{split}/probe_questions"] = summary["examples"]
                metrics[f"{split}/probe_prefixes"] = summary["groups"]
            return metrics
        finally:
            model.train(was_training)
            restore_rng(before_rng)
