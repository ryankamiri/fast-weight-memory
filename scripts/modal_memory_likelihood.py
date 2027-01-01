"""Fifteen-minute, read-only association-versus-prior diagnostic on four fixed rows."""

from dataclasses import asdict
import copy
import json
from pathlib import Path
import time

import modal
import torch
from transformers import AutoTokenizer

from architectures.taal.qwen.configuration import TaalQwen3Config
from evaluation.models import load_model
from evaluation.shared.retrieval_diagnostics import answer_loss
from evaluation.storage import atomic_json, ensure_manifest, file_sha256
from evaluation.legacy.taal.execution_parity import execute_path, tensor_difference
from scripts.cloud_training import CloudRun, source_fingerprint
from scripts.modal_learned_parity import checkpoint_receipt, logit_details
from scripts.modal_training import ROOT, artifacts, cache, executions, image, prepare_workspace, volumes


IDS = tuple(f"varied-train-{family}-assignment{assignment}"
            for family in ("000964", "000065") for assignment in (0, 1))
CLEAN_IDS = tuple(f"varied-val-{family}-{variant}"
                  for family in ("000026", "000093", "000109", "000208")
                  for variant in ("original", "remapped"))
HARD_SECONDS = 15 * 60
START_WORK_SECONDS = 12 * 60
app = modal.App("taal-rms-step44-association-likelihood", include_source=False)


def select_rows(rows, mode="seen"):
    if mode not in ("seen", "clean-remap"):
        raise ValueError("Diagnostic mode must be seen or clean-remap")
    ids = IDS if mode == "seen" else CLEAN_IDS
    indexed = {row["example_id"]: row for row in rows}
    if not set(ids).issubset(indexed):
        raise ValueError("Fixed preregistered diagnostic rows are missing")
    selected = [indexed[key] for key in ids]
    if mode == "clean-remap":
        for original, remapped in zip(selected[::2], selected[1::2]):
            left, right = original["metadata"], remapped["metadata"]
            if len(left["fact_token_spans"]) != 1 or len(right["fact_token_spans"]) != 1:
                raise ValueError("Clean remap requires one fact per context")
            a, b = left["fact_token_spans"][0]
            c, d = right["fact_token_spans"][0]
            if (left["query_key"] != right["query_key"] or original["answer"] == remapped["answer"]
                    or left["prefact_text"] != right["prefact_text"]
                    or left["filler_text"] != right["filler_text"]
                    or left["answer_token_count"] != right["answer_token_count"]
                    or (a, b) != (c, d)
                    or original["prompt_input_ids"][:a] != remapped["prompt_input_ids"][:c]
                    or original["prompt_input_ids"][b:] != remapped["prompt_input_ids"][d:]
                    or min(left["verified_gap_tokens"], right["verified_gap_tokens"]) <= left["kv_window"]):
                raise ValueError("Clean remap must differ only within the fact, with matched lengths and evicted facts")
    return selected


def answer_variant(row, answer, tokenizer):
    result = copy.deepcopy(row)
    prompt = row["prompt_input_ids"]
    result["answer"] = answer
    result["input_ids"] = prompt + tokenizer.encode(" " + answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    result["labels"] = [-100] * len(prompt) + result["input_ids"][len(prompt):]
    return result


def score_logits(logits, labels, tokenizer):
    details = logit_details(logits, labels, tokenizer)
    loss = answer_loss(logits, labels)
    content = [i for i, token in enumerate(labels[:-1]) if tokenizer.decode([int(token)]).strip()]
    predictions = logits.argmax(-1)
    details.update(content_token_indices=content,
                   content_tokens=len(content),
                   content_nll=sum(loss.token_nll[i] for i in content) / len(content) if content else None,
                   content_correct=sum(int(predictions[i] == labels[i]) for i in content),
                   content_mask_rule="Exclude standalone whitespace tokens; exclude EOS; retain all other answer tokens")
    return details


def run_diagnostic(model, tokenizer, rows, output, deadline, persist=lambda: None, mode="seen", scope=None):
    output.mkdir(parents=True, exist_ok=True)
    ensure_manifest(output / "examples.json", rows)
    core_passes = len(rows) * (3 if mode == "seen" else 2)
    summary = {"complete": False, "core_complete": False, "cases": [], "contrasts": [],
               "selection": [row["example_id"] for row in rows], "read_scale_scope": "whole_episode",
               "mode": mode,
               "scope": scope or ("Four seen examples; original paired contexts have different filler" if mode == "seen"
                         else "Four held-out fixed-filler fact-remapping pairs; selection fixed before model scoring"),
               "planned_core_passes": core_passes, "planned_alternate_passes": len(rows) * 2,
               "hypothesis": "Association evidence requires correct-label NLL below paired-alternate NLL and stronger preference with reads on; lower unconditional NLL alone is insufficient",
               "trace_kind": "saved answer logits and tokenwise NLL/ranks, no full memory recorder"}
    references = {}
    paths = [("full_eval", 1.0), ("full_eval", 0.0)]
    if mode == "seen":
        paths.append(("blocked", 1.0))
    plans = [(i, "gold", path, scale) for i in range(len(rows)) for path, scale in paths]
    plans += [(i, "alternate", "full_eval", scale) for i in range(len(rows)) for scale in (1.0, 0.0)]
    for i, target, path, scale in plans:
        if time.monotonic() >= deadline:
            summary["stop_reason"] = "no_new_pass_deadline"
            break
        row = rows[i] if target == "gold" else answer_variant(rows[i], rows[i ^ 1]["answer"], tokenizer)
        started = time.perf_counter()
        result = execute_path(model, row, path, "fp32_auto", read_scale=scale, record=False)
        labels = torch.tensor(row["input_ids"][len(row["prompt_input_ids"]):])
        details = score_logits(result.logits, labels, tokenizer)
        key = f"{row['example_id']}-{target}-{path}-reads{scale:g}"
        torch.save({"logits": result.logits, "labels": labels}, output / f"{key}.pt")
        record = {"example_id": row["example_id"], "target": target, "answer": row["answer"],
                  "path": path, "read_scale": scale, "seconds": time.perf_counter() - started,
                  "logits_path": f"{key}.pt", "logits_sha256": file_sha256(output / f"{key}.pt"), **details}
        if target == "gold" and path == "full_eval" and scale == 1:
            references[i] = result.logits
        if path == "blocked":
            record["parity"] = tensor_difference(references[i], result.logits)
            record["parity"]["same_argmax"] = bool(torch.equal(references[i].argmax(-1), result.logits.argmax(-1)))
        del result
        summary["cases"].append(record)
        summary["core_complete"] = len(summary["cases"]) >= core_passes
        atomic_json(output / "summary.json", summary)
        persist()
    indexed = {(r['example_id'], r['target'], r['read_scale']): r for r in summary['cases'] if r['path'] == 'full_eval'}
    for row in rows:
        for scale in (1.0, 0.0):
            gold = indexed.get((row['example_id'], 'gold', scale))
            alternate = indexed.get((row['example_id'], 'alternate', scale))
            if gold and alternate:
                summary['contrasts'].append({'example_id': row['example_id'], 'read_scale': scale,
                    'gold_answer': gold['answer'], 'alternate_answer': alternate['answer'],
                    'alternate_minus_gold_answer_nll': alternate['answer_only_nll'] - gold['answer_only_nll'],
                    'alternate_minus_gold_content_nll': alternate['content_nll'] - gold['content_nll'],
                    'interpretation': 'Positive favors the answer actually assigned in this exact context; token-mean comparisons are length-normalized, not sequence probabilities'})
    summary['complete'] = len(summary['cases']) == len(plans)
    atomic_json(output / 'summary.json', summary)
    persist()
    return summary


@app.function(image=image, gpu="A100-40GB", cpu=2, memory=32768, volumes=volumes,
              timeout=HARD_SECONDS, retries=0, single_use_containers=True)
def diagnose(request, checkpoint_path, expected_sha256, mode="seen"):
    if mode not in ("seen", "clean-remap"):
        raise ValueError("Diagnostic mode must be seen or clean-remap")
    checkpoint = Path(checkpoint_path)
    if not checkpoint.parts or checkpoint.is_absolute() or '..' in checkpoint.parts or checkpoint.parts[0] != 'checkpoints':
        raise ValueError('Expected relative checkpoints path')
    run = CloudRun(**request)
    key = f'association-likelihood:{run.name}'
    owner = {'call_id': modal.current_function_call_id(), 'source_sha256': run.source_sha256,
             'checkpoint': checkpoint_path, 'weights_sha256': expected_sha256, 'mode': mode}
    executions.put(key, owner | {'started_unix': time.time()}, skip_if_exists=True)
    saved = executions[key]
    if any(saved[k] != v for k,v in owner.items()):
        raise ValueError('Diagnostic already belongs to another request')
    if saved.get('attempted'):
        raise RuntimeError('No diagnostic retries authorized')
    executions[key] = saved | {'attempted': True}
    deadline = time.monotonic() + max(0, saved['started_unix'] + START_WORK_SECONDS - time.time())
    prepare_workspace(run)
    output = Path('output') / run.name
    try:
        before = checkpoint_receipt(checkpoint, expected_sha256)
        if before['progress']['step'] != 44:
            raise ValueError('This preregistered diagnostic requires step44')
        ensure_manifest(output / 'request.json', {'run': request, **before, 'hard_seconds': HARD_SECONDS,
                                                'estimated_reserved_dollars': 0.75, 'save_traces': True,
                                                'mode': mode, 'example_ids': list(IDS if mode == 'seen' else CLEAN_IDS)})
        config = TaalQwen3Config.from_pretrained(checkpoint)
        if config.execution_precision != 'fp32' or config.memory_chunk_size != 1:
            raise ValueError('Requires FP32/C1')
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        manifest = json.loads(Path('data/varied_retrieval/manifest.json').read_text())
        if json.loads(tokenizer.backend_tokenizer.to_str()) != manifest['tokenizer_backend'] or tokenizer.special_tokens_map != manifest['special_tokens']:
            raise ValueError('Checkpoint tokenizer differs from frozen dataset')
        model = load_model(str(checkpoint), config, dtype=torch.float32).to('cuda')
        dataset = 'train.jsonl' if mode == 'seen' else 'val_diagnostics.jsonl'
        rows = select_rows([json.loads(line) for line in (Path('data/varied_retrieval') / dataset).read_text().splitlines()], mode)
        result = run_diagnostic(model, tokenizer, rows, output, deadline, artifacts.commit, mode)
        if checkpoint_receipt(checkpoint, expected_sha256) != before:
            raise ValueError('Checkpoint changed during diagnostic')
        atomic_json(output/'complete.json', {'complete':result['complete'], 'core_complete':result['core_complete'],
                                             'checkpoint_unchanged':True, 'wall_seconds':time.time()-saved['started_unix']})
        return result
    finally:
        artifacts.commit()
        cache.commit()


@app.local_entrypoint()
def main(checkpoint: str, weights_sha256: str, run_name: str, launch: bool = False, mode: str = "seen"):
    run = CloudRun(run_name, file_sha256(ROOT/'data/varied_retrieval/manifest.json'),
                   source_fingerprint(ROOT), 'varied-answer-only', HARD_SECONDS/3600, 1)
    print(json.dumps({'run':asdict(run), 'checkpoint':checkpoint, 'sha256':weights_sha256, 'mode':mode}),flush=True)
    if launch:
        call = diagnose.spawn(asdict(run), checkpoint, weights_sha256, mode)
        print(f'ASSOCIATION_LIKELIHOOD_CALL {call.object_id}',flush=True)
        print(json.dumps(call.get()),flush=True)
