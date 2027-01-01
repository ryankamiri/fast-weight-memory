"""Controlled RULER-derived recovery: repeated, counterbalanced single-token words."""

import json
from pathlib import Path

from evaluation.storage import atomic_json, file_sha256

VALUES = ("bronze", "candle", "coral", "star", "green", "castle", "cedar", "maple")
DESIGN = "ruler-word-recovery-v1"


def render(tokenizer, key, value, filler, family, variant, split, gap=160):
    prefix = "A special magic word is hidden within the following text. Make sure to memorize it. I will quiz you about the word afterwards.\n"
    fact = f"One of the special magic words for {key} is: {value}.\n"
    query = f"\nWhat is the special magic word for {key} mentioned in the provided text? The special magic word for {key} mentioned in the provided text is"
    filler_ids = tokenizer.encode((filler + " ") * 100, add_special_tokens=False)
    start = len(prefix) + fact.index(value)
    end = start + len(value)
    for count in range(32, 200):
        body = prefix + fact + tokenizer.decode(filler_ids[:count])
        text = body + query
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        positions = [
            i
            for i, (a, b) in enumerate(encoded["offset_mapping"])
            if a < end and b > start
        ]
        query_start = next(
            i for i, (a, b) in enumerate(encoded["offset_mapping"]) if b > len(body)
        )
        if query_start - positions[-1] - 1 == gap:
            break
    else:
        raise ValueError("Unable to render exact verified eviction gap")
    answer = tokenizer.encode(" " + value, add_special_tokens=False)
    if len(answer) != 1 or len(positions) != 1 or ids[positions[0]] != answer[0]:
        raise ValueError(
            "Recovery requires one identical stored/supervised value token"
        )
    target = answer + [tokenizer.eos_token_id]
    return dict(
        example_id=family + "-" + str(variant),
        index=family + "-" + str(variant),
        group_id=family,
        prompt=text,
        input=text,
        answer=value,
        outputs=[value],
        prompt_input_ids=ids,
        input_ids=ids + target,
        labels=[-100] * len(ids) + target,
        metadata=dict(
            split=split,
            family_id=family,
            query_key=key,
            bindings={key: value},
            answer_kind="words",
            verified_gap_tokens=gap,
            query_start_token=query_start,
            gap_to_prompt_end=len(ids) - positions[-1] - 1,
            beyond_kv128=True,
            value_token_span=[positions[0], positions[0] + 1],
            fact_token_spans=[[positions[0], positions[0] + 1]],
            condition="counterbalanced-recovery",
            value_exposure="known-word-component-new-whole-answer",
            filler_text=filler,
        ),
    )


def build(tokenizer, word_metadata, numeric_metadata, phrase_cohorts, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Never overwrite frozen recovery data")
    word = json.loads(Path(word_metadata).read_text())
    numeric = json.loads(Path(numeric_metadata).read_text())
    if word["progress"]["step"] != 1920 or numeric["progress"]["step"] != 256:
        raise ValueError(
            "Expected successful broader-word1920 and directnumeric256 parents"
        )
    if any(
        len(tokenizer.encode(" " + v, add_special_tokens=False)) != 1 for v in VALUES
    ):
        raise ValueError("Inventory is not single-token under actual tokenizer")
    source = json.loads(Path(phrase_cohorts).read_text())
    regression = source["regression"][:8]
    if len(regression) != 8:
        raise ValueError("Need eight original phrase controls")
    for row in regression:
        row.update(
            outputs=[row["answer"]], input=row["prompt"], index=row["example_id"]
        )
    output.mkdir(parents=True)
    manifest = dict(
        generator_version="binding-learnability-v1",
        design_version=DESIGN,
        generator_sha256=file_sha256(Path(__file__)),
        config={"kv_window": 128},
        inventory=list(VALUES),
        files={},
        tokenizer_backend=json.loads(tokenizer.backend_tokenizer.to_str()),
        special_tokens=tokenizer.special_tokens_map,
        parents={
            "successful-word": {
                "step": 1920,
                "metadata_sha256": file_sha256(Path(word_metadata)),
            },
            "numeric-adapted": {
                "step": 256,
                "metadata_sha256": file_sha256(Path(numeric_metadata)),
            },
        },
        provenance={"phrase_cohorts_sha256": file_sha256(Path(phrase_cohorts))},
        design={
            "train_unique": 32,
            "val": 128,
            "test": 128,
            "updates": 128,
            "batch_size": 4,
            "presentations": 512,
            "passes": 16,
            "gap_after_value_to_query_start": 160,
            "kv_window": 128,
            "value_scope": "Familiar components; single-word whole answers and EOS position are new",
            "split_unit": "Disjoint record keys and controlled filler strings; shared eight-word inventory",
            "claim": "Controlled RULER-derived recovery, not official benchmark results",
        },
    )
    for split, keys, fillers in [("train", 4, 2), ("val", 8, 4), ("test", 8, 4)]:
        rows = []
        for k in range(keys):
            for f in range(fillers):
                family = f"recovery-{split}-key{k}-filler{f}"
                filler = f"The {split} passage {f} describes a quiet room. A person sits beside the table and opens a book. Nothing else happens."
                for v in range(4):
                    value = VALUES[((k * fillers + f) * 4 + v) % 8]
                    rows.append(
                        render(
                            tokenizer,
                            f"RECOVERY{split.upper()}{k}",
                            value,
                            filler,
                            family,
                            v,
                            split,
                        )
                    )
        for offset in range(0, len(rows), 4):
            block = rows[offset : offset + 4]
            spans = {tuple(r["metadata"]["value_token_span"]) for r in block}
            if len(spans) != 1:
                raise ValueError("Counterfactual positions changed")
            a, b = next(iter(spans))
            if (
                len(
                    {
                        tuple(r["prompt_input_ids"][:a] + r["prompt_input_ids"][b:])
                        for r in block
                    }
                )
                != 1
            ):
                raise ValueError("Counterfactual changed tokens outside value")
        path = output / (split + ".jsonl")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest["files"][split] = {"rows": len(rows), "sha256": file_sha256(path)}
    atomic_json(output / "regression.json", regression)
    manifest["regression_sha256"] = file_sha256(output / "regression.json")
    atomic_json(output / "manifest.json", manifest)
    return manifest
