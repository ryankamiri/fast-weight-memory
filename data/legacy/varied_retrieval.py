"""Generate varied single-fact retrieval and controlled missing-fact diagnostics."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random

from transformers import AutoTokenizer

from data.legacy.balanced_retrieval import SPLITS, token_span
from data.legacy.taal_conflict_control import MODEL_ID, MODEL_REVISION
from data.legacy.taal_workshop import SOURCES, SOURCE_REVISION
from evaluation.storage import atomic_json, file_sha256


ROOT = Path("data/varied_retrieval")
VERSION = "varied-single-fact-v1"
ABSTENTION = "no answer"
ADJECTIVES = (
    "amber", "ancient", "autumn", "azure", "brisk", "bronze", "calm", "cedar",
    "cobalt", "coral", "crimson", "crystal", "distant", "early", "gentle", "golden",
    "green", "hidden", "ivory", "lunar", "misty", "quiet", "scarlet", "silver",
    "snowy", "solar", "steady", "summer", "velvet", "violet", "warm", "winter",
)
NOUNS = (
    "anchor", "apple", "arch", "arrow", "basket", "beacon", "bell", "birch",
    "bridge", "brook", "cabin", "candle", "canvas", "castle", "chest", "cloud",
    "comet", "compass", "coral", "crane", "dawn", "desert", "drum", "eagle",
    "elm", "falcon", "feather", "fern", "field", "flame", "forest", "fountain",
    "garden", "glacier", "grove", "harbor", "hill", "island", "jewel", "lake",
    "lantern", "leaf", "maple", "meadow", "moon", "mountain", "ocean", "orchid",
    "owl", "pearl", "pine", "planet", "pond", "raven", "reef", "river",
    "shell", "sparrow", "star", "stone", "tower", "valley", "willow", "wing",
)
FACT_TEMPLATES = (
    "The access value for {key} is {value}.",
    "Record {key} has the value {value}.",
    "The identifier {key} is associated with {value}.",
    "Store {value} as the value assigned to {key}.",
    "The entry named {key} records {value} as its value.",
    "For the record called {key}, the assigned value is {value}.",
)
QUERY_TEMPLATES = (
    "What value is assigned to {key}?",
    "What is the recorded value for {key}?",
    "Give the value associated with {key}.",
    "Which value belongs to the record {key}?",
)


@dataclass(frozen=True)
class VariedRetrievalConfig:
    seed: int = 20261130
    train_examples: int = 2048
    val_examples: int = 512
    test_examples: int = 512
    diagnostic_families: int = 32
    kv_window: int = 128
    gaps: tuple[int, ...] = (192, 256, 384, 512)
    prefix_lengths: tuple[int, ...] = (0, 64, 128, 256)
    max_sequence_tokens: int = 1024

    def validate(self):
        for count in (self.train_examples, self.val_examples, self.test_examples):
            if type(count) is not int or count < 32 or count % 32:
                raise ValueError("Split sizes must be positive multiples of 32")

        if not 1 <= self.diagnostic_families <= min(self.val_examples, self.test_examples):
            raise ValueError("Diagnostic families must fit both evaluation splits")

        if self.kv_window < 1 or not self.gaps or min(self.gaps) <= self.kv_window:
            raise ValueError("Every requested gap must exceed the KV window")

        if not self.prefix_lengths or min(self.prefix_lengths) < 0:
            raise ValueError("Prefix lengths must be nonnegative")

        if max(self.gaps) + max(self.prefix_lengths) + 128 > self.max_sequence_tokens:
            raise ValueError("Sequence budget must fit the longest layout and answer")


def stable_rng(seed, identity):
    digest = hashlib.sha256(f"{seed}/{identity}".encode()).hexdigest()
    return random.Random(digest)


def load_document_pools(root, tokenizer):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["source_revision"] != SOURCE_REVISION or manifest["tokenizer_revision"] != MODEL_REVISION:
        raise ValueError("Natural-text pools must use the pinned source and tokenizer")

    pools = {}
    seen = set()
    for source in SOURCES:
        path = root / f"pool-{source}.jsonl"
        if file_sha256(path) != manifest["files"][path.name]:
            raise ValueError(f"Source pool checksum mismatch: {source}")

        documents = []
        for line in path.read_text().splitlines():
            document = json.loads(line)
            text = tokenizer.decode(document["input_ids"], skip_special_tokens=True)
            content_hash = hashlib.sha256(text.encode()).hexdigest()
            if content_hash in seen or len(document["input_ids"]) < 1050:
                continue
            seen.add(content_hash)
            documents.append(document | {"excerpt_sha256": content_hash})
        pools[source] = documents
    return pools


def partition_documents(pools):
    splits = {split: [] for split in SPLITS}
    hashes = set()
    for source in SOURCES:
        documents = []
        for document in sorted(pools[source], key=lambda item: item["document_sha256"]):
            digest = document["document_sha256"]
            if digest not in hashes:
                hashes.add(digest)
                documents.append(document)
        if len(documents) < 20:
            raise ValueError(f"Need at least 20 distinct source documents for {source}")

        train_end = len(documents) * 7 // 10
        val_end = train_end + (len(documents) - train_end) // 2
        for split, selected in zip(SPLITS, (documents[:train_end], documents[train_end:val_end], documents[val_end:])):
            splits[split].extend(selected)
    return splits


def sample_values(config, split, count, kind, used):
    rng = stable_rng(config.seed, f"values/{split}/{kind}")
    if kind == "words":
        adjectives = {"train": ADJECTIVES[:24], "val": ADJECTIVES[24:28], "test": ADJECTIVES[28:]}[split]
        candidates = []
        for adjective in adjectives:
            for noun in NOUNS:
                candidates.append(f"{adjective} {noun}")
        rng.shuffle(candidates)
        if count > len(candidates):
            raise ValueError("Word-value pool cannot satisfy the requested unique answers")
        values = candidates[:count]
    else:
        values = []
        while len(values) < count:
            digits = 3 + len(values) % 5
            value = str(rng.randrange(10 ** (digits - 1), 10 ** digits))
            if value not in used:
                values.append(value)
                used.add(value)
    used.update(values)
    return values


def render(tokenizer, config, family, key, value, prefix, filler, template, question, metadata):
    fact = FACT_TEMPLATES[template].format(key=key, value=value)
    if not metadata.get("answerable", True):
        fact = ""
    context = prefix + "\n\n" + fact + "\n\n" + filler
    query = "\n\n" + QUERY_TEMPLATES[question].format(key=key)
    query += f" Return only the value. If the record is absent, return {ABSTENTION}.\nAnswer:"
    prompt = context + query
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    prompt_ids = list(encoded["input_ids"])
    query_start = token_span(encoded["offset_mapping"], len(context), len(prompt))[0]
    spans = []
    if fact:
        start = len(prefix) + 2
        spans.append(token_span(encoded["offset_mapping"], start, start + len(fact)))
    gap = query_start - spans[-1][1] if spans else None
    answer = value if fact else ABSTENTION
    answer_ids = tokenizer.encode(" " + answer, add_special_tokens=False)
    ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]
    if not answer_ids or len(ids) > config.max_sequence_tokens:
        raise ValueError("Answer or sequence exceeds the retrieval contract")

    if tokenizer.unk_token_id is not None and tokenizer.unk_token_id in ids:
        raise ValueError("Unknown tokens cannot represent a retrieval problem")

    details = metadata | {
        "family_id": family, "query_key": key, "bindings": {key: value} if fact else {},
        "fact_count": int(bool(fact)), "fact_token_spans": spans,
        "query_start_token": query_start, "verified_gap_tokens": gap,
        "kv_window": config.kv_window, "answer_token_count": len(answer_ids),
        "answerable": bool(fact), "abstention_response": ABSTENTION,
        "template": template, "question_template": question,
        "prefact_text": prefix, "filler_text": filler,
    }
    return {
        "example_id": f"{family}-{metadata['variant']}", "group_id": family,
        "prompt": prompt, "answer": answer, "prompt_input_ids": prompt_ids,
        "input_ids": ids, "labels": [-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_token_id],
        "metadata": details,
    }


def natural_example(tokenizer, config, documents, family, key, value, layout, metadata, used_contexts, original=None):
    rng = stable_rng(config.seed, f"{family}/{metadata['variant']}")
    gap = config.gaps[(layout // 8) % len(config.gaps)]
    prefix_tokens = config.prefix_lengths[(layout // 32) % len(config.prefix_lengths)]
    template = rng.randrange(4)
    if metadata["split"] != "train" and (layout // 4) % 2:
        template = 4 + (layout // 128) % 2
    question = rng.randrange(len(QUERY_TEMPLATES))
    if original is not None:
        template = original["template"]
        question = original["question_template"]
        gap = original["verified_gap_tokens"]
    for attempt in range(100):
        document = rng.choice(documents)
        count = prefix_tokens + gap + 40
        start = rng.randrange(len(document["input_ids"]) - count)
        prefix = tokenizer.decode(document["input_ids"][start:start + prefix_tokens], skip_special_tokens=True)
        if original is not None:
            prefix = original["prefact_text"]
        post_start = start + prefix_tokens
        filler_count = gap
        for extra in range(32):
            filler = tokenizer.decode(document["input_ids"][post_start:post_start + filler_count], skip_special_tokens=True)
            if "\ufffd" in prefix + filler or value.casefold() in (prefix + filler).casefold() or key in prefix + filler:
                break
            context_hash = hashlib.sha256((prefix + "\n" + filler).encode()).hexdigest()
            filler_hash = hashlib.sha256(filler.encode()).hexdigest()
            details = metadata | {
                "requested_gap_tokens": metadata.get("requested_gap_tokens", gap), "requested_prefix_tokens": prefix_tokens,
                "filler_source": document["source"], "document_sha256": document["document_sha256"],
                "source_token_start": start, "source_token_end": post_start + filler_count,
                "filler_token_start": post_start,
                "context_sha256": context_hash,
                "filler_sha256": filler_hash,
                "template_exposure": "familiar" if template < 4 else "held_out",
            }
            if original is not None:
                details.update(
                    source_token_start=post_start,
                    prefix_document_sha256=original["document_sha256"],
                    prefix_source_token_start=original["source_token_start"],
                    prefix_source_token_end=original["filler_token_start"],
                )
            row = render(tokenizer, config, family, key, value, prefix, filler, template, question, details)
            difference = gap - row["metadata"]["verified_gap_tokens"]
            if difference > 0 or (original is not None and difference != 0):
                filler_count += difference
                continue
            if context_hash in used_contexts or filler_hash in used_contexts:
                break
            used_contexts.add(context_hash)
            used_contexts.add(filler_hash)
            return row
    raise ValueError(f"Could not sample a unique, answer-free natural passage for {family}")


def diagnostics(tokenizer, config, rows, documents, split, used_contexts):
    controls = []
    rng = stable_rng(config.seed, f"diagnostics/{split}")
    cells = {}
    for row in rows:
        cell = tuple(row["metadata"][field] for field in ("answer_kind", "value_exposure", "template_exposure", "requested_gap_tokens"))
        cells.setdefault(cell, []).append(row)
    groups = list(cells.values())
    rng.shuffle(groups)
    candidates = []
    while len(candidates) < config.diagnostic_families:
        for group in groups:
            if group and len(candidates) < config.diagnostic_families:
                candidate = rng.choice(group)
                group.remove(candidate)
                candidates.append(candidate)
    for original in candidates:
        metadata = original["metadata"]
        family = metadata["family_id"]
        controls.append(original)
        alternatives = []
        for candidate in rows:
            candidate_meta = candidate["metadata"]
            if candidate["answer"] != original["answer"] and candidate_meta["answer_kind"] == metadata["answer_kind"]:
                if candidate_meta["answer_token_count"] == metadata["answer_token_count"]:
                    if candidate["answer"].casefold() not in (metadata["prefact_text"] + metadata["filler_text"]).casefold():
                        alternatives.append(candidate["answer"])
        if not alternatives:
            raise ValueError("No same-length alternate value for a diagnostic")

        alternate = rng.choice(alternatives)
        for variant, value in (("remapped", alternate), ("missing", original["answer"])):
            changed = metadata | {"variant": variant, "answerable": variant != "missing",
                                  "original_answer": original["answer"], "value_exposure": "diagnostic"}
            row = render(tokenizer, config, family, metadata["query_key"], value,
                         metadata["prefact_text"], metadata["filler_text"],
                         metadata["template"], metadata["question_template"], changed)
            controls.append(row)
        # Filler changes are measured separately from the controlled label remapping.
        changed = natural_example(tokenizer, config, documents, family, metadata["query_key"],
                                  original["answer"], metadata["layout"],
                                  metadata | {"variant": "changed_filler"}, used_contexts, metadata)
        controls.append(changed)
    return controls


def build_bundle(tokenizer, config, pools):
    config.validate()
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError("Generation needs a fast tokenizer and EOS token")

    documents = partition_documents(pools)
    used_values = set()
    train_values = {}
    for kind in ("words", "number"):
        train_values[kind] = sample_values(config, "train", config.train_examples // 2, kind, used_values)
    bundle = {}
    used_contexts = set()
    for split in SPLITS:
        count = getattr(config, f"{split}_examples")
        values = train_values
        if split != "train":
            values = {}
            for kind in ("words", "number"):
                familiar = stable_rng(config.seed, f"familiar/{split}/{kind}").choices(train_values[kind], k=count // 4)
                novel = sample_values(config, split, count // 4, kind, used_values)
                values[kind] = []
                for known, new in zip(familiar, novel):
                    values[kind].extend((known, new))
        rows = []
        for index in range(count):
            family_index = index // 2 if split == "train" else index
            layout = family_index
            kind = "words" if layout % 2 == 0 else "number"
            value_index = (index // 4) * 2 + index % 2 if split == "train" else index // 2
            value = values[kind][value_index]
            family = f"varied-{split}-{family_index:06d}"
            key = "R" + hashlib.sha256(f"{config.seed}/{family}".encode()).hexdigest()[:8]
            variant = f"assignment{index % 2}" if split == "train" else "original"
            exposure = "training" if split == "train" else ("familiar" if value_index % 2 == 0 else "held_out")
            metadata = {"split": split, "variant": variant, "answer_kind": kind,
                        "value_exposure": exposure, "layout": layout}
            rows.append(natural_example(tokenizer, config, documents[split], family, key, value,
                                        layout, metadata, used_contexts))
        # Keep both assignments adjacent so early training probes have seen both.
        rng = stable_rng(config.seed, f"order/{split}")
        if split == "train":
            pairs = [rows[index:index + 2] for index in range(0, len(rows), 2)]
            rng.shuffle(pairs)
            rows = [row for pair in pairs for row in pair]
        else:
            rng.shuffle(rows)
        bundle[split] = rows
    for split in ("val", "test"):
        bundle[f"{split}_diagnostics"] = diagnostics(tokenizer, config, bundle[split], documents[split], split, used_contexts)
    return bundle, documents


def write_bundle(tokenizer, config, pools, destination):
    if destination.exists():
        raise ValueError("Use a new destination; never overwrite a versioned dataset")

    bundle, documents = build_bundle(tokenizer, config, pools)
    manifest = {
        "generator_version": VERSION, "generator_sha256": file_sha256(Path(__file__)),
        "config": asdict(config), "tokenizer": MODEL_ID, "tokenizer_revision": MODEL_REVISION,
        "tokenizer_backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "special_tokens": tokenizer.special_tokens_map,
        "source_repo": "princeton-nlp/prolong-data-64K", "source_revision": SOURCE_REVISION,
        "split_unit": "record family and exact source document; parent book identities unavailable",
        "abstention": "no answer; separate diagnostic only, no unanswerable training episodes",
        "documents": {}, "files": {},
    }
    for split, selected in documents.items():
        manifest["documents"][split] = []
        for document in selected:
            manifest["documents"][split].append({name: document[name] for name in
                ("document_sha256", "source", "source_record", "document_index")})
    summary = {}
    destination.mkdir(parents=True)
    for name, rows in bundle.items():
        path = destination / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        manifest["files"][name] = {"sha256": file_sha256(path), "rows": len(rows)}
        summary[name] = {
            "rows": len(rows), "families": len({row["metadata"]["family_id"] for row in rows}),
            "unique_values": len({row["answer"] for row in rows}),
            "answer_kinds": dict(Counter(row["metadata"]["answer_kind"] for row in rows)),
            "value_exposure": dict(Counter(row["metadata"]["value_exposure"] for row in rows)),
            "sequence_tokens": [min(len(row["input_ids"]) for row in rows), max(len(row["input_ids"]) for row in rows)],
            "answer_tokens": [min(row["metadata"]["answer_token_count"] for row in rows), max(row["metadata"]["answer_token_count"] for row in rows)],
        }
    atomic_json(destination / "manifest.json", manifest)
    atomic_json(destination / "validation.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-root", type=Path, default=Path("data/taal_cpt"))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    pools = load_document_pools(args.pool_root, tokenizer)
    print(json.dumps(write_bundle(tokenizer, VariedRetrievalConfig(), pools, args.output), indent=2))


if __name__ == "__main__":
    main()
