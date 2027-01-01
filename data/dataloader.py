"""Single-GPU loading of pre-tokenized, independent training records."""

from functools import partial
import json
from pathlib import Path
import random
from typing import TypedDict, overload

import numpy as np
import torch
from datasets import load_dataset
from jaxtyping import Bool, Int
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from data.retrieval import RetrievalDataset, load_retrieval_splits
from evaluation.storage import file_sha256

from training.config import (
    BridgeMemoryDataConfig,
    BridgeMemoryLossConfig,
    BridgeMemoryRecordRange,
    CausalLMDataConfig,
    CausalLMLossConfig,
    DataConfig,
    LossConfig,
    RecordRange,
)


def has_sequence_length(example, seq_len):
    return len(example["input_ids"]) == seq_len


def fits_causal_sequence(example, seq_len):
    return 2 <= len(example["input_ids"]) <= seq_len


def fits_bridge_sequence(example, seq_len):
    return len(example["input_ids"]) + 1 <= seq_len


def matches_bridge_selection(example, conditions, query_variants):
    return (
        (conditions is None or example["condition"] in conditions)
        and (query_variants is None or example["query_variant"] in query_variants)
    )


def in_record_range(example, index_field, start, end):
    index = example[index_field]
    return index >= start and (end is None or index < end)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


class CausalTokens(TypedDict):
    input_ids: Int[torch.Tensor, "B S"]
    labels: Int[torch.Tensor, "B S"]


class CausalBatch(CausalTokens, total=False):
    attention_mask: Bool[torch.Tensor, "B S"]
    write_mask: Bool[torch.Tensor, "B S"]
    sequence_lengths: Int[torch.Tensor, "B"]


class BridgeTokens(TypedDict):
    input_ids: Int[torch.Tensor, "B S"]
    target_token_ids: Int[torch.Tensor, "B"]
    candidate_token_ids: Int[torch.Tensor, "B K"]
    conditions: list[str]
    query_variants: list[str]


class BridgeBatch(BridgeTokens, total=False):
    write_mask: Bool[torch.Tensor, "B S"]
    labels: Int[torch.Tensor, "B S"]
    delayed_labels: Int[torch.Tensor, "B S"]


class CausalLMCollator:
    def __init__(self, pad_token_id=None):
        if pad_token_id is not None and (type(pad_token_id) is not int or pad_token_id < 0):
            raise ValueError("pad_token_id must be a nonnegative integer")
        self.pad_token_id = pad_token_id

    def __call__(self, examples) -> CausalBatch:
        if not examples:
            raise ValueError("A causal-LM batch must contain at least one example")
        input_rows: list[Int[torch.Tensor, "S_row"]] = []
        label_rows: list[Int[torch.Tensor, "S_row"]] = []
        for example in examples:
            ids: Int[torch.Tensor, "S_row"] = torch.tensor(example["input_ids"], dtype=torch.long)
            values = example.get("labels")
            if values is None:
                values = example["input_ids"]
            row_labels: Int[torch.Tensor, "S_row"] = torch.tensor(values, dtype=torch.long)
            if ids.ndim != 1 or row_labels.shape != ids.shape or not (row_labels[1:] != -100).any():
                raise ValueError("Each causal-LM example must match input shape and supervise a next token")
            if not ((row_labels == -100) | (row_labels == ids)).all():
                raise ValueError("Causal-LM labels must equal the input tokens or the ignore index")
            input_rows.append(ids)
            label_rows.append(row_labels)
        lengths: Int[torch.Tensor, "B"] = torch.tensor([len(row) for row in input_rows])
        if len(set(lengths.tolist())) == 1:
            return {"input_ids": torch.stack(input_rows), "labels": torch.stack(label_rows)}
        if self.pad_token_id is None:
            raise ValueError("Variable-length minibatches require an explicit tokenizer pad token")
        # Right padding preserves each real token's position and causal history.
        # Padded terminal memory states are discarded, never continued as sessions.
        B, S = len(examples), int(lengths.max())
        input_ids: Int[torch.Tensor, "B S"] = torch.full((B, S), self.pad_token_id, dtype=torch.long)
        labels: Int[torch.Tensor, "B S"] = torch.full((B, S), -100, dtype=torch.long)
        attention_mask: Bool[torch.Tensor, "B S"] = torch.arange(S).unsqueeze(0) < lengths.unsqueeze(1)
        for B_index, (ids, targets) in enumerate(zip(input_rows, label_rows)):
            input_ids[B_index, :len(ids)] = ids
            labels[B_index, :len(ids)] = targets
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask,
                "write_mask": attention_mask.clone(), "sequence_lengths": lengths}


class BridgeMemoryCollator:
    def __init__(
        self, all_tokens_weight: float, delayed_answer_weight: float,
        query_fresh_writes_enabled: bool = True,
    ):
        self.all_tokens_weight = all_tokens_weight
        self.delayed_answer_weight = delayed_answer_weight
        if type(query_fresh_writes_enabled) is not bool:
            raise ValueError("query_fresh_writes_enabled must be boolean")
        self.query_fresh_writes_enabled = query_fresh_writes_enabled

    def __call__(self, examples) -> BridgeBatch:
        rows = [
            list(example["input_ids"]) + [int(example["target_token_id"])]
            for example in examples
        ]
        sequence_lengths = {len(row) for row in rows}
        if len(sequence_lengths) != 1:
            raise ValueError(
                "Bridge-memory examples in one batch must have equal sequence lengths"
            )
        candidate_counts = {
            len(example["candidate_token_ids"]) for example in examples
        }
        if len(candidate_counts) != 1:
            raise ValueError(
                "Bridge-memory examples in one batch must have equal candidate counts"
            )
        input_ids: Int[torch.Tensor, "B S"] = torch.tensor(rows, dtype=torch.long)
        targets: Int[torch.Tensor, "B"] = torch.tensor(
            [int(example["target_token_id"]) for example in examples],
            dtype=torch.long,
        )
        batch: BridgeBatch = {
            "input_ids": input_ids,
            "target_token_ids": targets,
            "candidate_token_ids": torch.tensor(
                [example["candidate_token_ids"] for example in examples],
                dtype=torch.long,
            ),
            "conditions": [example["condition"] for example in examples],
            "query_variants": [example["query_variant"] for example in examples],
        }
        if not self.query_fresh_writes_enabled:
            write_mask: Bool[torch.Tensor, "B S"] = torch.ones_like(input_ids, dtype=torch.bool)
            for B_index, example in enumerate(examples):
                boundary = example.get("final_query_position")
                if type(boundary) is not int or not 0 < boundary < len(example["input_ids"]):
                    raise ValueError("No-fresh query training requires a valid final_query_position")
                # Suppress only the fresh inner key-to-value gradient. Carried
                # momentum, forgetting and the outer answer-loss graph remain.
                write_mask[B_index, boundary:] = False
            batch["write_mask"] = write_mask
        if self.all_tokens_weight > 0:
            batch["labels"] = input_ids.clone()
        if self.delayed_answer_weight > 0:
            delayed_labels: Int[torch.Tensor, "B S"] = torch.full_like(input_ids, -100)
            delayed_labels[:, -1] = targets
            batch["delayed_labels"] = delayed_labels
        return batch


@overload
def create_dataloader(
    config: BridgeMemoryDataConfig,
    records: BridgeMemoryRecordRange,
    loss: BridgeMemoryLossConfig,
    shuffle: bool,
    seed: int,
) -> DataLoader: ...


@overload
def create_dataloader(
    config: CausalLMDataConfig,
    records: RecordRange,
    loss: CausalLMLossConfig,
    shuffle: bool,
    seed: int,
) -> DataLoader: ...


def create_dataloader(
    config: DataConfig,
    records: RecordRange,
    loss: LossConfig,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Stream independent causal-LM or bridge-memory training records."""
    batch_size = config.batch_size
    seq_len = config.seq_len
    num_workers = config.num_workers
    for name, value, minimum in (
        ("batch_size", batch_size, 1), ("seq_len", seq_len, 1), ("num_workers", num_workers, 0),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    start, end = records.start, records.end
    if start < 0 or (end is not None and end <= start):
        raise ValueError("Expected a nonempty half-open record range [start, end)")
    if isinstance(config, CausalLMDataConfig):
        if not isinstance(loss, CausalLMLossConfig) or type(records) is not RecordRange:
            raise TypeError("CausalLMDataConfig requires causal-LM loss and record-range types")
    elif isinstance(config, BridgeMemoryDataConfig):
        if not isinstance(loss, BridgeMemoryLossConfig) or not isinstance(records, BridgeMemoryRecordRange):
            raise TypeError("BridgeMemoryDataConfig requires bridge-memory loss and record-range types")
    else:
        raise TypeError(f"Unsupported data config: {type(config).__name__}")

    if isinstance(config, CausalLMDataConfig) and config.split_files:
        if num_workers != 0 or not config.variable_length:
            raise ValueError("Resumable retrieval requires variable-length episodes and no workers")

        if records.split not in {"train", "val"} or records.start != 0 or records.end is not None:
            raise ValueError("Retrieval loads whole train/val splits only")

        splits, manifest = load_retrieval_splits(config)
        identity = {
            "manifest_sha256": file_sha256(Path(config.manifest_path)),
            "file_sha256": manifest["files"][records.split]["sha256"],
            "split": records.split,
        }
        dataset = RetrievalDataset(
            splits[records.split], seed, shuffle and not config.preserve_order, identity,
        )
        pad_token_id = None
        if batch_size > 1:
            tokenizer = Tokenizer.from_str(json.dumps(manifest["tokenizer_backend"]))
            special_tokens = manifest["special_tokens"]
            # EOS is a valid right-padding value when the tokenizer has no
            # dedicated pad token; masks exclude it from attention and loss.
            padding_token = special_tokens.get("pad_token") or special_tokens.get("eos_token")
            if not isinstance(padding_token, str):
                raise ValueError("Dataset tokenizer must define a padding or EOS token")
            pad_token_id = tokenizer.token_to_id(padding_token)
            if pad_token_id is None:
                raise ValueError("Dataset tokenizer does not define its advertised padding token")
        return DataLoader(
            dataset, batch_size=batch_size, num_workers=0, collate_fn=CausalLMCollator(pad_token_id),
            generator=torch.Generator().manual_seed(seed),
        )

    load_options = {}
    if config.revision is not None:
        load_options["revision"] = config.revision
    # Parquet predicates skip unrelated row groups before streaming. ProLong
    # ranges address source records; bridge ranges address fact IDs.
    index_field = "source_record_index" if isinstance(config, CausalLMDataConfig) else "fact_id"
    filters = []
    if start:
        filters.append((index_field, ">=", start))
    if end is not None:
        filters.append((index_field, "<", end))
    local_dataset = config.dataset_id.endswith(".jsonl")
    if local_dataset and not Path(config.dataset_id).is_file():
        raise FileNotFoundError(config.dataset_id)
    if filters and not local_dataset:
        load_options["filters"] = filters
    if local_dataset:
        dataset = load_dataset(
            "json", data_files={"train": config.dataset_id},
            split="train", streaming=True,
        )
    else:
        load_args = [config.dataset_id]
        if isinstance(config, BridgeMemoryDataConfig):
            load_args.append(config.dataset_config)
        dataset = load_dataset(*load_args, split=records.split, streaming=True, **load_options)
    if filters or local_dataset:
        # Keep the semantic guard even when a custom dataset builder ignores
        # Parquet pushdown; normally the predicate was already applied cheaply.
        dataset = dataset.filter(partial(
            in_record_range, index_field=index_field, start=start, end=end,
        ))
    if isinstance(config, CausalLMDataConfig):
        predicate = fits_causal_sequence if config.variable_length else has_sequence_length
        dataset = dataset.filter(partial(predicate, seq_len=seq_len))
        if not local_dataset:
            dataset = dataset.select_columns(["input_ids"])
        collator = CausalLMCollator()
    else:
        dataset = dataset.filter(partial(fits_bridge_sequence, seq_len=seq_len))
        dataset = dataset.filter(partial(
            matches_bridge_selection,
            conditions=records.conditions,
            query_variants=records.query_variants,
        ))
        columns = [
            "input_ids", "target_token_id", "candidate_token_ids",
            "condition", "query_variant",
        ]
        if not config.query_fresh_writes_enabled:
            columns.append("final_query_position")
        dataset = dataset.select_columns(columns)
        collator = BridgeMemoryCollator(
            all_tokens_weight=loss.all_tokens_weight,
            delayed_answer_weight=loss.delayed_answer_weight,
            query_fresh_writes_enabled=config.query_fresh_writes_enabled,
        )
    if shuffle and not (isinstance(config, CausalLMDataConfig) and config.preserve_order):
        dataset = dataset.shuffle(seed=seed, buffer_size=config.shuffle_buffer_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )
