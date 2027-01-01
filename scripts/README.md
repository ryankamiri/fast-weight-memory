# CoNAM code guide

## Frozen model

Start with `Neural` in [modal_review1217.py](modal_review1217.py). Its
`prefill` method processes a passage in blocks, checks that the passage KV
cache is gone and returns the updated memory banks. `ask` calls `read` for
each answer token using those banks.

| To inspect | Follow |
| --- | --- |
| Block processing and question scoring | `encode` and `logits` in [modal_campaign172.py](modal_campaign172.py) |
| Fast-weight updates and MLP reads | `update` and `read` in [modal_write171.py](modal_write171.py) |
| Local addressing | `Adapter.address` in [modal_identity196.py](modal_identity196.py) |
| Passage, question and head dimensions | [memory_shapes.py](../architectures/taal/qwen/memory_shapes.py) |
| Reproduce training streams and frozen evaluation panels | [Dataset guide](../data/conam/README.md) |
| Recompute paper tables and quantitative figures | [Offline replay](../evaluation/conam/README.md) |
| Controlled changes to readout and addressing | [Study 256](modal_conam256.py) |

Some numbered study files still supply functions to the frozen model. Check
their callers before moving them. Keep experiment-specific switches and
checkpoint selection in the runners.

## Historical Qwen pilots

[Studies 114–127](legacy/qwen_pilots/) contain the early architecture
comparisons, their runners and two supporting modules.

- [pilot_memory.py](legacy/qwen_pilots/pilot_memory.py) builds the pilot
  variants and scores a full prefix.
- [pilot_cache.py](legacy/qwen_pilots/pilot_cache.py) carries state between
  inference calls to test whether streaming produces the same predictions.
  Its sliding KV window and eight-token memory updates belong to those pilots.

The pilot runners keep their filenames and experiment identifiers. For example,
the module path for study 121b is now
`scripts.legacy.qwen_pilots.modal_cache_parity`. Source fingerprints include file
paths, so use the recorded revision for exact historical replays.

## Historical static baseline

[Study 65](modal_matched_memory.py) compares TaaL with Gated DeltaNet and a
[stateless residual MLP](../architectures/taal/legacy/static_adapter.py).
The MLP controls for extra trainable parameters. Only `adapter_type="static"`
loads it. Older checkpoints keep their original `static_adapter_width` field
and parameter names.
