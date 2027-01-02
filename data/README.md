# Data

[Rebuild CoNAM datasets](conam/README.md) to reproduce the training streams
and evaluation panels. For inference on tokenized passages and questions,
start with the [CPU example](../README.md#try-it-on-cpu).

The earlier training stack uses [retrieval.py](retrieval.py),
[dataloader.py](dataloader.py) and [prolong.py](prolong.py). Historical
generators under `data/legacy/` are local. Use the original revision for
experiments whose source fingerprints include file paths.
