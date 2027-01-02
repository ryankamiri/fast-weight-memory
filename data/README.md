# Dataset code

| Task | Entry point |
| --- | --- |
| Run a trained CoNAM model | [Frozen model guide](../scripts/README.md). The model takes a tokenized passage and question. No dataset generator is imported. |
| Rebuild the training streams or paper evaluation panels | [CoNAM reproduction guide](conam/README.md) |
| Read existing retrieval splits or pretraining data | [retrieval.py](retrieval.py), [dataloader.py](dataloader.py), [prolong.py](prolong.py) |
| Revisit earlier TaaL experiments | [Legacy generators, recipes and workshop manifest](legacy/) |

For historical commands, replace the generator module prefix `data.` with
`data.legacy.`, for example `python -m data.legacy.taal_workshop`.
Existing generated datasets keep their original locations. Source fingerprints
include paths, so use the recorded code revision for historical runs that check them.
