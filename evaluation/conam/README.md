# Reproduce CoNAM results

Run from the repository root. The scorer uses saved generations and original
study inputs. It needs no GPU, network connection or inference service.

```bash
python -m evaluation.conam.reproduce
python -m evaluation.conam.reproduce --plots --checkpoints /path/to/frozen-234
```

The second command also renders PNG and vector PDF figures with Matplotlib
and verifies both checkpoint hashes and dimensions using CPU metadata.
The two flags work independently. The default run uses the small [shape
snapshot](shapes.json) and needs no weights.

The private archive is required. A checkout alone supports the unit tests,
not an end-to-end replay. The [input inventory](inputs.json) lists the exact
files and SHA-256 digests. All paths are relative to `experiment_results/taal`
(or `--archive`) except `trace.json`, which defaults to
`output/pdf/conam/write-strength/trace.json` (override with `--trace`).
Keep raw predictions, passages, training logs and checkpoints out of Git.
For input generation, see [the separate dataset replay](../../data/conam/README.md).

## Results

Runs compare every result with [the frozen reference](reference.json) before
writing nine CSV files and `results.json` to `output/conam-replay` or
`--output`. Differences raise an error with the exhibit and cell. Plotting
uses the recomputed series and redraws the quantitative panels. The original
draw.io styling and the three explanatory schematics are outside this replay.

| Exhibit | Evidence | Scoring rule |
| --- | --- | --- |
| 1a, 1b | Locked questions from 263 and decoded generations from 264 | First standalone compound on word RULER. Original BABILong scorer with the question. Pool raw successes before rounding. |
| 2 | 235, 256, 259 | Match controls and use the first designated question per passage. Compare the first ID and the full decoded answer separately. |
| 3 | Native lengths and retained bytes in 264 | Recalculate FP32 state including recurrent buffers. Take one observation per passage, then the median in decimal MB. |
| Appendix A | Backbone config, 188 recipe, both 234 checkpoints | Check ranks and shapes. The runtime doubles the learned matrix width with a rolled copy. Window and logit constants come from the inference implementation. |
| Appendix B | Training receipts along both 234 parent chains | Count completed updates. Study 189 logs its cumulative history. Decoder numbering starts afterward. Rates use three significant figures. |
| Appendix D | Both SWA windows, the 263 in-range IDs, studies 224, 242 and 253 | Keep the two additional draws separate. Resample whole passages within the original strata for paired intervals. |
| Figure 3 | 236 layer transplants | Exclude identical native responses. Require the two predictions to exchange places, even if a donor was wrong. |
| Figure 4 | 255 matched windows, restrictions and competing facts | Include the terminal token, bootstrap layouts and keep only the fixed target in the competition panel. |
| Appendix G figure | 252 calibration, 253 B0 generations and the saved write trace | Check each illustrated prediction. Plot token one in layers 15–21. Totals use all layers, heads and value tokens. |

The reference tables were extracted from the active LaTeX tables in manuscript
revision `7da403f`. Figure checks use the original layer-pair audit, plotted
point estimates and intervals, and verified heatmaps. The reference is only
read after scoring. The hashes bind the replay to this evaluation, including
the original ordering used for bootstrap draws.

Run `python -m pytest tests/test_conam_evaluation.py` to test the metrics.
The archive test runs when the study 264 prediction file is present. Set
`CONAM_CHECKPOINTS` to include weight verification in that test.
