# Historical evaluation

This directory preserves the TaaL diagnostic studies, bridge-memory tools,
LongMemEval experiments, and their original configurations and Slurm launchers.
Use `python -m evaluation.legacy.run --help` for the historical entry point.
Launchers under `sbatch/` still expect the repository root as their working
directory. Update old commands from `evaluation/configs/taal/` and
`evaluation/configs/ttcd/` to the corresponding paths under this directory.
Use the historical revision when a study requires the original source digest.

Shared benchmark scoring stays in [shared](../shared/). Training and trace
dependencies remain in [taal](../taal/). For the paper use the [CoNAM replay](../conam/).
