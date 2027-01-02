#!/usr/bin/env bash
#SBATCH --job-name=conam-training
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

# Submit from the repository root in an activated project environment.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ $# -lt 1 || ! -f "$1" ]]; then
    echo "Usage: sbatch training/sbatch/train.sbatch CONFIG [TRAINER_ARGS...]" >&2
    exit 2
fi
config=$1
shift
exec python -m training.conam.train --config "$config" "$@"
