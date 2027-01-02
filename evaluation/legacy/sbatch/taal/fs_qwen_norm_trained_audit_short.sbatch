#!/bin/bash
#SBATCH --job-name=taal-norm-trained-audit
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/taal-norm-trained-audit-%j.log
#SBATCH --error=logs/taal-norm-trained-audit-%j.log

set -eo pipefail
source /shared/EL9/explorer/anaconda3/2024.06/etc/profile.d/conda.sh
conda activate fast-weight-memory
set -u
cd "${SLURM_SUBMIT_DIR}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export HF_HOME="${HF_HOME:-/projects/llpr/amiri.ry/huggingface}"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export http_proxy="${http_proxy:-http://10.99.0.130:3128}"
export https_proxy="${https_proxy:-http://10.99.0.130:3128}"

if (( $# != 4 )) || [[ "$(git rev-parse HEAD)" != "$4" ]]; then
    echo "Usage: sbatch --dependency=afterany:TRAIN_JOB $0 RUN_DIR ARM SOURCE_RUN EXPECTED_COMMIT" >&2
    exit 2
fi
exec python -m evaluation.legacy.taal.normalization_training_audit --run-dir "$1" --arm "$2" \
    --source-run "$3" --output-dir "output/taal/norm-trained-${2}-${SLURM_JOB_ID}"
