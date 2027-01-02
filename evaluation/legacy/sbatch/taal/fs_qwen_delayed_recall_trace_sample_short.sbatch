#!/bin/bash
#SBATCH --job-name=fs-qwen-taal-trace-sample
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/fs-qwen-taal-trace-sample-%j.log
#SBATCH --error=logs/fs-qwen-taal-trace-sample-%j.log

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

if (( $# < 1 )); then
    echo "Usage: sbatch $0 CHUNK1_CHECKPOINT [OUTPUT_DIR]" >&2
    exit 2
fi

config=evaluation/legacy/configs/taal/delayed_recall_state_audit_trace_sample.yaml
python -m evaluation.legacy.explorer_preflight --config "${config}" --checkpoint "$1"
exec python -m evaluation.taal.state_audit \
    --config "${config}" \
    --checkpoint "$1" \
    --output-dir "${2:-output/taal/pilot-1b-trace-sample-${SLURM_JOB_ID}}"
