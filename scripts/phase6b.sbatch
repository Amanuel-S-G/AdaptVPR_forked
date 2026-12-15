#!/bin/bash
#SBATCH -A naiss2026-4-2032-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 02:00:00
#SBATCH -J adaptvpr-phase6b
set -euo pipefail

P=${ADAPTVPR_PROJECT_ROOT:-$(dirname "$SLURM_SUBMIT_DIR")}
F=${ADAPTVPR_FLASH_ROOT:-/nobackup/proj/flash/naiss2025-22-1460/personal/amanuels/environment_aware_vpr}
phase=${1:-phase6b}
case "$phase" in
    phase6b|phase6c) default_dataset="$(dirname "$(dirname "$P")")/datasets" ;;
    phase6d|phase6e) default_dataset="$(dirname "$(dirname "$P")")/codes/OpenVPRLab/data/train/gsv-cities" ;;
    *) exit 2 ;;
esac
D=${ADAPTVPR_DATASETS_ROOT:-$default_dataset}
E="$P/experiments/$phase/$SLURM_JOB_ID"
G="$F/generated/$phase/$SLURM_JOB_ID"
T="$F/tmp/$phase-$SLURM_JOB_ID"
mkdir -p "$E" "$G" "$T" "$F/cache/phase6a/xdg"
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >"$E/gpu.csv"
scontrol -o show job "$SLURM_JOB_ID" >"$E/slurm-job.txt"
apptainer exec --cleanenv --nv --bind "$P:$P" --bind "$F:$F" --bind "$D:$D:ro" \
    --env "TMPDIR=$T,HF_HOME=$F/cache/huggingface,XDG_CACHE_HOME=$F/cache/phase6a/xdg,TORCH_EXTENSIONS_DIR=$F/cache/torch-extensions,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,PYTHONDONTWRITEBYTECODE=1,PLATFORM=cuda,MAX_JOBS=8" \
    "$P/containers/lightx2v-arm64.sif" "$P/environments/phase6a-arm64/bin/python" -u \
    "$P/AdaptVPR_forked/scripts/$phase.py" "$P" "$D" "$E" "$G"
