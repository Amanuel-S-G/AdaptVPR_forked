#!/bin/bash
#SBATCH -A naiss2026-4-2032-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 02:00:00
#SBATCH -J adaptvpr-lightx2v
set -euo pipefail

P=${ADAPTVPR_PROJECT_ROOT:-$(dirname "$SLURM_SUBMIT_DIR")}
R="$P/AdaptVPR_forked"
F=${ADAPTVPR_FLASH_ROOT:-/nobackup/proj/flash/naiss2025-22-1460/personal/amanuels/environment_aware_vpr}
D=${ADAPTVPR_DATASETS_ROOT:-$(dirname "$(dirname "$P")")/datasets}
E="$P/experiments/phase5c/$SLURM_JOB_ID"
G="$F/generated/phase5c/$SLURM_JOB_ID"
T="$F/tmp/phase5c-$SLURM_JOB_ID"
manifest=${1:-"$P/experiments/phase5b3/frozen-prompts.json"}
mkdir -p "$E" "$G" "$T"
export APPTAINERENV_TMPDIR="$T"
export APPTAINERENV_LIGHTX2V_OUTPUT_DIR="$G"
export APPTAINERENV_HF_HOME="$F/cache/huggingface"
export APPTAINERENV_TORCH_EXTENSIONS_DIR="$F/cache/torch-extensions"
export APPTAINERENV_XDG_CACHE_HOME="$F/cache/xdg"
export APPTAINERENV_LIGHTX2V_MODEL_PATH="${LIGHTX2V_MODEL_PATH:-$P/models/Qwen-Image-Edit-2511}"
export APPTAINERENV_LIGHTX2V_LORA_PATH="${LIGHTX2V_LORA_PATH:-$P/models/Qwen-Image-Edit-2511-Lightning/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors}"
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
test -s "$P/experiments/phase5b3/checkpoint-manifest.json"
test -s "$APPTAINERENV_LIGHTX2V_MODEL_PATH/transformer/diffusion_pytorch_model.safetensors.index.json"
test -s "$APPTAINERENV_LIGHTX2V_LORA_PATH"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
scontrol -o show job "$SLURM_JOB_ID" >"$E/slurm-job.txt"
apptainer exec --cleanenv --nv --bind "$P:$P" --bind "$F:$F" --bind "$D:$D:ro" \
    --env 'HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,PLATFORM=cuda,LIGHTX2V_CPU_OFFLOAD=1,ADAPTVPR_DISABLE_MOCK=1,LIGHTX2V_AUTO_START=0,PYTHONDONTWRITEBYTECODE=1,MAX_JOBS=8' \
    "$P/containers/lightx2v-arm64.sif" python -u "$R/scripts/phase5c_lightx2v.py" "$manifest" "$E" "$G"
