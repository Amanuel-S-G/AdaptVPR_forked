#!/bin/bash
#SBATCH -A naiss2026-4-2032-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 00:25:00
#SBATCH -J adaptvpr-phase6a
set -euo pipefail

P=${ADAPTVPR_PROJECT_ROOT:-$(dirname "$SLURM_SUBMIT_DIR")}
F=${ADAPTVPR_FLASH_ROOT:-/nobackup/proj/flash/naiss2025-22-1460/personal/amanuels/environment_aware_vpr}
E="$P/experiments/phase6a/$SLURM_JOB_ID"
G="$F/generated/phase6a/$SLURM_JOB_ID"
PAIR=${ADAPTVPR_PHASE6A_PAIR:-"$F/generated/phase5c/6671735"}
mkdir -p "$E" "$G" "$F/tmp/phase6a-$SLURM_JOB_ID" "$F/cache/phase6a/xdg"
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
apptainer exec --cleanenv --nv --bind "$P:$P" --bind "$F:$F" \
    "$P/containers/lightx2v-arm64.sif" bash -s -- "$P" "$F" "$E" "$G" "$PAIR" "$SLURM_JOB_ID" <<'INNER'
set -euo pipefail
P=$1 F=$2 E=$3 G=$4 PAIR=$5 JOB=$6
R="$P/AdaptVPR_forked"
ENV="$P/environments/phase6a-arm64"
export TMPDIR="$F/tmp/phase6a-$JOB" XDG_CACHE_HOME="$F/cache/phase6a/xdg"
export HF_HOME="$F/cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$P/models/torch" VISMATCH_ROOT="$P/external/vismatch"
export ADAPTVPR_CLIP_MODEL_NAME="$P/models/clip-vit-base-patch32" ADAPTVPR_CLIP_LOCAL_FILES_ONLY=1
export ADAPTVPR_MATCHER_NAME=superpoint-lightglue
export PYTHONPATH="$R:$VISMATCH_ROOT" PYTHONDONTWRITEBYTECODE=1
export ADAPTVPR_DISABLE_MOCK=1 ADAPTVPR_ENABLE_CLOUD_LLM=0 ADAPTVPR_FORCE_MOCK_LLM=0
export ADAPTVPR_VLM_ROUTER_RETRIES=0 OPENAI_TIMEOUT=180 OPENAI_MAX_RETRIES=0
export ICLIGHT_ROOT="$P/external/IC-Light" ICLIGHT_BASE_MODEL_PATH="$P/models/stable-diffusion-v1-5"
export ICLIGHT_MODEL_PATH="$P/models/ic-light/iclight_sd15_fc.safetensors" ICLIGHT_OUTPUT_DIR="$G"
export OLLAMA_MODELS="$P/models/ollama" OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1
printf '%s  %s\n' 84f7ed8042fa7cdbd902f7dcb7d0370e032095047cc3244179f263b77b5bc318 \
    "$OLLAMA_MODELS/manifests/registry.ollama.ai/library/qwen3-vl/4b-instruct" | sha256sum -c -
export PATH="$P/external/ollama-0.40.16/bin:$PATH"

if ! test -x "$ENV/bin/python"; then
    python -m venv --system-site-packages "$ENV"
fi
PY="$ENV/bin/python"
"$PY" -m pip --disable-pip-version-check --no-cache-dir install --no-index --no-deps \
    --find-links "$F/cache/phase6a/wheels" -r "$R/configs/reproduction-phase6a-arm64.requirements.txt" \
    >"$E/environment.log" 2>&1
"$PY" -m pip check >>"$E/environment.log" 2>&1
"$PY" -m pip freeze >"$E/pip-freeze.txt" 2>>"$E/environment.log"
"$PY" -u "$R/run.py" --help >"$E/core-help.log" 2>&1
port() {
    "$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'
}
export ICLIGHT_PORT="$(port)"
export OLLAMA_HOST="http://127.0.0.1:$(port)"
export ADAPTVPR_PLANNER_API_BASE="$OLLAMA_HOST/v1" ADAPTVPR_PLANNER_API_KEY=ollama
export ADAPTVPR_PLANNER_MODEL=qwen3-vl:4b-instruct
status=0
smoke() {
    "$PY" -u "$R/scripts/phase6a_smoke.py" "$1" "$PAIR/local-source.jpg" "$PAIR/local-generated.png" "$E" \
        >"$E/$1.log" 2>&1 || status=1
}
smoke verify
smoke iclight
ollama serve >"$E/ollama-server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" || true' EXIT
if timeout 90 bash -c 'until curl --noproxy "*" -fsS "$OLLAMA_HOST/api/version"; do sleep 2; done' \
        >"$E/ollama-version.json" 2>"$E/ollama-readiness.log"; then
    smoke planner
else
    status=1
fi
exit "$status"
INNER
