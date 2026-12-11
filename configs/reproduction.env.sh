# Source this file from Bash before creating/activating the Phase 1 environment.
# Defaults follow the repository location; override ADAPTVPR_PROJECT_ROOT on HPC.
export ADAPTVPR_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ADAPTVPR_PROJECT_ROOT="${ADAPTVPR_PROJECT_ROOT:-$(dirname "$ADAPTVPR_REPO_ROOT")}"
export CONDA_ENVS_PATH="$ADAPTVPR_PROJECT_ROOT/environments"
export CONDA_PKGS_DIRS="$ADAPTVPR_PROJECT_ROOT/cache/conda/pkgs"
export ADAPTVPR_REPRO_ENV="$CONDA_ENVS_PATH/adaptvpr-repro"
export HF_HOME="$ADAPTVPR_PROJECT_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$ADAPTVPR_PROJECT_ROOT/cache/torch"
export PIP_CACHE_DIR="$ADAPTVPR_PROJECT_ROOT/cache/pip"
export CUDA_CACHE_PATH="$ADAPTVPR_PROJECT_ROOT/cache/cuda"
export XDG_CACHE_HOME="$ADAPTVPR_PROJECT_ROOT/cache/xdg"
export TMPDIR="$ADAPTVPR_PROJECT_ROOT/cache/tmp"
# Prevent shell-injected packages (for example ROS) from leaking into Conda.
# This changes only the shell in which this helper is sourced.
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$HF_HUB_CACHE" \
  "$HF_DATASETS_CACHE" "$TORCH_HOME" "$PIP_CACHE_DIR" "$CUDA_CACHE_PATH" \
  "$XDG_CACHE_HOME" "$TMPDIR"
