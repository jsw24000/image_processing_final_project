#!/usr/bin/env bash
# Source this file from the repository root or another script.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$PROJECT_ROOT/.env" ]]; then
  set -a
  source "$PROJECT_ROOT/.env"
  set +a
fi
export FLASHWORLD_DATA_ROOT="${FLASHWORLD_DATA_ROOT:-/data/3dsm/image_processing_final_project}"
export FLASHWORLD_SOURCE="${FLASHWORLD_SOURCE:-$PROJECT_ROOT/third_party/FlashWorld}"
export FLASHWORLD_ENV="${FLASHWORLD_ENV:-$FLASHWORLD_DATA_ROOT/envs/flashworld}"
export HF_HOME="$FLASHWORLD_DATA_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
unset TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE PYTORCH_TRANSFORMERS_CACHE
export TORCH_HOME="$FLASHWORLD_DATA_ROOT/cache/torch"
export PIP_CACHE_DIR="$FLASHWORLD_DATA_ROOT/cache/pip"
export TMPDIR="$FLASHWORLD_DATA_ROOT/cache/tmp"
export TORCH_EXTENSIONS_DIR="$FLASHWORLD_DATA_ROOT/cache/extensions"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
export MAX_JOBS="${MAX_JOBS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
export PATH="$FLASHWORLD_ENV/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
