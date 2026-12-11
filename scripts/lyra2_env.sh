#!/usr/bin/env bash
# Source from the repository; keep all Lyra packages and writable caches separate.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT
if [[ -f "$PROJECT_ROOT/.env" ]]; then
  set -a
  source "$PROJECT_ROOT/.env"
  set +a
fi
export FLASHWORLD_DATA_ROOT="${LYRA2_STORAGE_ROOT:-${FLASHWORLD_DATA_ROOT:-/data/3dsm/image_processing_final_project}}"
export LYRA2_SOURCE="${LYRA2_RUNTIME_SOURCE:-${LYRA2_SOURCE:-$PROJECT_ROOT/third_party/lyra/Lyra-2}}"
export LYRA2_ENV="${LYRA2_RUNTIME_ENV:-${LYRA2_ENV:-$FLASHWORLD_DATA_ROOT/envs/lyra2}}"
export LYRA2_MODELS="${LYRA2_MODELS:-$FLASHWORLD_DATA_ROOT/models/lyra2}"
export LYRA2_MOGE_SOURCE="${LYRA2_MOGE_SOURCE:-$PROJECT_ROOT/third_party/lyra-deps/MoGe}"
export HF_HOME="$FLASHWORLD_DATA_ROOT/cache/lyra2/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export TORCH_HOME="$FLASHWORLD_DATA_ROOT/cache/lyra2/torch"
# Wheel downloads may be reused; installed packages remain in separate prefixes.
export PIP_CACHE_DIR="${LYRA2_PIP_CACHE:-$FLASHWORLD_DATA_ROOT/cache/pip}"
export TMPDIR="$FLASHWORLD_DATA_ROOT/cache/lyra2/tmp"
export TORCH_EXTENSIONS_DIR="$FLASHWORLD_DATA_ROOT/cache/lyra2/extensions"
export XDG_CACHE_HOME="$FLASHWORLD_DATA_ROOT/cache/lyra2/xdg"
export CUDA_CACHE_PATH="$FLASHWORLD_DATA_ROOT/cache/lyra2/cuda"
export TRITON_CACHE_DIR="$FLASHWORLD_DATA_ROOT/cache/lyra2/triton"
export CCACHE_DIR="$FLASHWORLD_DATA_ROOT/cache/lyra2/ccache"
export MPLCONFIGDIR="$FLASHWORLD_DATA_ROOT/cache/lyra2/matplotlib"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export CONDA_PREFIX="$LYRA2_ENV"
LYRA2_SITE="$LYRA2_ENV/lib/python3.10/site-packages"
export CPATH="$FLASHWORLD_DATA_ROOT/cache/lyra2/eigen/include:$LYRA2_ENV/include:$CUDA_HOME/include:$LYRA2_SITE/nvidia/cudnn/include:$LYRA2_SITE/nvidia/nccl/include${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$LYRA2_ENV/lib:$LYRA2_SITE/torch/lib:$LYRA2_SITE/nvidia/cuda_runtime/lib:$LYRA2_SITE/nvidia/cudnn/lib:$LYRA2_SITE/nvidia/nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=12.0
export LYRA2_CPU_CORES="${LYRA2_CPU_CORES:-1}"
export MAX_JOBS="${LYRA2_BUILD_JOBS:-1}"
export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"
export OMP_NUM_THREADS="$LYRA2_CPU_CORES" MKL_NUM_THREADS="$LYRA2_CPU_CORES"
export OPENBLAS_NUM_THREADS="$LYRA2_CPU_CORES" NUMEXPR_NUM_THREADS="$LYRA2_CPU_CORES"
export BLIS_NUM_THREADS="$LYRA2_CPU_CORES" VECLIB_MAXIMUM_THREADS="$LYRA2_CPU_CORES"
export RAYON_NUM_THREADS="$LYRA2_CPU_CORES" OPENCV_FOR_THREADS_NUM="$LYRA2_CPU_CORES"
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export HF_HUB_DISABLE_XET=1
unset TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE PYTORCH_TRANSFORMERS_CACHE
export PATH="$LYRA2_ENV/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT:$LYRA2_SOURCE:$LYRA2_MOGE_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
if [[ -x "$FLASHWORLD_DATA_ROOT/envs/lyra2-download/bin/aria2c" ]]; then
  export LYRA2_ARIA2="${LYRA2_ARIA2:-$FLASHWORLD_DATA_ROOT/envs/lyra2-download/bin/aria2c}"
fi
# Opt-in, process-local download route. Lowercase variables override uppercase
# ones in requests/pip, so set both when a dedicated large-transfer proxy is given.
if [[ -n "${LYRA2_DOWNLOAD_PROXY:-}" ]]; then
  export http_proxy="$LYRA2_DOWNLOAD_PROXY" https_proxy="$LYRA2_DOWNLOAD_PROXY"
  export HTTP_PROXY="$LYRA2_DOWNLOAD_PROXY" HTTPS_PROXY="$LYRA2_DOWNLOAD_PROXY"
  export all_proxy="$LYRA2_DOWNLOAD_PROXY" ALL_PROXY="$LYRA2_DOWNLOAD_PROXY"
  export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
fi
