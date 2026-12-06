#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/runtime_env.sh"
findmnt -T "$FLASHWORLD_DATA_ROOT"
df -h "$FLASHWORLD_DATA_ROOT"
[[ -d "$FLASHWORLD_DATA_ROOT" && -w "$FLASHWORLD_DATA_ROOT" ]] || {
  echo 'Create a writable dedicated data directory first; see docs/DEPLOYMENT.md.' >&2; exit 1;
}
[[ "$(findmnt -n -o TARGET -T "$FLASHWORLD_DATA_ROOT")" != / ]] || {
  echo 'Refusing large downloads onto the system filesystem.' >&2; exit 1;
}
mkdir -p "$FLASHWORLD_DATA_ROOT"/{models,cache/{huggingface,torch,pip,tmp,extensions,conda},jobs,assets,logs,bin,envs}
if [[ ! -x "$FLASHWORLD_ENV/bin/python" ]]; then
  CONDA_PKGS_DIRS="$FLASHWORLD_DATA_ROOT/cache/conda" conda create -y -p "$FLASHWORLD_ENV" python=3.10 pip
fi
bash "$PROJECT_ROOT/scripts/fetch_upstream.sh"
python -m pip install 'pip==25.3' 'setuptools==80.9.0' 'wheel==0.45.1'
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "$PROJECT_ROOT/configs/requirements-model.txt"
python -m pip install --no-build-isolation git+https://github.com/nerfstudio-project/gsplat.git@32f2a54d21c7ecb135320bb02b136b7407ae5712
python -m pip install git+https://github.com/huggingface/diffusers.git@447e8322f76efea55d4769cd67c372edbf0715b8
python -m pip install git+https://github.com/nianticlabs/spz.git@a4fc69e7948c7152e807e6501d73ddc9c149ce37
python -m pip install -e "$PROJECT_ROOT[test]"
python -m pip check
