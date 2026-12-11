#!/usr/bin/env bash
# Experimental deployment tooling. Successful setup is not inference acceptance.
set -euo pipefail
source "$(dirname "$0")/lyra2_env.sh"
phase="${1:-all}"
case "$phase" in base|runtime|extensions|all) ;; *) echo 'Use base|runtime|extensions|all' >&2; exit 2;; esac
if [[ "$phase" != base && "$phase" != all && ! -x "$LYRA2_ENV/bin/python" ]]; then
  echo 'Run base setup first; refusing to install into another Python environment.' >&2
  exit 1
fi
cd "$PROJECT_ROOT"
python3 - <<'PY'
import os
from pathlib import Path
from scripts.download_lyra2_models import check_storage
root = Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve()
check_storage(root, 15 * 1024**3)
target = Path(os.environ['LYRA2_ENV']).resolve()
original = Path(os.environ.get('FLASHWORLD_ENV', str(root / 'envs/flashworld'))).resolve()
if target == original or target.is_relative_to(original) or original.is_relative_to(target):
    raise RuntimeError('Lyra and FlashWorld environments must have separate prefixes')
if not target.is_relative_to(root / 'envs') or target == root / 'envs':
    raise RuntimeError('The Lyra environment must be inside this project data-root envs directory')
PY
findmnt -T "$FLASHWORLD_DATA_ROOT"
df -hT "$FLASHWORLD_DATA_ROOT"
mkdir -p "$FLASHWORLD_DATA_ROOT"/cache/lyra2/{tmp,torch,extensions,huggingface,wheels,xdg/torch/kernels,cuda,triton,ccache,matplotlib}
require_environment() {
  "$LYRA2_ENV/bin/python" - <<'PY'
import os, sys
from pathlib import Path
if Path(sys.prefix).resolve() != Path(os.environ['LYRA2_ENV']).resolve():
    raise RuntimeError('The installer must use the exact isolated Lyra interpreter')
PY
}
if [[ "$phase" == base || "$phase" == all ]]; then
  if [[ ! -x "$LYRA2_ENV/bin/python" ]]; then
    conda_executable="${CONDA_EXE:-$(command -v conda || true)}"
    [[ -x "$conda_executable" ]] || { echo 'Activate Conda or set CONDA_EXE.' >&2; exit 1; }
    CONDA_PKGS_DIRS="$FLASHWORLD_DATA_ROOT/cache/conda" "$conda_executable" create \
      --copy -y -p "$LYRA2_ENV" python=3.10.22 pip
  fi
  require_environment
  "$LYRA2_ENV/bin/python" -m pip install --index-url https://pypi.org/simple pip==25.3 setuptools==80.9.0 wheel==0.45.1 \
    huggingface-hub==0.36.0
  "$LYRA2_ENV/bin/python" -m pip install --index-url https://pypi.org/simple --resume-retries 20 \
    -r configs/requirements-lyra2-cuda.txt
  "$LYRA2_ENV/bin/python" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 \
    --resume-retries 20 torch==2.8.0+cu128 torchvision==0.23.0+cu128
fi
if [[ "$phase" == runtime || "$phase" == all ]]; then
  require_environment
  "$LYRA2_ENV/bin/python" -m pip install --index-url https://pypi.org/simple --resume-retries 20 \
    -c configs/constraints-lyra2.txt -r configs/requirements-lyra2.txt
fi
if [[ "$phase" == extensions || "$phase" == all ]]; then
  require_environment
  "$LYRA2_ENV/bin/python" -m scripts.repair_lyra2_decord
  bash scripts/fetch_lyra2.sh
  "$LYRA2_ENV/bin/python" - <<'PY'
import json, os, subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit
from scripts.download_lyra2_models import download_file
root = Path(os.environ['FLASHWORLD_DATA_ROOT'])
lock = json.loads(Path('configs/lyra2-extensions-lock.json').read_text())
for name in ('moge', 'utils3d'):
    item = lock[name]
    target = Path(os.environ['PROJECT_ROOT']) / 'third_party/lyra-deps' / ('MoGe' if name == 'moge' else name)
    if not (target / '.git').is_dir():
        subprocess.run(['git', 'clone', '--filter=blob:none', item['url'], str(target)], check=True)
    if subprocess.check_output(['git', '-C', str(target), 'status', '--porcelain'], text=True).strip():
        raise RuntimeError(f'Preserve dirty {name} source before setup')
    if subprocess.check_output(['git', '-C', str(target), 'remote', 'get-url', 'origin'], text=True).strip() != item['url']:
        raise RuntimeError(f'Unexpected {name} upstream')
    subprocess.run(['git', '-C', str(target), 'fetch', '--depth', '1', 'origin', item['revision']], check=True)
    subprocess.run(['git', '-C', str(target), 'checkout', '--detach', item['revision']], check=True)
for name in ('flash_attention', 'eigen', 'transformer_engine_core'):
    item = lock[name]
    folder = root / 'cache/lyra2' / ('' if name == 'eigen' else 'wheels')
    destination = folder / unquote(Path(urlsplit(item['url']).path).name)
    download_file(item['url'], destination, item)
    if name == 'transformer_engine_core':
        import sys
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', str(destination)], check=True)
PY
  # Extract verified headers outside upstream source. No system package changes.
  "${CONDA_PYTHON_EXE:-$(dirname "${CONDA_EXE:-$(command -v conda)}")/python}" - <<'PY'
import json, os
from pathlib import Path
from urllib.parse import urlsplit
from conda_package_handling.api import extract
root = Path(os.environ['FLASHWORLD_DATA_ROOT']) / 'cache/lyra2'
lock = json.loads(Path('configs/lyra2-extensions-lock.json').read_text())['eigen']
extract(str(root / Path(urlsplit(lock['url']).path).name), dest_dir=str(root / 'eigen'))
PY
  "$LYRA2_ENV/bin/python" -m pip install --no-deps "$FLASHWORLD_DATA_ROOT"/cache/lyra2/wheels/flash_attn-*.whl
  if [[ ! -e "$LYRA2_SITE/nvidia/cudart" && ! -L "$LYRA2_SITE/nvidia/cudart" ]]; then
    ln -s cuda_runtime "$LYRA2_SITE/nvidia/cudart"
  fi
  NVTE_CUDA_ARCHS=120 "$LYRA2_ENV/bin/python" -m pip install --no-build-isolation --timeout 60 --retries 3 --resume-retries 30 \
    -c configs/constraints-lyra2.txt 'transformer-engine[pytorch]==2.6.0.post1'
  # Build from tracked archives on the data disk, keeping upstream trees clean
  # and avoiding setuptools build/egg-info caches on the source filesystem.
  build_sources="$FLASHWORLD_DATA_ROOT/cache/lyra2/build-sources"
  mkdir -p "$build_sources"/{utils3d,vipe,depth-anything-3}
  git -C "$PROJECT_ROOT/third_party/lyra-deps/utils3d" archive HEAD | tar -xf - -C "$build_sources/utils3d"
  git -C "$LYRA2_SOURCE/lyra_2/_src/inference/vipe" archive HEAD | tar -xf - -C "$build_sources/vipe"
  git -C "$LYRA2_SOURCE/lyra_2/_src/inference/depth_anything_3" archive HEAD | tar -xf - -C "$build_sources/depth-anything-3"
  "$LYRA2_ENV/bin/python" -m pip install --no-build-isolation -c configs/constraints-lyra2.txt \
    "$build_sources/utils3d"
  USE_SYSTEM_EIGEN=1 "$LYRA2_ENV/bin/python" -m pip install --no-deps --no-build-isolation \
    "$build_sources/vipe"
  "$LYRA2_ENV/bin/python" -m pip install --no-deps --no-build-isolation \
    "$build_sources/depth-anything-3"
  "$LYRA2_ENV/bin/python" -m pip install --no-deps --no-build-isolation \
    'git+https://github.com/nerfstudio-project/gsplat.git@0b4dddf04cb687367602c01196913cde6a743d70'
  "$LYRA2_ENV/bin/python" -m pip install --no-deps \
    'git+https://github.com/nianticlabs/spz.git@a4fc69e7948c7152e807e6501d73ddc9c149ce37'
  (cd "$TMPDIR"; PYTHONPATH= "$LYRA2_ENV/bin/python" -m pip check)
fi
echo 'Setup stage finished. Run actual CUDA component checks and full DMD-to-GS validation separately.'
