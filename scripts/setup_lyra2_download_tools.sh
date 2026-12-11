#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/lyra2_env.sh"
python3 - <<'PY'
import os
from pathlib import Path
from scripts.download_lyra2_models import check_storage
check_storage(Path(os.environ['FLASHWORLD_DATA_ROOT']), 1024**3)
PY
tool_env="$FLASHWORLD_DATA_ROOT/envs/lyra2-download"
if [[ ! -x "$tool_env/bin/aria2c" ]]; then
  conda_executable="${CONDA_EXE:-$(command -v conda || true)}"
  [[ -x "$conda_executable" ]] || { echo 'Activate Conda or set CONDA_EXE.' >&2; exit 1; }
  CONDA_PKGS_DIRS="$FLASHWORLD_DATA_ROOT/cache/conda" "$conda_executable" create --copy -y \
    -p "$tool_env" --file "$PROJECT_ROOT/configs/lyra2-download-tools-explicit.txt"
fi
LD_LIBRARY_PATH="$tool_env/lib" "$tool_env/bin/aria2c" --version
