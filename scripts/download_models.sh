#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/runtime_env.sh"
[[ "$(findmnt -n -o TARGET -T "$FLASHWORLD_DATA_ROOT")" != / ]] || exit 1
python "$PROJECT_ROOT/scripts/download_models.py"
