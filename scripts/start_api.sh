#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/runtime_env.sh"
cd "$PROJECT_ROOT"
# --factory keeps module import free of credential/model initialization.
exec python -m uvicorn backend.app:create_app --factory --host 127.0.0.1 --port "${FLASHWORLD_PORT:-8000}" --workers 1
