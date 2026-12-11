#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/runtime_env.sh"
cd "$PROJECT_ROOT"
umask 077
binary="$FLASHWORLD_DATA_ROOT/bin/ngrok"
config="${FLASHWORLD_NGROK_CONFIG:-$FLASHWORLD_DATA_ROOT/config/ngrok.yml}"
[[ -x "$binary" ]] || { echo 'Run python scripts/manage_ngrok.py install first.' >&2; exit 1; }
[[ -f "$config" ]] || { echo 'Run python scripts/manage_ngrok.py configure first (hidden token input).' >&2; exit 1; }
export FLASHWORLD_NGROK_CONFIG="$config"
python - <<'PY'
import os
from pathlib import Path

import httpx

from backend.core.config import Settings

settings = Settings()
config = Path(os.environ["FLASHWORLD_NGROK_CONFIG"])
if config.stat().st_mode & 0o077:
    raise SystemExit("ngrok config must be private (mode 600)")
port = int(os.environ.get("FLASHWORLD_PORT", "8000"))
with httpx.Client(trust_env=False, timeout=5) as client:
    base = f"http://127.0.0.1:{port}"
    client.get(base + "/api/health").raise_for_status()
    assert client.get(base + "/api/jobs/" + "0" * 32).status_code == 401
    assert client.get(base + "/api/assets/" + "0" * 32 + "/scene.spz").status_code == 401
PY
# Proxy selection is explicit in this agent's private config; keep API/provider secrets out.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
unset FLASHWORLD_API_KEY IMAGE_API_KEY NGROK_AUTHTOKEN NGROK_API_KEY
# The wrapper redacts configuration secrets even when the agent rejects a token.
exec python -u "$PROJECT_ROOT/scripts/manage_ngrok.py" run
