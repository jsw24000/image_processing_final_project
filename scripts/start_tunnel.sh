#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/runtime_env.sh"
# Abort before creating a public route if HTTP authentication is not configured.
python - <<'PY'
import os
import httpx
from backend.core.config import Settings
settings = Settings()
with httpx.Client(trust_env=False) as client:
    base = 'http://127.0.0.1:' + os.environ.get('FLASHWORLD_PORT', '8000')
    client.get(base + '/api/health').raise_for_status()
    assert client.post(base + '/api/generate').status_code == 401
    assert client.get(base + '/api/assets/' + 'a' * 32 + '/scene.spz').status_code == 401
PY
binary="${FLASHWORLD_CLOUDFLARED:-$FLASHWORLD_DATA_ROOT/bin/cloudflared}"
[[ -x "$binary" ]] || { echo 'Run scripts/install_cloudflared.py first.' >&2; exit 1; }
# No SSH proxy or inbound firewall change. HTTP/2 uses outbound TCP 7844;
# QUIC can be selected explicitly when UDP 7844 is available.
# The default tunnel process uses direct egress, independent of download proxies.
if [[ "${FLASHWORLD_TUNNEL_USE_PROXY:-false}" != true ]]; then
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
fi
exec "$binary" tunnel --no-autoupdate --protocol "${FLASHWORLD_TUNNEL_PROTOCOL:-http2}" --url "http://127.0.0.1:${FLASHWORLD_PORT:-8000}"
