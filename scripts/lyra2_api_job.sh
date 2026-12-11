#!/usr/bin/env bash
# Only called by the trusted GPU worker, inside its exclusive process group.
set -euo pipefail
source "$(dirname "$0")/lyra2_env.sh"
export LYRA2_CPU_CORES=1
unset FLASHWORLD_API_KEY IMAGE_API_KEY IMAGE_API_BASE_URL IMAGE_MODEL
unset NGROK_AUTHTOKEN NGROK_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN
exec "$LYRA2_ENV/bin/python" "$PROJECT_ROOT/scripts/lyra2_api_job.py" "$@"
