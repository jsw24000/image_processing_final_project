#!/usr/bin/env bash
# Real GPU/HTTP tests only: run after setup and complete pinned downloads.
set -euo pipefail
source "$(dirname "$0")/runtime_env.sh"
cd "$PROJECT_ROOT"
mkdir -p "$FLASHWORLD_DATA_ROOT/logs"
if tmux has-session -t painting-world-api 2>/dev/null; then
  echo 'Stop this project API before standalone model validation.' >&2; exit 1
fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
  echo 'Existing GPU compute process detected. Inspect ownership/resources before validation.' >&2; exit 1
fi
python -m pip check
python scripts/check_cuda.py > "$FLASHWORLD_DATA_ROOT/logs/cuda-check.log" 2>&1
python -m pytest > "$FLASHWORLD_DATA_ROOT/logs/pytest-model-env.log" 2>&1
python scripts/smoke_test.py --official-json third_party/FlashWorld/examples/1.json \
  --output "$FLASHWORLD_DATA_ROOT/assets/official-example" \
  > "$FLASHWORLD_DATA_ROOT/logs/official-example.log" 2>&1
[[ -f "$FLASHWORLD_DATA_ROOT/assets/fronalpstock.jpg" ]] || python scripts/fetch_test_image.py
python scripts/smoke_test.py --image "$FLASHWORLD_DATA_ROOT/assets/fronalpstock.jpg" \
  --prompt 'A photorealistic alpine mountain landscape with forests, cliffs and villages.' \
  --trajectory landscape --seed 42 --output "$FLASHWORLD_DATA_ROOT/assets/landscape" \
  > "$FLASHWORLD_DATA_ROOT/logs/landscape.log" 2>&1
python scripts/render_probe_views.py --scene-dir "$FLASHWORLD_DATA_ROOT/assets/landscape" \
  > "$FLASHWORLD_DATA_ROOT/logs/probe-views.log" 2>&1
bash scripts/services.sh start api
for attempt in {1..50}; do
  if python -c 'import httpx; httpx.get("http://127.0.0.1:8000/api/health",trust_env=False).raise_for_status()' 2>/dev/null; then break; fi
  sleep 0.2
done
python scripts/test_api.py --base-url http://127.0.0.1:8000 \
  --image "$FLASHWORLD_DATA_ROOT/assets/fronalpstock.jpg" \
  --prompt 'A photorealistic alpine mountain landscape with forests, cliffs and villages.' \
  --max-health-seconds 2 \
  --output "$FLASHWORLD_DATA_ROOT/assets/http-local" \
  > "$FLASHWORLD_DATA_ROOT/logs/http-local.log" 2>&1
echo 'Real model and local HTTP tests completed. Inspect evidence before starting tunnel.'
