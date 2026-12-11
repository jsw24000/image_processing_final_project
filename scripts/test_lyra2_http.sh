#!/usr/bin/env bash
# Isolated real HTTP test; coordinate the original API and restore it on exit.
set -euo pipefail
source "$(dirname "$0")/runtime_env.sh"
cd "$PROJECT_ROOT"
[[ "$#" == 2 ]] || { echo 'Usage: bash scripts/test_lyra2_http.sh IMAGE NEW_DATA_ROOT_OUTPUT' >&2; exit 2; }
umask 077
test_image="$1"
test_root="$2"
model_storage="$FLASHWORLD_DATA_ROOT"
test_port="${LYRA2_TEST_PORT:-8001}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - "$test_root" "$test_port" <<'PY'
import json, os, socket, subprocess, sys, urllib.request
from pathlib import Path
import psutil
from scripts.download_lyra2_models import check_storage
root=Path(os.environ['FLASHWORLD_DATA_ROOT']).resolve(); output=Path(sys.argv[1]).resolve()
check_storage(root, 10*1024**3)
if not output.is_relative_to(root/'assets') or output.exists():
    raise RuntimeError('Use a new test output below dedicated data-root assets')
port=int(sys.argv[2])
if not 1024 <= port <= 65535:raise ValueError('Invalid test port')
with socket.socket() as sock:
    if sock.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Test port is already in use')
base='http://127.0.0.1:'+os.environ.get('FLASHWORLD_PORT','8000')
h=json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(base+'/api/health',timeout=5).read())
if h['queue']['queued'] or h['queue']['running'] or h['worker']!='idle':raise RuntimeError('Wait for active production jobs')
pane=psutil.Process(int(subprocess.check_output(['tmux','display-message','-p','-t','painting-world-api','#{pane_pid}'],text=True)))
if Path(pane.cwd()).resolve()!=Path.cwd() or pane.uids().real!=os.getuid():raise RuntimeError('Unexpected API ownership')
owned={pane.pid,*[p.pid for p in pane.children(recursive=True)]}
active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
if any(int(pid) not in owned for pid in active.split()):raise RuntimeError('Unrelated GPU process exists')
output.mkdir(parents=True)
PY
test_api_pid=''
cleanup() {
  local result="$?"
  trap - EXIT
  if [[ -n "$test_api_pid" ]]; then
    kill -TERM "$test_api_pid" 2>/dev/null || true
    for attempt in {1..75}; do
      kill -0 "$test_api_pid" 2>/dev/null || break
      sleep .2
    done
    if kill -0 "$test_api_pid" 2>/dev/null; then kill -KILL "$test_api_pid"; fi
    wait "$test_api_pid" 2>/dev/null || true
  fi
  bash scripts/services.sh start api
  exit "$result"
}
trap cleanup EXIT
bash scripts/services.sh stop api
(
  export FLASHWORLD_DATA_ROOT="$test_root/service" LYRA2_DATA_ROOT="$model_storage"
  export WORLD_GENERATION_MODEL=lyra2_dmd
  exec python -m uvicorn backend.app:create_app --factory --host 127.0.0.1 --port "$test_port" --workers 1
) > "$test_root/server.log" 2>&1 &
test_api_pid="$!"
python - "$test_port" <<'PY'
import time,sys,httpx
with httpx.Client(trust_env=False,timeout=2) as c:
    for attempt in range(100):
        try:
            r=c.get('http://127.0.0.1:'+sys.argv[1]+'/api/health');r.raise_for_status()
            assert r.json()['model']=='lyra2_dmd'
            break
        except httpx.HTTPError:time.sleep(.2)
    else:raise RuntimeError('Test API did not become healthy')
PY
test_cpu="$(python -c 'import os; print(max(os.sched_getaffinity(0)))')"
taskset -c "$test_cpu" nice -n 10 python scripts/test_api.py --base-url "http://127.0.0.1:$test_port" \
  --image "$test_image" --output "$test_root/client" --trajectory orbit --expected-model lyra2_dmd \
  --timeout 1800 --max-health-seconds 2
