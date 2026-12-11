#!/usr/bin/env bash
# Run inside a dedicated owned tmux session for long local validation tasks.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source scripts/runtime_env.sh
exec >> "$FLASHWORLD_DATA_ROOT/logs/lyra2-evaluation-console.log" 2>&1
python - <<'PY'
import json
import os
import subprocess
import urllib.request
from pathlib import Path

import psutil

port = int(os.environ.get('FLASHWORLD_PORT', '8000'))
if not 1 <= port <= 65535:
    raise ValueError('Invalid local API port')
health = json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
    f'http://127.0.0.1:{port}/api/health', timeout=5).read())
if health['queue']['queued'] or health['queue']['running'] or health['worker'] != 'idle':
    raise RuntimeError('The API must be idle before this local experiment')
pane = psutil.Process(int(subprocess.check_output([
    'tmux', 'display-message', '-p', '-t', 'painting-world-api', '#{pane_pid}'], text=True)))
if Path(pane.cwd()).resolve() != Path.cwd() or pane.uids().real != os.getuid():
    raise RuntimeError('Unexpected API session ownership')
owned = {pane.pid, *(process.pid for process in pane.children(recursive=True))}
active = subprocess.check_output([
    'nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
if any(int(pid) not in owned for pid in active.split()):
    raise RuntimeError('An unrelated GPU compute process exists; defer this experiment')
print('Owned idle API verified for local Lyra evaluation', flush=True)
PY
trap 'bash "$PROJECT_ROOT/scripts/services.sh" start api' EXIT
bash scripts/services.sh stop api
(
  source scripts/lyra2_env.sh
  if [[ "${1:-}" == --estimate-depth ]]; then
    shift
    python scripts/estimate_lyra2_depth.py "$@"
  elif [[ "${1:-}" == --render ]]; then
    shift
    python scripts/render_lyra2_comparison.py "$@"
  else
    python scripts/run_lyra2.py "$@"
  fi
)
