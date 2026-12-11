#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/runtime_env.sh"
action="${1:-status}"
service="${2:-api}"
case "$service" in
  api) script=start_api.sh ;;
  tunnel) script=start_tunnel.sh ;;
  ngrok) script=start_ngrok.sh ;;
  *) echo 'service must be api, tunnel or ngrok' >&2; exit 2 ;;
esac
session="painting-world-$service"
log="$FLASHWORLD_DATA_ROOT/logs/$service-console.log"
case "$action" in
  start)
    if tmux has-session -t "$session" 2>/dev/null; then
      echo "$session already exists"
      exit 0
    fi
    mkdir -p "$FLASHWORLD_DATA_ROOT/logs"
    # Pass paths as positional arguments to avoid evaluating path contents as shell code.
    tmux new-session -d -s "$session" bash -c 'cd "$1"; exec bash "$2" >> "$3" 2>&1' _ "$PROJECT_ROOT" "$PROJECT_ROOT/scripts/$script" "$log"
    echo "Started $session; log: $log"
    ;;
  stop)
    if tmux has-session -t "$session" 2>/dev/null; then
      tmux send-keys -t "$session" C-c
      # cloudflared normally drains for 30 seconds after Ctrl-C. Allow it to
      # finish so restart does not abort after the old six-second wait.
      for attempt in {1..200}; do
        tmux has-session -t "$session" 2>/dev/null || exit 0
        sleep 0.2
      done
      echo "Still stopping; inspect tmux session $session (no unrelated process will be killed)." >&2
      exit 1
    fi
    ;;
  restart)
    bash "$0" stop "$service"
    bash "$0" start "$service"
    ;;
  status) tmux has-session -t "$session" 2>/dev/null && echo running || echo stopped ;;
  logs) tail -n 60 -f "$log" ;;
  *) echo 'usage: scripts/services.sh start|stop|restart|status|logs api|tunnel|ngrok' >&2; exit 2 ;;
esac
