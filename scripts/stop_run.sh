#!/usr/bin/env bash
# Stop every detached run started by run_detached.sh (supervisor and runner).
cd "$(dirname "$0")/.."
for f in results/logs/*.pid; do
  [ -f "$f" ] || continue
  pid=$(cat "$f")
  pkill -TERM -P "$pid" 2>/dev/null   # children (caffeinate / uv / python)
  kill -TERM "$pid" 2>/dev/null && echo "stopped supervisor $pid ($f)"
  rm -f "$f"
done
pkill -TERM -f "relextract_llm.run" 2>/dev/null || true
sleep 1
pgrep -fl "relextract_llm.run" || echo "no runner processes left; partial files will be resumed on relaunch"
