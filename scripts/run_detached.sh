#!/usr/bin/env bash
# Launch an experiment set detached from the terminal, with sleep prevented and
# automatic relaunch after a crash (the runner itself resumes finished and partial
# configurations, so a relaunch never repeats work).
#
#   scripts/run_detached.sh --set backend ablation --workers 4 [--only gemma4] [--model qwen2.5]
#
# Log: results/logs/run_<set>_<timestamp>.log ; stop with: scripts/stop_run.sh (or kill the pid in the .pid file)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
set_name=$(printf '%s\n' "$@" | awk 'prev=="--set"{print; exit}{prev=$0}')
ts=$(date +%Y%m%d_%H%M%S)
log="results/logs/run_${set_name:-set}_${ts}.log"
pidfile="${log%.log}.pid"
export MAX_RELAUNCH=${MAX_RELAUNCH:-20}      # exported: the supervisor runs in a child shell

supervise() {
  local n=0
  while :; do
    if [ "$(uname)" = "Darwin" ]; then
      caffeinate -i uv run python -m relextract_llm.run "$@" && break
    else
      uv run python -m relextract_llm.run "$@" && break
    fi
    n=$((n+1))
    echo "[supervisor] runner exited with an error ($n/$MAX_RELAUNCH); relaunching in 60 s" >&2
    [ "$n" -ge "$MAX_RELAUNCH" ] && { echo "[supervisor] giving up" >&2; exit 1; }
    sleep 60
  done
  echo "[supervisor] set finished" >&2
}

# The supervisor gets its own session (setsid, where available): nohup only ignores SIGHUP, and a
# launcher whose process group is killed when the calling shell exits would take the run with it.
detach=(nohup)
command -v setsid >/dev/null && detach=(setsid nohup)
"${detach[@]}" bash -c "$(declare -f supervise); supervise $(printf '%q ' "$@")" > "$log" 2>&1 < /dev/null &
echo $! > "$pidfile"
echo "started supervisor pid $! -> $log"
