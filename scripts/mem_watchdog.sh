#!/bin/zsh
# Usage: mem_watchdog.sh <pid>. Kills that (CPU-side) process if system free memory drops below 12%.
# Targets a single PID so it can never kill the GPU queue.
cd "$(dirname "$0")/.."
PID=$1
while kill -0 $PID 2>/dev/null; do
  free=$(memory_pressure | tail -1 | grep -oE '[0-9]+')
  if [ "$free" -lt 12 ]; then kill $PID; echo "$(date +%H:%M:%S) watchdog killed pid $PID (free=${free}%)" >> results/queue.log; fi
  sleep 10
done
