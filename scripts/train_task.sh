#!/bin/zsh
# Scheduler task wrapper for joint training: 200 steps, extended by 100 while val KL improves by > 1% over its last 25 steps
# (pre-registered plateau rule), max 600. Usage: train_task.sh <curve json> <training command ...> (without --steps / --resume)
cd "$(dirname "$0")/.."
J=$1; shift
steps=200
while true; do
  "$@" --steps $steps --eval_every 25 --resume || exit 1
  python3 - $J $steps <<'PY' && exit 0
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
n = int(sys.argv[2]); a, b = c[n - 25], c[n - 1]
sys.exit(0 if (b - a) / a > -0.01 else 1)
PY
  steps=$((steps + 100))
  echo "not plateaued: extending to $steps"
  [ $steps -gt 600 ] && { echo "still not plateaued at 600: STOP"; exit 2; }
done
