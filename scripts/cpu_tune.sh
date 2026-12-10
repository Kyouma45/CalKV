#!/bin/zsh
# Competitor tuning on VAL (PLAN §3), CPU; starts after the W = 256 taxonomy profile (CPU) has finished.
cd "$(dirname "$0")/.."
while pgrep -f "scripts/phase1.py" >/dev/null; do sleep 60; done
python3 -u scripts/tune_competitors.py --methods snapkv,cake,razor,lighttransfer >> results/eval/log_tuning.txt 2>&1
echo "$(date +%H:%M:%S) TUNING DONE" >> results/eval/log_tuning.txt
