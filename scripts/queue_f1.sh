#!/bin/zsh
# F1 (Phase 2b): joint calibration. GPU: B3 (deciding) then B5 (secondary), one MPS job at a time, resumable.
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
L=results/queue.log
run() { echo "$(date +%H:%M:%S) START $*" >> $L; "$@"; echo "$(date +%H:%M:%S) END rc=$? $2" >> $L; }
while pgrep -f "scripts/phase2_layer|scripts/phase1.py|scripts/phase2_joint" >/dev/null; do sleep 30; done
run python3 -u scripts/phase2_joint.py --variant B3 --init_tag lc8k --tag lc8k_joint --steps 200 --eval_every 25 --resume >> results/phase2/log_f1.txt 2>&1
run python3 -u scripts/phase2_joint.py --variant B5 --init_tag lc8k --tag lc8k_joint --steps 200 --eval_every 25 --resume >> results/phase2/log_f1.txt 2>&1
echo "$(date +%H:%M:%S) F1 GPU DONE" >> $L
