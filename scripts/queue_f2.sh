#!/bin/zsh
# F2 (PLAN.md Phase 2b): window + bank at a fixed budget. Adapters retrained at W' = 576 (E = 385, deciding), then
# W' = 320 (E = 129, secondary): layer-local Stage 1 (lc8k recipe), then joint calibration (F1 recipe). GPU, one MPS job
# at a time; waits for the F1 GPU queue. Resumable (phase2_layer resumes per key, phase2_joint via --resume).
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
L=results/queue.log
run() { echo "$(date +%H:%M:%S) START $*" >> $L; "$@"; echo "$(date +%H:%M:%S) END rc=$? $2" >> $L; }
while pgrep -f "queue_f1.sh|scripts/phase2_layer|scripts/phase1.py|scripts/phase2_joint" >/dev/null; do sleep 60; done
for WP in 576 320; do
  run python3 -u scripts/phase2_layer.py --source pg19 --L 8192 --W $WP --n_train 16 --n_val 4 --steps 300 --eval_every 50 \
    --lr_rest 2e-2 --group 1 --head_groups 2 --tag f2w$WP --layers 12,26,25,24,14,8 --variants B3 >> results/phase2/log_f2.txt 2>&1
  run python3 -u scripts/phase2_joint.py --variant B3 --init_tag f2w$WP --tag f2w${WP}_joint --W $WP --steps 200 \
    --eval_every 25 --resume >> results/phase2/log_f2.txt 2>&1
done
echo "$(date +%H:%M:%S) F2 GPU DONE" >> $L
