#!/bin/zsh
# F1 seed replicates (robustness, not re-deciding; PLAN.md Phase 2b F1): seeds 1 and 2 of the whole F1 pipeline,
# layer-local B3 (lc8k recipe) then joint B3 (F1 recipe). GPU, one MPS job at a time; resumable.
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
L=results/queue.log
source scripts/heavy_lock.sh
run() { echo "$(date +%H:%M:%S) START $*" >> $L; "$@"; echo "$(date +%H:%M:%S) END rc=$? $2" >> $L; }
while pgrep -f "queue_f2.sh|scripts/phase2_layer|scripts/phase1.py|scripts/phase2_joint" >/dev/null; do sleep 60; done
for S in 1 2; do
  run python3 -u scripts/phase2_layer.py --source pg19 --L 8192 --W 256 --n_train 16 --n_val 4 --steps 300 --eval_every 50 \
    --lr_rest 2e-2 --group 1 --head_groups 2 --tag lc8k --seed $S --layers 12,26,25,24,14,8 --variants B3 >> results/phase2/log_seeds.txt 2>&1
  heavy_lock
  run python3 -u scripts/phase2_joint.py --variant B3 --init_tag lc8k --init_seed $S --seed $S --tag lc8k_joint_s$S --steps 200 \
    --eval_every 25 --resume >> results/phase2/log_seeds.txt 2>&1
  heavy_unlock
done
echo "$(date +%H:%M:%S) SEEDS GPU DONE" >> $L
