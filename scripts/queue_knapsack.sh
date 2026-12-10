#!/bin/zsh
# Knapsack adapters (PLAN.md §4), GPU, after the F1 seed replicates: Stage 1 B3 for the new candidates (lc8k recipe),
# sampler config, then arm (c) allocation-agnostic joint and arm (a) joint on the 15% knapsack set. Each joint run:
# 200 steps, extended in blocks of 100 while the validation KL still improves by > 1% over its last 25 steps.
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
L=results/queue.log
source scripts/heavy_lock.sh
run() { echo "$(date +%H:%M:%S) START $*" >> $L; "$@"; echo "$(date +%H:%M:%S) END rc=$? $2" >> $L; }
while pgrep -f "queue_seeds.sh|queue_f2.sh|scripts/phase2_layer|scripts/phase1.py|scripts/phase2_joint" >/dev/null; do sleep 60; done
NEW=0,1,2,3,4,7,9,10,15,17,18,19,20,21,22,23,27
run python3 -u scripts/phase2_layer.py --source pg19 --L 8192 --W 256 --n_train 16 --n_val 4 --steps 300 --eval_every 50 \
  --lr_rest 2e-2 --group 1 --head_groups 2 --tag lc8k --layers $NEW --variants B3 >> results/phase2/log_knapsack.txt 2>&1
AMTR_DEVICE=cpu python3 scripts/knapsack_tools.py config --tag lc8k >> results/phase2/log_knapsack.txt 2>&1 || { echo "$(date +%H:%M:%S) KNAPSACK CONFIG FAILED" >> $L; exit 1; }
joint() {  # $1 = tag, rest = selection args
  local tag=$1; shift
  local steps=200
  while true; do
    heavy_lock
    echo "$(date +%H:%M:%S) START joint $tag steps=$steps $*" >> $L
    python3 -u scripts/phase2_joint.py --variant B3 --init_tag lc8k --tag $tag --steps $steps --eval_every 25 --resume "$@" \
      >> results/phase2/log_knapsack.txt 2>&1
    local rc=$?
    heavy_unlock
    echo "$(date +%H:%M:%S) END rc=$rc joint $tag" >> $L
    [ $rc -ne 0 ] && { echo "$(date +%H:%M:%S) $tag FAILED (rc=$rc): STOP, report" >> $L; return 1; }
    python3 - results/phase2/joint_${tag}_B3.json $steps <<'PY' && break
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
n = int(sys.argv[2]); a, b = c[n - 25], c[n - 1]
sys.exit(0 if (b - a) / a > -0.01 else 1)
PY
    steps=$((steps + 100))
    echo "$(date +%H:%M:%S) $tag not plateaued: extending to $steps steps" >> $L
    [ $steps -gt 600 ] && { echo "$(date +%H:%M:%S) $tag still not plateaued at 600: STOP, report" >> $L; return 1; }
  done
}
joint lc8k_c --sampler_json results/phase2/knapsack_sampler_lc8k.json || exit 1
joint lc8k_a15 --modes_json results/eval/knapsack_modes_lc8k_llr_f15.json || exit 1
echo "$(date +%H:%M:%S) KNAPSACK GPU DONE" >> $L
