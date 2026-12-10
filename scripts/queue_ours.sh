#!/bin/zsh
# Our three-mode TEST sweep under (a) per budget (PLAN.md §4 amendment 2026-11-26): each budget = its layer-local-r
# knapsack allocation + the per-budget joint adapters lc8k_a<pct>. 15% and 35% run now; 25/10/50/5 after their joint
# runs (GPU, after F1 seed 2). CPU evals take priority over the blinded competitor workers; at most two CPU evals.
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
Q=results/queue.log
log() { echo "$(date +%H:%M:%S) $*" >> $Q; }
sweep_evals() { ps -axo args | grep -c -- "--name sweep_[a-z_]*f[0-9]*$"; }
ours() {  # $1 = pct
  local N=sweep_ours_f$1 J=results/eval/Qwen3-0.6B-Base_sweep_ours_f$1.json
  [ -f $J ] && return 0
  touch /tmp/amtr_priority
  while [ $(sweep_evals) -gt 1 ]; do sleep 30; done
  log "START ours $N"
  AMTR_DEVICE=cpu python3 -c "import torch; torch.set_num_threads(8); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" \
    --method fold --variant B3 --heads results/eval/knapsack_modes_lc8k_llr_f$1.json --params_tag lc8k_a$1 --bank_bytes 2 --extra 0 \
    --L 8192 --W 256 --n_sink 4 --key_W 256 --n 20 --seed 0 --tasks niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn,pg19 \
    --name $N >> results/eval/log_sweep_ours.txt 2>&1 || { log "ours $N FAILED: STOP"; rm -f /tmp/amtr_priority; exit 1; }
  rm -f /tmp/amtr_priority
  git add $J && git commit -q -m "sweep (ours, (a) per budget): $N" -- $J
  log "END ours $N"
}
plateau() {
  python3 - $1 $2 <<'PY'
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
n = int(sys.argv[2]); a, b = c[n - 25], c[n - 1]
sys.exit(0 if (b - a) / a > -0.01 else 1)
PY
}
joint() {  # per-budget arm (a), F1 recipe, 200 steps + plateau extensions (max 600)
  local tag=lc8k_a$1 steps=200
  local J=results/phase2/joint_${tag}_B3.json
  [ -f results/phase2/joint_${tag}_B3.ckpt.json ] && steps=$(python3 -c "import json; print(max(200, (json.load(open('results/phase2/joint_${tag}_B3.ckpt.json'))['next_step'] + 99) // 100 * 100))")
  while true; do
    log "START joint $tag steps=$steps"
    python3 -u scripts/phase2_joint.py --variant B3 --init_tag lc8k --init_seed 0 --seed 0 --tag $tag --steps $steps \
      --eval_every 25 --resume --modes_json results/eval/knapsack_modes_lc8k_llr_f$1.json >> results/phase2/log_master.txt 2>&1 \
      || { log "joint $tag FAILED: STOP"; exit 1; }
    log "END joint $tag"
    plateau $J $steps && return 0
    steps=$((steps + 100)); log "$tag not plateaued: extending to $steps steps"
    [ $steps -gt 600 ] && { log "$tag still not plateaued at 600: STOP, report"; exit 1; }
  done
}
ours 15
ours 35
log "OURS 15/35 DONE"
while pgrep -f "scripts/queue_master.sh" >/dev/null || pgrep -f "scripts/phase2_joint|scripts/phase2_layer" >/dev/null; do sleep 60; done
for P in 25 10 50 5; do joint $P; ( ours $P ) & done
wait
log "OURS SWEEP DONE"
