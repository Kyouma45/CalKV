#!/bin/zsh
# v2 GPU queue (user decision 2026-11-26: after F1 seed 2, GPU to Step 2 -> G1(c) -> G2; VALIDATION only).
# Waits until no competitor-worker eval is running (memory), probes 2 steps, then Step 2 joint (F1 recipe + plateau
# rule), then the CPU val evals of CAKE + bank at 15% (pg19_val seed 0, multiturn val seed 1).
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
Q=results/queue.log
log() { echo "$(date +%H:%M:%S) $*" >> $Q; }
touch /tmp/amtr_priority
while [ $(ps -axo args | grep -- "--name sweep_[a-z_]*f[0-9]*$" | grep -vc -- "--name sweep_ours") -gt 0 ]; do sleep 30; done
while pgrep -f "scripts/phase2_joint|scripts/phase2_layer|scripts/v2_step2_joint" >/dev/null; do sleep 60; done
log "START v2 step2 probe"
python3 -u scripts/v2_step2_joint.py --selector cake --frac 0.15 --tag v2s2_cake15_probe --max_steps_probe 2 >> results/v2/log_step2.txt 2>&1 \
  || { log "v2 step2 probe FAILED: STOP"; exit 1; }
log "END v2 step2 probe"
steps=200
while true; do
  log "START v2 step2 joint steps=$steps"
  python3 -u scripts/v2_step2_joint.py --selector cake --frac 0.15 --tag v2s2_cake15 --steps $steps --eval_every 25 --resume \
    >> results/v2/log_step2.txt 2>&1 || { log "v2 step2 FAILED: STOP"; exit 1; }
  log "END v2 step2 joint"
  python3 - results/phase2/joint_v2s2_cake15_B3.json $steps <<'PY' && break
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
n = int(sys.argv[2]); a, b = c[n - 25], c[n - 1]
sys.exit(0 if (b - a) / a > -0.01 else 1)
PY
  steps=$((steps + 100)); log "v2s2 not plateaued: extending to $steps"
  [ $steps -gt 600 ] && { log "v2s2 still not plateaued at 600: STOP"; exit 1; }
done
export AMTR_DEVICE=cpu
for T in pg19_val:0 multiturn:1; do
  python3 -c "import torch; torch.set_num_threads(6); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" \
    --method cake --tau1 2 --tau2 1.5 --frac 0.15 --plugin bank --params_tag v2s2_cake15 --bank_bytes 2 --L 8192 --W 256 --key_W 256 \
    --n 20 --n_docs 20 --tasks ${T%%:*} --seed ${T##*:} --name v2s2_cake_bank_f15_${T%%:*} >> results/v2/log_step2.txt 2>&1 \
    || { log "v2 step2 eval FAILED: STOP"; exit 1; }
done
log "V2 STEP2 DONE"
