#!/bin/zsh
# After Step 2b @15%: mechanical 35% rule; if met, Step 2b @35% (GPU joint + CPU val evals of tuned Razor and Razor+bank).
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
Q=results/queue.log
log() { echo "$(date +%H:%M:%S) $*" >> $Q; }
until grep -q "V2 STEP2B DONE" $Q; do sleep 120; pgrep -f queue_v2_gpu2.sh >/dev/null || grep -q "V2 STEP2B DONE" $Q || { log "2b35: Step 2b queue gone without DONE: STOP"; exit 1; }; done
if ! python3 scripts/step2b_decide.py >> results/v2/log_step2b.txt 2>&1; then log "V2 2B35 SKIPPED (rule not met)"; exit 0; fi
log "2b35 rule met: queue 35%"
steps=200
while true; do
  log "START v2 step2b35 joint steps=$steps"
  python3 -u scripts/v2_step2_joint.py --selector razor --frac 0.35 --tag v2s2b_razor35 --steps $steps --eval_every 25 --resume \
    >> results/v2/log_step2b35.txt 2>&1 || { log "v2 step2b35 FAILED: STOP"; exit 1; }
  log "END v2 step2b35 joint"
  python3 - results/phase2/joint_v2s2b_razor35_B3.json $steps <<'PY' && break
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
n = int(sys.argv[2]); a, b = c[n - 25], c[n - 1]
sys.exit(0 if (b - a) / a > -0.01 else 1)
PY
  steps=$((steps + 100)); log "v2s2b35 not plateaued: extending to $steps"
  [ $steps -gt 600 ] && { log "v2s2b35 still not plateaued at 600: STOP"; exit 1; }
done
export AMTR_DEVICE=cpu
SYN=niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn
ev() { python3 -c "import torch; torch.set_num_threads(6); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" --L 8192 --W 256 --key_W 256 --n 20 --n_docs 20 >> results/v2/log_step2b35.txt 2>&1 || { log "v2 step2b35 eval FAILED: STOP"; exit 1; }; }
ev --method razor --razor_frac 0.1 --frac 0.35 --tasks pg19_val --seed 0 --name v2val_razor_f35_pg19_val
ev --method razor --razor_frac 0.1 --frac 0.35 --tasks $SYN --seed 1 --name v2val_razor_f35_syn
ev --method razor --razor_frac 0.1 --frac 0.35 --plugin bank --params_tag v2s2b_razor35 --bank_bytes 2 --tasks pg19_val --seed 0 --name v2s2b_razor_bank_f35_pg19_val
ev --method razor --razor_frac 0.1 --frac 0.35 --plugin bank --params_tag v2s2b_razor35 --bank_bytes 2 --tasks $SYN --seed 1 --name v2s2b_razor_bank_f35_syn
log "V2 STEP2B35 DONE"
