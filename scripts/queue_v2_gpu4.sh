#!/bin/zsh
# GPU order (user decision 2026-11-27): G1(b) -> Step 2 seed replicate -> Step 2b @35% iff its pre-registered rule
# -> G1(c). One MPS job at a time; each stage's CPU val evals take the shared CPU-eval lock. VALIDATION only.
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
source scripts/heavy_lock.sh
Q=results/queue.log
log() { echo "$(date +%H:%M:%S) $*" >> $Q; }
gpu_wait() { while pgrep -f "scripts/phase2_joint|scripts/phase2_layer|scripts/v2_step2_joint|scripts/g1_reskv_train" >/dev/null; do sleep 60; done; }
plateau() { python3 - $1 $2 <<'PY'
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
n = int(sys.argv[2]); a, b = c[n - 25], c[n - 1]
sys.exit(0 if (b - a) / a > -0.01 else 1)
PY
}
train() {  # $1 label, $2 json path, then the command (without --steps / --resume)
  local label=$1 J=$2 steps=200; shift 2
  while true; do
    gpu_wait; log "START $label steps=$steps"
    "$@" --steps $steps --eval_every 25 --resume >> results/v2/log_$label.txt 2>&1 || { log "$label FAILED: STOP"; exit 1; }
    log "END $label"
    plateau $J $steps && return 0
    steps=$((steps + 100)); log "$label not plateaued: extending to $steps"
    [ $steps -gt 600 ] && { log "$label still not plateaued at 600: STOP"; exit 1; }
  done
}
cpu_ev() {  # val evals on CPU (skips results that already exist, so the queue can be restarted)
  local nm=${@[-1]}
  [ -f results/eval/Qwen3-0.6B-Base_$nm.json ] && return 0
  heavy_lock
  AMTR_DEVICE=cpu python3 -c "import torch; torch.set_num_threads(6); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" --L 8192 --W 256 --key_W 256 --n 20 --n_docs 20 >> results/v2/log_gpu4_evals.txt 2>&1
  local rc=$?; heavy_unlock; [ $rc -eq 0 ] || { log "eval FAILED ($*): STOP"; exit 1; }
}
CK=(--method cake --tau1 2 --tau2 1.5 --frac 0.15)
# 1. G1 (b): layer-local learned ResKV corrections
train g1_local results/phase2/g1_g1_local.json python3 -u scripts/g1_reskv_train.py --mode local --tag g1_local
( cpu_ev ${CK[@]} --plugin reskv --adapt_tag g1_local --tasks pg19_val --seed 0 --name g1b_cake_reskv_local_f15_pg19_val
  cpu_ev ${CK[@]} --plugin reskv --adapt_tag g1_local --tasks multiturn --seed 1 --name g1b_cake_reskv_local_f15_multiturn
  log "G1B DONE" ) &  # CPU evals in the background: the GPU moves straight on
# 2. Step 2 seed replicate
train v2s2_s2 results/phase2/joint_v2s2_cake15_s2_B3.json python3 -u scripts/v2_step2_joint.py --selector cake --frac 0.15 --tag v2s2_cake15_s2 --seed 2
( cpu_ev ${CK[@]} --plugin bank --params_tag v2s2_cake15_s2 --bank_bytes 2 --tasks pg19_val --seed 0 --name v2s2_s2_cake_bank_f15_pg19_val
  cpu_ev ${CK[@]} --plugin bank --params_tag v2s2_cake15_s2 --bank_bytes 2 --tasks multiturn --seed 1 --name v2s2_s2_cake_bank_f15_multiturn
  log "V2S2 SEED2 DONE" ) &
# 3. Step 2b @35% iff the pre-registered rule holds (needs the Step 2b @15% val evals)
until grep -q "V2 STEP2B DONE" $Q; do sleep 120; grep -q "v2 step2b eval FAILED\|v2 step2b FAILED" $Q && { log "2b35: Step 2b failed: skip"; break; }; done
# hold (amtr-07, 2026-11-27): 2b @35% waits until audits 1-3 have been reviewed (marker file written after review)
until [ -f results/v2/step2b_audit_ok ] || [ -f results/v2/step2b_audit_fail ]; do sleep 300; done
if [ -f results/v2/step2b_audit_ok ] && grep -q "V2 STEP2B DONE" $Q && python3 scripts/step2b_decide.py >> results/v2/log_step2b.txt 2>&1; then
  log "2b35 rule met"
  train v2s2b35 results/phase2/joint_v2s2b_razor35_B3.json python3 -u scripts/v2_step2_joint.py --selector razor --frac 0.35 --tag v2s2b_razor35
  SYN=niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn
  R=(--method razor --razor_frac 0.1 --frac 0.35)
  cpu_ev ${R[@]} --tasks pg19_val --seed 0 --name v2val_razor_f35_pg19_val
  cpu_ev ${R[@]} --tasks $SYN --seed 1 --name v2val_razor_f35_syn
  cpu_ev ${R[@]} --plugin bank --params_tag v2s2b_razor35 --bank_bytes 2 --tasks pg19_val --seed 0 --name v2s2b_razor_bank_f35_pg19_val
  cpu_ev ${R[@]} --plugin bank --params_tag v2s2b_razor35 --bank_bytes 2 --tasks $SYN --seed 1 --name v2s2b_razor_bank_f35_syn
  log "V2 STEP2B35 DONE"
else
  log "V2 2B35 SKIPPED (rule not met or 2b unavailable)"
fi
# 4. G1 (c): joint
train g1_joint results/phase2/g1_g1_joint.json python3 -u scripts/g1_reskv_train.py --mode joint --tag g1_joint
cpu_ev ${CK[@]} --plugin reskv --adapt_tag g1_joint --tasks pg19_val --seed 0 --name g1c_cake_reskv_joint_f15_pg19_val
cpu_ev ${CK[@]} --plugin reskv --adapt_tag g1_joint --tasks multiturn --seed 1 --name g1c_cake_reskv_joint_f15_multiturn
wait
log "G1C DONE (G2 code pending)"
