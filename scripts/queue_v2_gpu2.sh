#!/bin/zsh
# Step 2b (VALIDATION, user-approved 2026-11-26): RazorAttention + jointly calibrated bank at 15%, after Step 2.
# GPU: joint calibration (F1 recipe + plateau rule). CPU: val evals. Synthetic tasks on validation seeds (--seed 1) for
# full / StreamingLLM 15% (ceiling / floor for the deciding-task rule) / tuned Razor / Razor + bank; pg19_val key-NLL
# (seed 0) for Razor + bank (tuned Razor's is in results/tuning/razor.json, same spec).
cd "$(dirname "$0")/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
Q=results/queue.log
log() { echo "$(date +%H:%M:%S) $*" >> $Q; }
until grep -q "V2 STEP2 DONE" $Q; do sleep 120; pgrep -f queue_v2_gpu.sh >/dev/null || grep -q "V2 STEP2 DONE" $Q || { log "step2b: Step 2 queue gone without DONE: STOP"; exit 1; }; done
steps=200
while true; do
  log "START v2 step2b joint steps=$steps"
  python3 -u scripts/v2_step2_joint.py --selector razor --frac 0.15 --tag v2s2b_razor15 --steps $steps --eval_every 25 --resume \
    >> results/v2/log_step2b.txt 2>&1 || { log "v2 step2b FAILED: STOP"; exit 1; }
  log "END v2 step2b joint"
  python3 - results/phase2/joint_v2s2b_razor15_B3.json $steps <<'PY' && break
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
n = int(sys.argv[2]); a, b = c[n - 25], c[n - 1]
sys.exit(0 if (b - a) / a > -0.01 else 1)
PY
  steps=$((steps + 100)); log "v2s2b not plateaued: extending to $steps"
  [ $steps -gt 600 ] && { log "v2s2b still not plateaued at 600: STOP"; exit 1; }
done
export AMTR_DEVICE=cpu
SYN=niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn
ev() { python3 -c "import torch; torch.set_num_threads(6); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" --L 8192 --W 256 --key_W 256 --n 20 --n_docs 20 >> results/v2/log_step2b.txt 2>&1 || { log "v2 step2b eval FAILED: STOP"; exit 1; }; }
[ -f results/eval/Qwen3-0.6B-Base_v2val_full_syn.json ] || ev --method full --tasks $SYN --seed 1 --name v2val_full_syn
[ -f results/eval/Qwen3-0.6B-Base_v2val_streaming_f15_syn.json ] || ev --method streaming --frac 0.15 --tasks $SYN --seed 1 --name v2val_streaming_f15_syn
[ -f results/eval/Qwen3-0.6B-Base_v2val_razor_f15_syn.json ] || ev --method razor --razor_frac 0.1 --frac 0.15 --tasks $SYN --seed 1 --name v2val_razor_f15_syn
ev --method razor --razor_frac 0.1 --frac 0.15 --plugin bank --params_tag v2s2b_razor15 --bank_bytes 2 --tasks $SYN --seed 1 --name v2s2b_razor_bank_f15_syn
ev --method razor --razor_frac 0.1 --frac 0.15 --plugin bank --params_tag v2s2b_razor15 --bank_bytes 2 --tasks pg19_val --seed 0 --name v2s2b_razor_bank_f15_pg19_val
log "V2 STEP2B DONE"
