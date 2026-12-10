#!/bin/zsh
# CPU (user decision 2026-11-27): after Step 2b @15% val evals -> the pre-registered Step 2 TEST evaluation (fixed sweep spec)
# + reported-only CAKE+ResKV and CAKE+mean token on test -> decision draft -> D (VALIDATION) for CAKE + bank.
cd "$(dirname "$0")/.."
source scripts/heavy_lock.sh
Q=results/queue.log
log() { echo "$(date +%H:%M:%S) $*" >> $Q; }
until grep -q "V2 STEP2B DONE\|v2 step2b eval FAILED\|v2 step2b FAILED" $Q; do sleep 120; done
touch /tmp/amtr_priority
export AMTR_DEVICE=cpu
SPEC=(--L 8192 --W 256 --n_sink 4 --key_W 256 --n 20 --seed 0 --tasks niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn,pg19)
ev() { heavy_lock; python3 -c "import torch; torch.set_num_threads(8); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" >> results/v2/log_v2test.txt 2>&1; local rc=$?; heavy_unlock; [ $rc -eq 0 ] || { log "v2 test eval FAILED ($*): STOP"; exit 1; }; }
C=(--method cake --tau1 2 --tau2 1.5 --frac 0.15)
[ -f results/eval/Qwen3-0.6B-Base_sweep_v2cakebank_f15.json ] || ev ${C[@]} --plugin bank --params_tag v2s2_cake15 --bank_bytes 2 ${SPEC[@]} --name sweep_v2cakebank_f15
git add results/eval/Qwen3-0.6B-Base_sweep_v2cakebank_f15.json && git commit -q -m "v2 TEST (pre-registered): sweep_v2cakebank_f15" -- results/eval/Qwen3-0.6B-Base_sweep_v2cakebank_f15.json
[ -f results/eval/Qwen3-0.6B-Base_sweep_v2cakereskv_f15.json ] || ev ${C[@]} --plugin reskv ${SPEC[@]} --name sweep_v2cakereskv_f15
[ -f results/eval/Qwen3-0.6B-Base_sweep_v2cakemean_f15.json ] || ev ${C[@]} --comp mean ${SPEC[@]} --name sweep_v2cakemean_f15
python3 scripts/v2_test_decide.py >> results/v2/log_v2test.txt 2>&1 || { log "v2 test decision FAILED: STOP"; exit 1; }
log "V2 TEST DONE (draft decision written)"
ev ${C[@]} --plugin bank --params_tag v2s2_cake15 --bank_bytes 2 --L 8192 --W 256 --key_W 256 --n 20 --seed 1 --tasks multiturn,mtq,mtq_agnostic --name v2D_cakebank_f15
log "V2 D CAKEBANK DONE"
