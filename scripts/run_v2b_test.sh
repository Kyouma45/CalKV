#!/bin/zsh
# Step 2b TEST (pre-registered, user decision 2026-11-27): Razor + bank at 15% on the fixed sweep spec, after the v2a test.
cd "$(dirname "$0")/.."
source scripts/heavy_lock.sh
Q=results/queue.log
until grep -q "V2 TEST DONE\|v2 test eval FAILED\|v2 test decision FAILED" $Q; do sleep 120; done
touch /tmp/amtr_priority
export AMTR_DEVICE=cpu
N=sweep_v2razorbank_f15
if [ ! -f results/eval/Qwen3-0.6B-Base_$N.json ]; then
  heavy_lock
  python3 -c "import torch; torch.set_num_threads(8); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" \
    --method razor --razor_frac 0.1 --frac 0.15 --plugin bank --params_tag v2s2b_razor15 --bank_bytes 2 \
    --L 8192 --W 256 --n_sink 4 --key_W 256 --n 20 --seed 0 --tasks niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn,pg19 \
    --name $N >> results/v2/log_v2test.txt 2>&1
  rc=$?; heavy_unlock
  [ $rc -eq 0 ] || { echo "$(date +%H:%M:%S) v2b test eval FAILED: STOP" >> $Q; exit 1; }
  git add results/eval/Qwen3-0.6B-Base_$N.json && git commit -q -m "v2b TEST (pre-registered): $N" -- results/eval/Qwen3-0.6B-Base_$N.json
fi
python3 scripts/v2_test_decide.py --ours $N --ref sweep_razor_f15 --reported "cake_bank:sweep_v2cakebank_f15,cake:sweep_cake_f15" \
  --out results/v2/decision_v2b_test_f15.json >> results/v2/log_v2test.txt 2>&1 || { echo "$(date +%H:%M:%S) v2b test decision FAILED" >> $Q; exit 1; }
echo "$(date +%H:%M:%S) V2B TEST DONE (draft decision written)" >> $Q
