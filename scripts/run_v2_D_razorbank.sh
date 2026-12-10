#!/bin/zsh
# D (VALIDATION seeds, n = 20) for Razor + bank (Step 2b @15%), right after the CAKE + bank D run (amtr-07, 2026-11-27).
cd "$(dirname "$0")/.."
source scripts/heavy_lock.sh
until grep -q "V2 D CAKEBANK DONE\|v2 test eval FAILED\|v2 test decision FAILED" results/queue.log; do sleep 120; done
touch /tmp/amtr_priority
export AMTR_DEVICE=cpu
N=v2D_razorbank_f15
if [ ! -f results/eval/Qwen3-0.6B-Base_$N.json ]; then
  heavy_lock
  python3 -c "import torch; torch.set_num_threads(8); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" \
    --method razor --razor_frac 0.1 --frac 0.15 --plugin bank --params_tag v2s2b_razor15 --bank_bytes 2 \
    --L 8192 --W 256 --key_W 256 --n 20 --seed 1 --tasks multiturn,mtq,mtq_agnostic --name $N >> results/v2/log_D.txt 2>&1
  rc=$?; heavy_unlock
  [ $rc -eq 0 ] || { echo "$(date +%H:%M:%S) v2 D razorbank FAILED: STOP" >> results/queue.log; exit 1; }
fi
echo "$(date +%H:%M:%S) V2 D RAZORBANK DONE" >> results/queue.log
