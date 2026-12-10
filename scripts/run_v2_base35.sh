#!/bin/zsh
# Missing VALIDATION baselines for Step 1 at 35%: plain tuned CAKE / SnapKV (pg19_val seed 0, multiturn seed 1). Low priority.
cd "$(dirname "$0")/.."
source scripts/heavy_lock.sh
until grep -q "V2 D CAKEBANK DONE\|v2 test eval FAILED\|v2 test decision FAILED" results/queue.log; do sleep 120; done
export AMTR_DEVICE=cpu
for M in cake snapkv; do
  [ $M = cake ] && X=(--tau1 2 --tau2 1.5) || X=(--obs 32 --kernel 7)
  for T in pg19_val:0 multiturn:1; do
    N=v2val_${M}_f35_${T%%:*}
    [ -f results/eval/Qwen3-0.6B-Base_$N.json ] && continue
    heavy_lock
    python3 -c "import torch; torch.set_num_threads(6); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" \
      --method $M ${X[@]} --frac 0.35 --L 8192 --W 256 --key_W 256 --n 20 --n_docs 20 --tasks ${T%%:*} --seed ${T##*:} --name $N >> results/v2/log_base35.txt 2>&1
    heavy_unlock
  done
done
echo "$(date +%H:%M:%S) V2 BASE35 DONE" >> results/queue.log
