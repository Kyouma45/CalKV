#!/bin/zsh
# Re-run ResKV at 15% after the NaN fix (heads without residual entries); VALIDATION, same spec as Step 1.
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
for M in cake snapkv; do
  [ $M = cake ] && X=(--tau1 2 --tau2 1.5) || X=(--obs 32 --kernel 7)
  for T in pg19_val:0 multiturn:1; do
    N=v2s1_${M}_reskv_f15_${T%%:*}
    [ -f results/eval/Qwen3-0.6B-Base_$N.json ] && continue
    python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" \
      --method $M ${X[@]} --frac 0.15 --plugin reskv --L 8192 --W 256 --key_W 256 --n 20 --n_docs 20 --tasks ${T%%:*} --seed ${T##*:} --name $N >> results/v2/log_reskv_rerun.txt 2>&1
  done
done
echo "RESKV RERUN DONE" >> results/v2/log_reskv_rerun.txt
