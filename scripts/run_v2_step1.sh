#!/bin/zsh
# v2 Step 1 (VALIDATION, exploratory): tuned CAKE / SnapKV at 15% + {mean, moment} compensation over their evicted set,
# equal bytes; pg19_val key-NLL (seed 0, 20 books) + deciding EM on validation seeds (multiturn, seed 1), as in tuning.
# Gated: after Step 0, at most one sweep eval beside it.
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
until grep -q "STEP0 rc=" results/v2/log_step0.txt 2>/dev/null; do sleep 60; done
ev() { touch /tmp/amtr_priority; while [ $(ps -axo args | grep -- "--name sweep_[a-z_]*f[0-9]*$" | grep -vc -- "--name sweep_ours") -gt 0 ]; do sleep 30; done
       python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" >> results/v2/log_step1.txt 2>&1; }
for F in 15 35; do
for M in cake snapkv; do
  [ $M = cake ] && X=(--tau1 2 --tau2 1.5) || X=(--obs 32 --kernel 7)
  for C in reskv mean mean2 cov moment; do
    [ $C = reskv ] && Y=(--plugin reskv) || Y=(--comp $C)
    for T in pg19_val:0 multiturn:1; do
      N=v2s1_${M}_${C}_f${F}_${T%%:*}
      [ -f results/eval/Qwen3-0.6B-Base_$N.json ] && continue
      ev --method $M ${X[@]} --frac 0.$F ${Y[@]} --L 8192 --W 256 --key_W 256 --n 20 --n_docs 20 --tasks ${T%%:*} --seed ${T##*:} --name $N
    done
  done
done
done
echo "STEP1 DONE" >> results/v2/log_step1.txt
