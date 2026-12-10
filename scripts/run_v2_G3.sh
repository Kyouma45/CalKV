#!/bin/zsh
# G3 (VALIDATION diagnostic, CPU): matched pair at 15%, both arms protect sinks + the last 512 prompt tokens and select
# from [0, P - 512): (i) votes from the last 32 queries, (ii) from the 32 queries ending 512 earlier. Plain tuned SnapKV
# (2.412, tuning row) is the reference. pg19_val (seed 0, 20 books). After D.
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
until grep -q "D DONE" results/v2/log_D.txt 2>/dev/null; do sleep 120; done
touch /tmp/amtr_priority
while [ $(ps -axo args | grep -- "--name sweep_[a-z_]*f[0-9]*$" | grep -vc -- "--name sweep_ours") -gt 0 ]; do sleep 30; done
for A in g3i g3ii; do
  python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" \
    --method snapkv_$A --frac 0.15 --obs 32 --kernel 7 --L 8192 --W 256 --key_W 256 --n_docs 20 --tasks pg19_val --seed 0 \
    --name v2G3_snapkv_${A}_f15 >> results/v2/log_G3.txt 2>&1
done
echo "G3 rc=$?" >> results/v2/log_G3.txt
pgrep -f "scripts/queue_ours.sh|scripts/run_v2_step1.sh" >/dev/null || rm -f /tmp/amtr_priority
