#!/bin/zsh
# v2 D (VALIDATION seeds, exploratory): query-shift benchmark at 15%. Tasks: multiturn (existing; P after Q1), mtq
# (one fact per quarter, P after Q1) and mtq_agnostic (same examples, P before any question). Per-turn EM recorded.
# Methods: tuned StreamingLLM / SnapKV / CAKE / Razor / LightTransfer, KVzip (query-agnostic), ours v1 (a)@15. Seed 1 = validation examples.
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
until grep -q "STEP1 DONE" results/v2/log_step1.txt 2>/dev/null; do sleep 120; done
ev() { touch /tmp/amtr_priority; while [ $(ps -axo args | grep -- "--name sweep_[a-z_]*f[0-9]*$" | grep -vc -- "--name sweep_ours") -gt 0 ]; do sleep 30; done
       python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" >> results/v2/log_D.txt 2>&1; }
C=(--L 8192 --W 256 --key_W 256 --n 20 --seed 1 --tasks multiturn,mtq,mtq_agnostic)
typeset -A M
M=(streaming "--method streaming --frac 0.15" snapkv "--method snapkv --frac 0.15 --obs 32 --kernel 7"
   cake "--method cake --frac 0.15 --tau1 2 --tau2 1.5" razor "--method razor --frac 0.15 --razor_frac 0.1"
   lighttransfer "--method lighttransfer --frac 0.15 --obs 32" kvzip "--method kvzip --frac 0.15"
   ours "--method fold --variant B3 --heads results/eval/knapsack_modes_lc8k_llr_f15.json --params_tag lc8k_a15 --bank_bytes 2 --extra 0")
for k in streaming snapkv cake razor lighttransfer kvzip ours; do
  [ -f results/eval/Qwen3-0.6B-Base_v2D_${k}_f15.json ] || ev ${=M[$k]} ${C[@]} --name v2D_${k}_f15
done
echo "D DONE" >> results/v2/log_D.txt
pgrep -f "scripts/queue_ours.sh" >/dev/null || rm -f /tmp/amtr_priority
