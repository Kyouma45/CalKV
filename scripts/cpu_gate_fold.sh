#!/bin/zsh
# CPU-side gate fold evals (same device and n = 20 examples as the baselines). For each bank variant, waits until the
# CPU baseline chain is done AND lc8k banks exist for all six gate layers, then evaluates; finally drafts the decision.
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
LAYERS=(12 26 25 24 14 8)
run() { python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" >> results/eval/log_cpu_gate.txt 2>&1; }
while pgrep -f "cpu_gate_baselines.sh" >/dev/null; do sleep 60; done
for v in B5 B3 B5_M2; do
  until [ $(for l in $LAYERS; do [ -f results/phase2/params/lc8k_L${l}_${v}.pt ] && echo x; done | wc -l) -eq 6 ]; do sleep 120; done
  run --method fold --variant $v --params_tag lc8k --layers 12,26,25,24,14,8 --L 8192 --W 256 --n 20 --name gate_fold_${v}_L8192
  echo "$(date +%H:%M:%S) FOLD $v DONE" >> results/eval/log_cpu_gate.txt
done
python3 scripts/gate_decide.py >> results/eval/log_cpu_gate.txt 2>&1
echo "$(date +%H:%M:%S) GATE DRAFT DONE" >> results/eval/log_cpu_gate.txt
