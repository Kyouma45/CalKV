#!/bin/zsh
# CPU-side gate baselines (no trained params needed): full attention and drop at each bank variant's own byte cost,
# on the six gate layers, 8K PG-19 regime (W = 256, N/W = 32). Runs alongside the GPU queue; guarded by the watchdog.
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
LAYERS=12,26,25,24,14,8
run() { python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" >> results/eval/log_cpu_gate.txt 2>&1; }
run --method full --L 8192 --W 256 --n 20 --name gate_full_L8192
for x in 0 65 129 193 257 385; do
  run --method drop --layers $LAYERS --extra $x --L 8192 --W 256 --n 20 --name gate_drop_x${x}_L8192
done
echo "$(date +%H:%M:%S) CPU GATE BASELINES DONE" >> results/eval/log_cpu_gate.txt
