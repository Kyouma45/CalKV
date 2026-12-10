#!/bin/zsh
# Start the two blinded sweep workers once no sweep eval is in flight (at most two CPU evals beside the GPU job).
cd "$(dirname "$0")/.."
while ps -axo args | grep -q -- "--name sweep_[a-z_]*f[0-9]*$"; do sleep 30; done
nohup python3 -u scripts/run_sweep_blind.py --budgets 0.25,0.35,0.5 --threads 8 --worker w1 >/dev/null 2>&1 &
sleep 120
nohup python3 -u scripts/run_sweep_blind.py --budgets 0.5,0.35 --threads 4 --worker w2 >/dev/null 2>&1 &
