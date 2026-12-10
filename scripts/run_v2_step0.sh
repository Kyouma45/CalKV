#!/bin/zsh
# v2 Step 0 (VALIDATION, exploratory), gated: at most one sweep eval beside it (memory), 4 threads.
cd "$(dirname "$0")/.."
touch /tmp/amtr_priority  # v2 steps go before the remaining competitor sweep (amtr-07 ordering)
while [ $(ps -axo args | grep -- "--name sweep_[a-z_]*f[0-9]*$" | grep -vc -- "--name sweep_ours") -gt 0 ]; do sleep 30; done
AMTR_DEVICE=cpu python3 -u -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['v2_step0_residual.py','--n','20']; runpy.run_path('scripts/v2_step0_residual.py', run_name='__main__')" > results/v2/log_step0.txt 2>&1
echo "STEP0 rc=$?" >> results/v2/log_step0.txt
