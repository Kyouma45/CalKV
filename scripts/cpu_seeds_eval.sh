#!/bin/zsh
# CPU test evals for the F1 seed replicates (same procedure / n = 20 as F1; robustness, not re-deciding).
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
LOG=results/eval/log_cpu_gate.txt
source scripts/heavy_lock.sh
L6=12,26,25,24,14,8
ev() { heavy_lock; python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" >> $LOG 2>&1; local rc=$?; heavy_unlock; return $rc; }
for S in 1 2; do
  J=results/phase2/joint_lc8k_joint_s${S}_B3.json
  until [ -f $J ]; do sleep 120; done
  while pgrep -f "eval_suite.py" >/dev/null; do sleep 60; done
  python3 - $J results/eval/plateau_F1_seed$S.json <<'PY'
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
a, b = c[175], c[max(c)]
json.dump({"val_kl_175": a, "val_kl_last": b, "last_step": max(c), "rel_change": (b - a) / a, "plateaued": (b - a) / a > -0.01},
          open(sys.argv[2], "w"), indent=1)
PY
  ev --method fold --variant B3 --params_tag lc8k_joint_s$S --layers $L6 --extra 65 --bank_bytes 2 --L 8192 --W 256 --n 20 --name f1_fold_B3joint_bf16_s${S}_L8192
  python3 scripts/gate_decide.py --single f1_fold_B3joint_bf16_s${S}_L8192:65 --out results/eval/f1_seedrep_s$S.json >> $LOG 2>&1
  echo "$(date +%H:%M:%S) F1 SEED $S DONE" >> $LOG
done
