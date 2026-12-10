#!/bin/zsh
# CPU test evals after the GPU queues (same device / n = 20 / procedure as the gate):
#   (1) F1 secondary (H2): joint B5 bf16 vs drop_x193;
#   (2) F2 deciding: joint B3 bf16 at W' = 576 vs drop_x385;  (3) F2 secondary: W' = 320 vs drop_x129.
# Each arm runs its test eval only if its joint validation curve has plateaued (pre-registered 175 -> last-step rule,
# PLAN.md Phase 2b F1); otherwise it is logged PAUSED and skipped. Key / far tokens stay at W = 256 (--key_W 256).
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
LOG=results/eval/log_cpu_gate.txt
L6=12,26,25,24,14,8
ev() { python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" >> $LOG 2>&1; }
plateau() {  # $1 = joint JSON, $2 = output JSON; exit 0 iff plateaued
  python3 - "$1" "$2" <<'PY'
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open(sys.argv[1]))["curve"]}
a, b = c[175], c[max(c)]
rel = (b - a) / a
json.dump({"val_kl_175": a, "val_kl_last": b, "last_step": max(c), "rel_change": rel, "plateaued": rel > -0.01},
          open(sys.argv[2], "w"), indent=1)
sys.exit(0 if rel > -0.01 else 1)
PY
}
arm() {  # $1 = joint JSON, $2 = arm label, then: decision name, fold name, extra (E), eval args...
  local joint=$1 label=$2 dec=$3 fold=$4 E=$5; shift 5
  until [ -f $joint ]; do sleep 120; done
  while pgrep -f "cpu_f1_ood.sh|eval_suite.py" >/dev/null; do sleep 60; done
  if ! plateau $joint results/eval/plateau_$label.json; then
    echo "$(date +%H:%M:%S) $label PAUSED: val curve not plateaued; extension to be decided on val" >> $LOG; return
  fi
  ev "$@" --name $fold
  python3 scripts/gate_decide.py --single $fold:$E --out results/$dec.json >> $LOG 2>&1
  echo "$(date +%H:%M:%S) $label DONE -> results/$dec.json" >> $LOG
}
arm results/phase2/joint_lc8k_joint_B5.json F1_B5joint decision_F1_B5joint f1_fold_B5joint_bf16_L8192 193 \
  --method fold --variant B5 --params_tag lc8k_joint --layers $L6 --extra 193 --bank_bytes 2 --L 8192 --W 256 --n 20
arm results/phase2/joint_f2w576_joint_B3.json F2_E385 decision_F2 f2_fold_B3joint_W576_L8192 385 \
  --method fold --variant B3 --params_tag f2w576_joint --layers $L6 --extra 0 --bank_bytes 2 --L 8192 --W 576 --key_W 256 --n 20
arm results/phase2/joint_f2w320_joint_B3.json F2_E129 decision_F2_E129 f2_fold_B3joint_W320_L8192 129 \
  --method fold --variant B3 --params_tag f2w320_joint --layers $L6 --extra 0 --bank_bytes 2 --L 8192 --W 320 --key_W 256 --n 20
echo "$(date +%H:%M:%S) CPU F1-B5 / F2 DONE" >> $LOG
