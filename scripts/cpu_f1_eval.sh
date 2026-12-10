#!/bin/zsh
# F1 CPU evals (same device / n as the gate). Waits for the joint B3 adapters and for the CPU to be free.
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
LOG=results/eval/log_cpu_gate.txt
LAYERS=12,26,25,24,14,8
ev() { python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" >> $LOG 2>&1; }
until [ -f results/phase2/joint_lc8k_joint_B3.json ]; do sleep 120; done
while pgrep -f "gate_fallback_secondary.sh|eval_suite.py" >/dev/null; do sleep 60; done
# (1) F3 recipe selection on VALIDATION books: joint vs layer-local B3 bf16, key-token NLL
ev --method fold --variant B3 --params_tag lc8k --layers $LAYERS --extra 65 --bank_bytes 2 --L 8192 --W 256 --n 20 --tasks pg19_val --name f1_val_B3_layerlocal_bf16_L8192
ev --method fold --variant B3 --params_tag lc8k_joint --layers $LAYERS --extra 65 --bank_bytes 2 --L 8192 --W 256 --n 20 --tasks pg19_val --name f1_val_B3_joint_bf16_L8192
echo "$(date +%H:%M:%S) F1 VAL (recipe selection) DONE" >> $LOG
# Plateau check on VALIDATION KL before any test eval (pre-registered): if val KL still improves by > 1% from step
# 175 to 199, stop here and flag; any training extension is decided on val only, before the deciding test eval.
python3 - <<'PY' || { echo "$(date +%H:%M:%S) F1 PAUSED: val curve not plateaued; extension to be decided on val" >> $LOG; exit 0; }
import json, sys
c = {p["step"]: p["val_kl"] for p in json.load(open("results/phase2/joint_lc8k_joint_B3.json"))["curve"]}
a, b = c[175], c[max(c)]
rel = (b - a) / a
json.dump({"val_kl_175": a, "val_kl_last": b, "last_step": max(c), "rel_change": rel, "plateaued": rel > -0.01},
          open("results/eval/f1_plateau_B3.json", "w"), indent=1)
sys.exit(0 if rel > -0.01 else 1)
PY
# (2) deciding F1 test: joint B3 bf16 vs drop_x65, all tasks, test split
ev --method fold --variant B3 --params_tag lc8k_joint --layers $LAYERS --extra 65 --bank_bytes 2 --L 8192 --W 256 --n 20 --name f1_fold_B3joint_bf16_L8192
python3 scripts/gate_decide.py --single f1_fold_B3joint_bf16_L8192:65 --out results/decision_F1.json >> $LOG 2>&1
python3 - <<'PY'
import json
d = json.load(open("results/decision_F1.json"))
d["learning_curve_plateau"] = json.load(open("results/eval/f1_plateau_B3.json"))
d["recipe_selection_val"] = {k: json.load(open(f"results/eval/Qwen3-0.6B-Base_f1_val_B3_{k}_bf16_L8192.json"))["tasks"]["pg19_val"]["mean"]
                             for k in ("layerlocal", "joint")}
json.dump(d, open("results/decision_F1.json", "w"), indent=1)
PY
echo "$(date +%H:%M:%S) F1 DECISION DRAFT DONE" >> $LOG
