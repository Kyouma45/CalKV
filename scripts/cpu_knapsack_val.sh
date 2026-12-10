#!/bin/zsh
# Knapsack (c) vs (a) validation check (PLAN.md §4; VAL books only), then the one-pass r_l re-estimation if (c) is
# adopted. Stops before any test eval.
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
LOG=results/eval/log_knapsack_val.txt
source scripts/heavy_lock.sh
ev() { heavy_lock
       python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" >> $LOG 2>&1; heavy_unlock; }
until grep -q "KNAPSACK GPU DONE" results/queue.log 2>/dev/null; do sleep 300; done
M15=results/eval/knapsack_modes_lc8k_llr_f15.json
ev --method fold --variant B3 --params_tag lc8k_c --layers 12,26,25,24,14,8 --extra 65 --bank_bytes 2 --L 8192 --W 256 --n 20 --tasks pg19_val --name kval_c_f1point
ev --method fold --variant B3 --params_tag lc8k_c --heads $M15 --bank_bytes 2 --L 8192 --W 256 --n 20 --tasks pg19_val --name kval_c_f15
ev --method fold --variant B3 --params_tag lc8k_a15 --heads $M15 --bank_bytes 2 --L 8192 --W 256 --n 20 --tasks pg19_val --name kval_a_f15
python3 - <<'PY' >> $LOG 2>&1
import json
k = lambda n: json.load(open(f"results/eval/Qwen3-0.6B-Base_{n}.json"))["tasks"]["pg19_val"]["mean"]["nll_key"]
pts = {"F1_point": {"c": k("kval_c_f1point"), "a": k("f1_val_B3_joint_bf16_L8192"), "a_source": "lc8k_joint (F1)"},
       "f15": {"c": k("kval_c_f15"), "a": k("kval_a_f15"), "a_source": "lc8k_a15"}}
for v in pts.values():
    v["c_minus_a"] = v["c"] - v["a"]
    v["within_0.03"] = v["c_minus_a"] <= 0.03
out = {"rule": "PLAN.md §4: (c) ADOPTED iff val key-NLL within 0.03 nats of (a) at both budgets", "points": pts,
       "adopted": "c" if all(v["within_0.03"] for v in pts.values()) else "a",
       "status": "mechanical outcome of the pre-registered rule (VAL only)"}
json.dump(out, open("results/eval/knapsack_valcheck.json", "w"), indent=1)
print(json.dumps(out, indent=1))
PY
if python3 -c "import json,sys; sys.exit(0 if json.load(open('results/eval/knapsack_valcheck.json'))['adopted']=='c' else 1)"; then
  heavy_lock
  python3 scripts/knapsack_tools.py rl --tag lc8k --params_tag lc8k_c >> $LOG 2>&1
  heavy_unlock
  echo "$(date +%H:%M:%S) KNAPSACK VAL + RL DONE (adopted c); STOP before the test sweep" >> $LOG
else
  echo "$(date +%H:%M:%S) KNAPSACK VAL DONE: (c) NOT adopted -> (a) per budget; STOP and report" >> $LOG
fi
