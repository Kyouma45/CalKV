#!/bin/zsh
# Pre-registered KV-head fallback for the H1(a) gate. Runs only if the final layer-level draft says kill_layer.
cd "$(dirname "$0")/.."
LOG=results/eval/log_cpu_gate.txt
while pgrep -f "scripts/queue.sh" >/dev/null || pgrep -f "cpu_gate_fold.sh" >/dev/null; do sleep 60; done
python3 - <<'PY' || { echo "$(date +%H:%M:%S) FALLBACK SKIPPED (layer-level pass)" >> $LOG; exit 0; }
import json, sys
d = json.load(open("results/gate_decision_draft.json"))
sys.exit(0 if d["decision_layer_granularity"].startswith("kill") else 1)
PY
echo "$(date +%H:%M:%S) FALLBACK START (layer-level kill)" >> $LOG
# 1. GPU: re-score lc8k banks to add per-KV-head r_own (validation books), one MPS job
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
python3 -u scripts/phase2_layer.py --source pg19 --L 8192 --W 256 --n_train 16 --n_val 4 --steps 300 --eval_every 50 \
  --lr_rest 2e-2 --group 1 --head_groups 2 --tag lc8k --rescore --layers 12,26,25,24,14,8 --variants B5,B3,B5_M2 \
  >> results/phase2/log_lc8k.txt 2>&1
python3 - <<'PY' || { echo "$(date +%H:%M:%S) FALLBACK ABORT: rescore did not add per-head r_own" >> $LOG; exit 1; }
import json, sys
r = json.load(open("results/phase2/layer_local_lc8k.json"))
missing = [f"{l}/{v}" for l in (12, 26, 25, 24, 14, 8) for v in ("B3", "B5", "B5_M2") if "r_own_bf16_kv" not in r.get(f"{l}/{v}", {})]
print("missing per-head r_own:", missing)
sys.exit(1 if missing else 0)
PY
echo "$(date +%H:%M:%S) FALLBACK RESCORE DONE (per-head r_own present)" >> $LOG
# 2-3. CPU: head masks from validation, fold evals at own cost (same device / n as the baselines)
export AMTR_DEVICE=cpu
typeset -A EXTRA; EXTRA=(B5_fp32 385 B5_bf16 193 B3_fp32 129 B3_bf16 65 B5_M2_fp32 257 B5_M2_bf16 129)
# the validation-selected B3/bf16 runs first (deciding); the rest are secondary
for combo in B3:bf16 B5_M2:bf16 B3:fp32 B5:bf16 B5_M2:fp32 B5:fp32; do v=${combo%%:*}; prec=${combo##*:}
  python3 scripts/gate_heads.py --variant $v --precision $prec >> $LOG 2>&1
  bb=$([ $prec = fp32 ] && echo 4 || echo 2)
  python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" \
    --method fold --variant $v --params_tag lc8k --heads results/eval/heads_lc8k_${v}_${prec}.json \
    --extra ${EXTRA[${v}_${prec}]} --bank_bytes $bb --L 8192 --W 256 --n 20 --name gate_heads_fold_${v}_${prec}_L8192 >> $LOG 2>&1
  echo "$(date +%H:%M:%S) HEADS FOLD ${v}_${prec} DONE" >> $LOG
  [ ${v}_${prec} = B3_bf16 ] && python3 scripts/gate_decide.py >> $LOG 2>&1 && echo "$(date +%H:%M:%S) GATE DRAFT (deciding fallback run) DONE" >> $LOG
done
python3 scripts/gate_decide.py >> $LOG 2>&1
echo "$(date +%H:%M:%S) GATE DRAFT (with KV-head fallback) DONE" >> $LOG
