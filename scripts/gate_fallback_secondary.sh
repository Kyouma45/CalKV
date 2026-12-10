#!/bin/zsh
# Secondary (non-deciding) KV-head fallback runs whose masks differ from the layer-level configuration.
# Skipped as exact duplicates of layer-level runs (all 48/48 heads folded on val): B3 fp32, B5_M2 bf16.
cd "$(dirname "$0")/.."
LOG=results/eval/log_cpu_gate.txt
export AMTR_DEVICE=cpu
for combo in B5:bf16:193:2 B5_M2:fp32:257:4 B5:fp32:385:4; do
  v=${combo%%:*}; rest=${combo#*:}; prec=${rest%%:*}; rest=${rest#*:}; ex=${rest%%:*}; bb=${rest#*:}
  python3 scripts/gate_heads.py --variant $v --precision $prec >> $LOG 2>&1
  python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" \
    --method fold --variant $v --params_tag lc8k --heads results/eval/heads_lc8k_${v}_${prec}.json \
    --extra $ex --bank_bytes $bb --L 8192 --W 256 --n 20 --name gate_heads_fold_${v}_${prec}_L8192 >> $LOG 2>&1
  echo "$(date +%H:%M:%S) HEADS FOLD ${v}_${prec} DONE (secondary)" >> $LOG
done
python3 scripts/gate_decide.py >> $LOG 2>&1
echo "$(date +%H:%M:%S) GATE DRAFT (with secondary fallback runs) DONE" >> $LOG
