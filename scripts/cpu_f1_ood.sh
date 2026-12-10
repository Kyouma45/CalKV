#!/bin/zsh
# F1-OOD (pre-registered secondary): WikiText-2 key-token NLL, joint B3 bf16 vs drop_x65 (+ layer-local reference). CPU.
cd "$(dirname "$0")/.."
export AMTR_DEVICE=cpu
LOG=results/eval/log_cpu_gate.txt
L6=12,26,25,24,14,8
ev() { python3 -c "import torch; torch.set_num_threads(4); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" >> $LOG 2>&1; }
ev --method drop --layers $L6 --extra 65 --L 8192 --W 256 --n 21 --tasks ood_wiki --name f1ood_drop_x65_L8192
ev --method fold --variant B3 --params_tag lc8k_joint --layers $L6 --extra 65 --bank_bytes 2 --L 8192 --W 256 --n 21 --tasks ood_wiki --name f1ood_fold_B3joint_bf16_L8192
ev --method fold --variant B3 --params_tag lc8k --layers $L6 --extra 65 --bank_bytes 2 --L 8192 --W 256 --n 21 --tasks ood_wiki --name f1ood_fold_B3layerlocal_bf16_L8192
python3 scripts/gate_decide.py --key_task ood_wiki --single f1ood_fold_B3joint_bf16_L8192:65 --drop_name f1ood_drop_x65_L8192 --out results/decision_F1_ood_joint.json >> $LOG 2>&1
python3 scripts/gate_decide.py --key_task ood_wiki --single f1ood_fold_B3layerlocal_bf16_L8192:65 --drop_name f1ood_drop_x65_L8192 --out results/decision_F1_ood_layerlocal.json >> $LOG 2>&1
echo "$(date +%H:%M:%S) F1-OOD DONE" >> $LOG
