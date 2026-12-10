#!/bin/zsh
# Step 2b audits (amtr-07, 2026-11-27; VALIDATION). CPU, priority over the blinded sweep; shares the CPU-eval lock.
cd "$(dirname "$0")/.."
source scripts/heavy_lock.sh
touch /tmp/amtr_priority
export AMTR_DEVICE=cpu
Q=results/queue.log
log() { echo "$(date +%H:%M:%S) $*" >> $Q; }

python3 -u scripts/audit_2b_causality.py >> results/v2/log_audit.txt 2>&1 || log "AUDIT1 script FAILED"

ev() { python3 -c "import torch; torch.set_num_threads(6); import runpy, sys; sys.argv=['eval_suite.py'] + sys.argv[1:]; runpy.run_path('scripts/eval_suite.py', run_name='__main__')" "$@" --L 8192 --W 256 --key_W 256 >> results/v2/log_audit.txt 2>&1; local rc=$?; [ $rc -eq 0 ] || log "audit eval FAILED ($*)"; }
R=(--method razor --razor_frac 0.1 --frac 0.15)
ev --method full --tasks pg19_val --n_docs 20 --seed 0 --name v2audit_full_pg19_val
ev ${R[@]} --tasks ood_wiki --n_docs 21 --seed 0 --name v2audit_razor_ood_wiki
ev ${R[@]} --plugin bank --params_tag v2s2b_razor15 --bank_bytes 2 --tasks ood_wiki --n_docs 21 --seed 0 --name v2audit_razorbank_ood_wiki
ev --method full --tasks ood_wiki --n_docs 21 --seed 0 --name v2audit_full_ood_wiki
ev --method razor_window --razor_frac 0.1 --frac 0.15 --tasks pg19_val --n_docs 20 --seed 0 --name v2audit_razor_window_nocomp_pg19_val
ev --method razor_window_comp --razor_frac 0.1 --frac 0.15 --tasks pg19_val --n_docs 20 --seed 0 --name v2audit_razor_window_comp_pg19_val
log "STEP2B AUDITS DONE"
