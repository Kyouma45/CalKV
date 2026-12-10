#!/bin/zsh
# Registration-2 smoke tests (OSF b5ewd; GPU slot, MPS). TRAIN books for the training probes, VALIDATION data for every
# score; nothing canonical is written (probes never save; M4 probes start from the _600 copies without saving).
# Exits non-zero on the first failure, which blocks every registration-2 task that depends on it.
set -e
setopt pipefail
cd "$(dirname "$0")/.."
# Run 1 (2026-12-01 06:35-06:53, log above in results/sched/reg2_smoke.log) PASSED the M1 / M2a smoke (own pass
# reproduces the CPU VAL rows to 1e-4) and the m2b, m3b, m3a, w32 probes; it then stopped at the M4 probes, which lacked
# --resume and trained from scratch (killed at 07:13). Run 2 starts at the M4 probes (now with --resume, checked below).
RUN1_PASSED=1
if [ -z "$RUN1_PASSED" ]; then
echo "== $(date +%H:%M:%S) M1 / M2a stats_control smoke (pg19_val docs 0-1, niah_single val seed 1)"
python3 -u scripts/stats_control.py --config razor15 --arms own,shuffle,const --tasks pg19_val,niah_single --n 2 \
  --n_train 2 --tag _smoke
fi
probe() {  # name, then v2_step2_joint arguments; fails unless step 0 has nonzero gradients
  local nm=$1; shift
  echo "== $(date +%H:%M:%S) train probe $nm"
  python3 -u scripts/v2_step2_joint.py --selector razor --frac 0.15 "$@" | tee /tmp/reg2_probe_$nm.log
  grep -qE "nonzero grad [1-9][0-9]*/" /tmp/reg2_probe_$nm.log || { echo "probe $nm: no nonzero gradients"; exit 4; }
}
if [ -z "$RUN1_PASSED" ]; then
probe m2b --arm nostate_learnedconst --tag smoke_r2_m2b --max_steps_probe 2 --eval_every 1 --const_books 2
probe m3b --arm nostate_statfree --tag smoke_r2_m3b --max_steps_probe 2 --eval_every 1 --const_books 2
probe m3a --arm lora --tag smoke_r2_m3a --max_steps_probe 2 --eval_every 1
probe w32 --arm nostate --hidden 32 --tag smoke_r2_w32 --max_steps_probe 2 --eval_every 1
fi
for m in "m4calkv nostate v2nostate_razor15_600" "m4bank bank v2s2b_razor15_600"; do
  set -- ${=m}
  probe $1 --arm $2 --tag $3 --steps 600 --max_steps_probe 202 --eval_every 25 --resume
  grep -q "^step 200 grad" /tmp/reg2_probe_$1.log || { echo "probe $1: did not resume at step 200"; exit 4; }
done
probe lessjoint --arm less --tag smoke_r2_lessj --max_steps_probe 2 --eval_every 1
echo "== $(date +%H:%M:%S) LESS layer-local probe"
python3 -u scripts/less_local.py --tag smoke_r2_lessl --max_steps_probe 2 | tee /tmp/reg2_probe_lessl.log
grep -qE "nonzero grad [1-9][0-9]*/" /tmp/reg2_probe_lessl.log || { echo "probe lessl: no nonzero gradients"; exit 4; }
echo "== $(date +%H:%M:%S) sequential layer-local probe (layers 8 -> 12, 2 steps each)"
python3 -u scripts/phase2_layer.py --source pg19 --L 8192 --W 256 --n_train 1 --n_val 1 --steps 2 --eval_every 1 \
  --lr_rest 2e-2 --group 1 --head_groups 2 --variants B3 --layers 12,8 --sequential --tag smoke_r2_seq | tee /tmp/reg2_probe_seq.log
grep -q "layer 12 captured with layers \[8\] folded" /tmp/reg2_probe_seq.log || { echo "probe seq: upstream not folded"; exit 4; }
rm -f results/phase2/params/smoke_r2_*_init_consts.pt results/phase2/params/smoke_r2_seq_* results/phase2/layer_local_smoke_r2_seq.json
echo "== $(date +%H:%M:%S) eval smokes"
python3 -u scripts/reg2_smoke_evals.py
echo "REG2 SMOKE OK $(date +%H:%M:%S)"
