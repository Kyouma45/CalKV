#!/bin/zsh
# Smoke for the registration-2 follow-up (scenario B after M1): CalKV trained with SHUFFLED statistics. GPU slot, MPS.
# TRAIN books for the probe (4 books, 2 steps), VALIDATION docs for the eval path; nothing canonical is written.
set -e
setopt pipefail
cd "$(dirname "$0")/.."
echo "== $(date +%H:%M:%S) training probe (nostate_shufstats, 4 train books, 2 steps)"
python3 -u scripts/v2_step2_joint.py --arm nostate_shufstats --selector razor --frac 0.15 --tag smoke_r2_shuf \
  --n_train_books 4 --max_steps_probe 2 --eval_every 1 | tee /tmp/reg2_probe_shuf.log
grep -q "^shuffled statistics: train shift [1-3] of 4, val shift 1 of 2" /tmp/reg2_probe_shuf.log || { echo "no derangement"; exit 4; }
grep -qE "nonzero grad [1-9][0-9]*/" /tmp/reg2_probe_shuf.log || { echo "no nonzero gradients"; exit 4; }
rm -f results/phase2/params/smoke_r2_shuf_bookstats.pt
echo "== $(date +%H:%M:%S) eval path (stats_control --params_tag, 2 pg19_val docs)"
python3 -u scripts/stats_control.py --config razor15 --params_tag v2nostate_razor15 --arms own,shuffle --tasks pg19_val \
  --n 2 --tag _smoke2
python3 - <<'EOF'
import json
a = json.load(open("results/eval/Qwen3-0.6B-Base_statsctl_razor15_own_pg19_val_smoke2.json"))["tasks"]["pg19_val"]["rows"]
b = json.load(open("results/eval/Qwen3-0.6B-Base_v2nostate_razor_f15_pg19_val.json"))["tasks"]["pg19_val"]["rows"][:2]
d = max(abs(x["nll_key"] - y["nll_key"]) for x, y in zip(a, b))
print("own pass vs CPU VAL rows: max |d key-NLL| = %.2e" % d)
assert d < 1e-2, "eval path does not reproduce CalKV's own-stats rows"
EOF
rm -f results/eval/Qwen3-0.6B-Base_statsctl_razor15_*_smoke2.json
echo "SHUF SMOKE OK $(date +%H:%M:%S)"
