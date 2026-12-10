#!/bin/zsh
# Llama-3.2-1B prep gate (registration 2 Section 6, Mac; GPU slot, MPS, fp32). VALIDATION data only.
# (1) one BOS at position 0 in every task type; (2) Razor heads re-identified with the fixed 10% fraction (eval_suite
# writes razor_heads_Llama-3.2-1B_ind9.json on its first Razor run) + a 1-doc VAL row; (3) full attention solves VAL
# needle tasks (niah_single + multiturn, seed 1, n 4; EM >= 0.75); (4) 2-step probes of both calibrations (peak memory).
set -e
setopt pipefail
cd "$(dirname "$0")/.."
export AMTR_MODEL=meta-llama/Llama-3.2-1B
echo "== $(date +%H:%M:%S) BOS check"
python3 - <<'EOF'
import sys; sys.path.insert(0, ".")
from transformers import AutoTokenizer
from amtr.tasks import SUITE
from amtr.data import long_docs
tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B"); b = tok.bos_token_id
for t in ["niah_single", "niah_multikey", "niah_multivalue", "vartrack", "cwe", "multiturn", "mtq", "mtq_agnostic"]:
    ids = SUITE[t](tok, 8192, 1000).input_ids.tolist()
    assert ids[0] == b and ids.count(b) == 1, (t, ids[:3], ids.count(b))
d = long_docs(tok, "validation", length=8192, n=1, source="pg19")[0].tolist()
assert d[0] == b and d.count(b) == 1
print("BOS check OK")
EOF
echo "== $(date +%H:%M:%S) Razor heads (10%) + 1-doc VAL row"
python3 -u scripts/eval_suite.py --method razor --razor_frac 0.1 --frac 0.25 --tasks pg19_val --n 1 --n_docs 1 --seed 0 \
  --L 8192 --W 256 --key_W 256 --name llama1b_razor_f25_val1doc
test -f results/eval/razor_heads_Llama-3.2-1B_ind9.json
echo "== $(date +%H:%M:%S) full-attention needle sanity (VAL)"
python3 -u scripts/eval_suite.py --method full --tasks niah_single,multiturn --n 4 --seed 1 --L 8192 --W 256 --key_W 256 \
  --name llama1b_full_valsyn4
python3 - <<'EOF'
import json
t = json.load(open("results/eval/Llama-3.2-1B_llama1b_full_valsyn4.json"))["tasks"]
em = {k: v["mean"]["em"] for k, v in t.items()}
print("full-attention VAL needle EM", em)
assert min(em.values()) >= 0.75, "needle sanity failed"
EOF
for sel in "razor 0.25" "cake 0.10"; do
  set -- ${=sel}
  echo "== $(date +%H:%M:%S) calibration probe $1 @$2"
  python3 -u scripts/v2_step2_joint.py --arm nostate --selector $1 --frac $2 --tag smoke_llama1b_$1 --max_steps_probe 2 \
    --eval_every 1 --razor_heads results/eval/razor_heads_Llama-3.2-1B_ind9.json | tee /tmp/llama1b_probe_$1.log
  grep -qE "nonzero grad [1-9][0-9]*/" /tmp/llama1b_probe_$1.log || { echo "probe $1: no nonzero gradients"; exit 4; }
done
echo "LLAMA1B PREP OK $(date +%H:%M:%S)"
