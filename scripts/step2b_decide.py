"""Mechanical Step 2b @35% rule (PLAN, pre-registered 2026-11-27 before any Step 2b number). Writes
results/v2/step2b_decision.json; exit 0 iff 35% should be queued. VALIDATION only."""
import json
import sys

E = "results/eval/Qwen3-0.6B-Base_{}.json"
tuned = json.load(open("results/tuning/razor.json"))
sel = next(c for c in tuned["configs"] if c["config"] == tuned["selected"])
rb_key = json.load(open(E.format("v2s2b_razor_bank_f15_pg19_val")))["tasks"]["pg19_val"]["mean"]["nll_key"]
r_syn = json.load(open(E.format("v2val_razor_f15_syn")))["tasks"]
rb_syn = json.load(open(E.format("v2s2b_razor_bank_f15_syn")))["tasks"]
tasks = ["niah_multikey", "niah_multivalue", "multiturn"]
a = rb_key <= sel["val_key_nll"] + 0.05
b = {t: rb_syn[t]["mean"]["em"] >= r_syn[t]["mean"]["em"] - 0.05 for t in tasks}
out = {"rule": "queue 2b @35% iff (a) Razor+bank val key-NLL <= tuned Razor + 0.05 AND (b) per-task val EM on "
               "niah_multikey, niah_multivalue, multiturn >= tuned Razor - 0.05 (PLAN, pre-registered 2026-11-27)",
       "a": {"razor_bank_key_nll": rb_key, "tuned_razor_key_nll": sel["val_key_nll"], "pass": bool(a)},
       "b": {t: {"razor_bank_em": rb_syn[t]["mean"]["em"], "tuned_razor_em": r_syn[t]["mean"]["em"], "pass": bool(b[t])}
             for t in tasks},
       "all_tasks_em": {t: {"razor_bank": rb_syn[t]["mean"]["em"], "tuned_razor": r_syn[t]["mean"]["em"]} for t in r_syn},
       "queue_35": bool(a and all(b.values()))}
json.dump(out, open("results/v2/step2b_decision.json", "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if out["queue_35"] else 1)
