"""RazorAttention's protected heads for a new model with the fixed 10% rule (--razor_frac 0.1: induction 9% + echo 1% of
query heads; a KV group is protected if any member is), exactly as eval_suite.py computes them when the file is missing.
Writes <AMTR_RESULTS_DIR>/eval/razor_heads_<model>_ind9.json. Registration 6 §4 (post-trained Qwen3-8B) and §6 (14B).

    AMTR_MODEL=Qwen/Qwen3-14B-Base python3 scripts/razor_heads.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.competitors import razor_retrieval_heads  # noqa: E402
from amtr.data import MODEL_ID, load_model  # noqa: E402
from amtr.patching import AttentionPatcher  # noqa: E402

RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
hp = os.path.join(RES, "eval", f"razor_heads_{MODEL_ID.split('/')[-1]}_ind9.json")
if os.path.exists(hp) and "induction" in json.load(open(hp)):
    print("exists:", hp)
    sys.exit(0)
model, tok = load_model()
prot, sc = razor_retrieval_heads(model, AttentionPatcher(model), len(tok), frac_induction=0.09, frac_echo=0.01,
                                 return_scores=True)
os.makedirs(os.path.dirname(hp), exist_ok=True)
json.dump({"protected": prot.int().tolist(), "frac_induction": 0.09, "frac_echo": 0.01, "R": 2500, "copies": 4,
           "induction": sc["induction"].tolist(), "echo": sc["echo"].tolist(),
           "by_induction": sc["by_induction"].int().tolist(), "model": MODEL_ID,
           "revision": os.environ.get("AMTR_MODEL_REVISION")}, open(hp, "w"))
print(f"wrote {hp}: protected KV-head fraction {float(prot.float().mean()):.4f}")
