"""Registration-2 eval smokes (VALIDATION only: niah_single val seed 1, one example at L 4096; one pg19_val document at
L 8192 for the LoRA key-token path). Checks that the new eval_suite paths (--ns_variant learnedconst / statfree,
--ns_hidden 32, --plugin lora, --plugin less) load and run with finite scores, that the M3a LoRA is really active (B = 0 vs B != 0
differ), and that the LoRA arm keeps no more prompt KV than Razor + CalKV. Smoke parameters are random and deleted after.

    python3 scripts/reg2_smoke_evals.py
"""
import glob
import json
import math
import os
import subprocess
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from transformers import AutoConfig  # noqa: E402

from amtr.data import MODEL_ID  # noqa: E402
from amtr.less import LESSState  # noqa: E402
from amtr.lora import DecodeLoRA  # noqa: E402
from amtr.nostate import NoStateComp  # noqa: E402
from amtr.nostate_variants import LearnedConstComp, StatFreeComp  # noqa: E402

PAR, OUT = os.path.join(ROOT, "results", "phase2", "params"), os.path.join(ROOT, "results", "eval")
MID = MODEL_ID.split("/")[-1]
cfg = AutoConfig.from_pretrained(MODEL_ID)
Lyr, Hq, Hkv, d, D = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.hidden_size
torch.manual_seed(0)


class FakeAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj = nn.Linear(D, Hq * d, bias=False), nn.Linear(D, Hkv * d, bias=False)
        self.v_proj, self.o_proj = nn.Linear(D, Hkv * d, bias=False), nn.Linear(Hq * d, D, bias=False)


def save(tag, make, perturb=0.02):
    for l in range(Lyr):
        m = make()
        if perturb:
            with torch.no_grad():
                for n_, q in m.named_parameters():
                    if n_.startswith("B_") or not n_.startswith("A_"):
                        q.add_(perturb * torch.randn_like(q))
        torch.save(m.state_dict(), os.path.join(PAR, f"smoke_r2e_{tag}_L{l}_B3.pt"))


save("m2b", lambda: LearnedConstComp(Hq, Hkv, d))
save("m3b", lambda: StatFreeComp(Hq, Hkv, d))
save("w32", lambda: NoStateComp(Hq, Hkv, d, hidden=32))
save("lora0", lambda: DecodeLoRA(FakeAttn(), 100), perturb=0)
save("lora1", lambda: DecodeLoRA(FakeAttn(), 100), perturb=0.02)
save("calkv", lambda: NoStateComp(Hq, Hkv, d), perturb=0)
save("less", lambda: LESSState(Hq, Hkv, d))
base = ["--method", "razor", "--razor_frac", "0.1", "--frac", "0.15", "--W", "256", "--key_W", "256"]
syn = ["--tasks", "niah_single", "--seed", "1", "--n", "1", "--L", "4096"]
runs = {"m2b": ["--plugin", "nostate", "--ns_variant", "learnedconst", "--params_tag", "smoke_r2e_m2b"] + syn,
        "m3b": ["--plugin", "nostate", "--ns_variant", "statfree", "--params_tag", "smoke_r2e_m3b"] + syn,
        "w32": ["--plugin", "nostate", "--ns_hidden", "32", "--params_tag", "smoke_r2e_w32"] + syn,
        "calkv": ["--plugin", "nostate", "--params_tag", "smoke_r2e_calkv"] + syn,
        "less": ["--plugin", "less", "--params_tag", "smoke_r2e_less"] + syn,
        "lora0": ["--plugin", "lora", "--params_tag", "smoke_r2e_lora0"] + syn,
        "lora1": ["--plugin", "lora", "--params_tag", "smoke_r2e_lora1"] + syn,
        "lora1_pg19": ["--plugin", "lora", "--params_tag", "smoke_r2e_lora1", "--tasks", "pg19_val", "--seed", "0",
                       "--n", "1", "--n_docs", "1", "--L", "8192"]}
res, ok = {}, True
try:
    for k, a in runs.items():
        subprocess.run([sys.executable, "scripts/eval_suite.py"] + base + a + ["--name", f"smoke_r2e_{k}"], cwd=ROOT,
                       check=True)
        r = json.load(open(os.path.join(OUT, f"{MID}_smoke_r2e_{k}.json")))
        t = next(iter(r["tasks"].values()))
        res[k] = {"row": t["rows"][0], "kv": r.get("kv")}
        vals = [v for v in t["rows"][0].values() if isinstance(v, float)]
        if not all(math.isfinite(v) for v in vals):
            print(f"FAIL {k}: non-finite {t['rows'][0]}")
            ok = False
    for k, v in res.items():
        print(f"{k:11s} {json.dumps(v['row'])[:140]} kv={json.dumps(v['kv'])[:120]}")
    if res["lora0"]["row"]["logp"] == res["lora1"]["row"]["logp"]:
        print("FAIL: LoRA B = 0 and B != 0 give the same logp (adapter inactive)")
        ok = False
    print("LoRA active:", res["lora0"]["row"]["logp"], "vs", res["lora1"]["row"]["logp"])
    kv_l, kv_c = res["lora0"]["kv"], res["calkv"]["kv"]
    print("kv lora0:", kv_l, "\nkv calkv:", kv_c)
    print("kv less:", res["less"]["kv"])
    if not (kv_l["tokens"] <= kv_c["tokens"] and max(kv_c["fraction"], res["less"]["kv"]["fraction"]) <= 0.15 + 1e-6):
        print("FAIL: budget (LoRA must keep <= Razor + CalKV's prompt KV, which must be <= 15%; LESS <= 15%)")
        ok = False
finally:
    for f_ in glob.glob(os.path.join(PAR, "smoke_r2e_*")) + glob.glob(os.path.join(OUT, f"{MID}_smoke_r2e_*.json")):
        os.remove(f_)
sys.exit(0 if ok else 1)
