"""Registration 2 mechanism controls at 0.6B (VALIDATION, reported): share of CalKV's key-token NLL gain over RazorAttention
@15% that a control keeps, with a paired bootstrap over documents (10k, seed 0, ratio of means), and the pre-stated reading
(>= 75% kept: B, distribution-shift repair; <= 25%: A, the discarded content matters; otherwise mixed).

    python3 scripts/reg2_control_report.py --variant m2b    # -> results/v2/reg2_m2b_report.json
    python3 scripts/reg2_control_report.py --variant m3b
    python3 scripts/reg2_control_report.py --variant m3a    # field lora_share_of_calkv_gain (as the 8B report)
    python3 scripts/reg2_control_report.py --variant w32    # contribution width 32
    python3 scripts/reg2_control_report.py --variant shuf   # trained with shuffled statistics: own and shuffled eval
"""
import argparse
import json

import numpy as np

E = "results/eval/Qwen3-0.6B-Base_"
VAL = {"m2b": "v2r2_m2b_razor_f15", "m3b": "v2r2_m3b_razor_f15", "m3a": "v2r2_m3a_razor_f15", "w32": "v2r2_w32_razor_f15"}
SYN = ["niah_single", "niah_multikey", "niah_multivalue", "vartrack", "cwe", "multiturn"]
ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=list(VAL) + ["shuf"])
args = ap.parse_args()


def rows(name, task):
    return json.load(open(E + name + ".json"))["tasks"][task]["rows"]


def reading(share):
    return "B (distribution-shift repair)" if share >= 0.75 else ("A (discarded content matters)" if share <= 0.25 else "mixed")


razor = rows("tune_razor_razor_frac0.1_pg19val", "pg19_val")
calkv = rows("v2nostate_razor_f15_pg19_val", "pg19_val")
if args.variant == "shuf":
    variants = {"shuf_trained_own": rows("statsctl_razor15_own_pg19_val_shuftrained", "pg19_val"),
                "shuf_trained_shuffled": rows("statsctl_razor15_shuffle_pg19_val_shuftrained", "pg19_val")}
else:
    variants = {args.variant: rows(VAL[args.variant] + "_pg19_val", "pg19_val")}
keep = [i for i in range(len(razor)) if all(x[i]["nll_key"] is not None for x in [razor, calkv] + list(variants.values()))]
R = np.array([razor[i]["nll_key"] for i in keep])
C = np.array([calkv[i]["nll_key"] for i in keep])
rng = np.random.default_rng(0)
idx = rng.integers(0, len(keep), (10000, len(keep)))
gc = R - C
out = {"status": f"REPORTED (registration 2, 0.6B {args.variant}, VALIDATION, Razor @15%)", "n_docs": len(keep),
       "razor_rows": "tune_razor_razor_frac0.1_pg19val", "calkv_rows": "v2nostate_razor_f15_pg19_val",
       "calkv_gain": [float(gc.mean()), *np.percentile(gc[idx].mean(1), [2.5, 97.5]).tolist()], "variants": {}}
for name, vr in variants.items():
    V = np.array([vr[i]["nll_key"] for i in keep])
    gv = R - V
    share = float(gv.mean() / gc.mean())
    sb = gv[idx].mean(1) / gc[idx].mean(1)
    d = V - C  # variant minus CalKV (positive = CalKV better)
    out["variants"][name] = {"key_nll": {"razor": float(R.mean()), "calkv": float(C.mean()), "variant": float(V.mean())},
                             "gain": [float(gv.mean()), *np.percentile(gv[idx].mean(1), [2.5, 97.5]).tolist()],
                             "share_of_calkv_gain": [share, *np.percentile(sb, [2.5, 97.5]).tolist()],
                             "variant_minus_calkv": [float(d.mean()), *np.percentile(d[idx].mean(1), [2.5, 97.5]).tolist()],
                             "reading": reading(share)}
if args.variant != "shuf":
    v = out["variants"][args.variant]
    out.update({"key_nll": v["key_nll"], "reading": v["reading"]})
    out["lora_share_of_calkv_gain" if args.variant == "m3a" else "share_of_calkv_gain"] = v["share_of_calkv_gain"]
    try:
        syn = json.load(open(E + VAL[args.variant] + "_syn.json"))["tasks"]
        rz = json.load(open(E + "v2val_razor_f15_syn.json"))["tasks"]
        ck = json.load(open(E + "v2nostate_razor_f15_syn.json"))["tasks"]
        out["em"] = {t: {"razor": rz[t]["mean"]["em"], "calkv": ck[t]["mean"]["em"], "variant": syn[t]["mean"]["em"]} for t in SYN}
    except FileNotFoundError as e:
        out["em"] = f"missing ({e.filename})"
path = f"results/v2/reg2_{args.variant}_report.json"
json.dump(out, open(path, "w"), indent=1)
print(json.dumps({k: out[k] for k in out if k in ("n_docs", "calkv_gain", "share_of_calkv_gain", "lora_share_of_calkv_gain", "reading")}, indent=1))
for n, v in out["variants"].items():
    print(n, "share %.3f [%.3f, %.3f]" % tuple(v["share_of_calkv_gain"]), "| variant − CalKV %+.4f [%.4f, %.4f]" % tuple(v["variant_minus_calkv"]), "|", v["reading"])
print("wrote", path)
