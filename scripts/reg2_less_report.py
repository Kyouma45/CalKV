"""Registration 2 Idea 2 (i) (OSF b5ewd; reported, no pre-stated reading): LESS (our reimplementation of Dong et al. 2024)
as published (layer-local) vs jointly calibrated (our recipe), equal memory, on Razor @15%. Qwen3-0.6B-Base, VALIDATION:
pg19_val key-token NLL (paired bootstrap over documents, 10k, seed 0) and synthetic EM (seed 1). Razor and CalKV
(`v2nostate_razor15`) are the reference rows (same arguments, CPU fp32).

    python3 scripts/reg2_less_report.py
"""
import json

import numpy as np

E = "results/eval/Qwen3-0.6B-Base_"
PG = {"razor": "tune_razor_razor_frac0.1_pg19val", "calkv": "v2nostate_razor_f15_pg19_val",
      "less_joint": "v2r2_lessjoint_razor_f15_pg19_val", "less_local": "v2r2_lesslocal_razor_f15_pg19_val"}
SYN = {"calkv": "v2nostate_razor_f15_syn", "less_joint": "v2r2_lessjoint_razor_f15_syn",
       "less_local": "v2r2_lesslocal_razor_f15_syn"}
rows = {k: json.load(open(E + v + ".json"))["tasks"]["pg19_val"]["rows"] for k, v in PG.items()}
keep = [i for i in range(len(rows["razor"])) if all(rows[k][i]["nll_key"] is not None for k in rows)]
V = {k: np.array([rows[k][i]["nll_key"] for i in keep]) for k in rows}
idx = np.random.default_rng(0).integers(0, len(keep), (10000, len(keep)))


def ci(x):
    return [float(x.mean()), *np.percentile(x[idx].mean(1), [2.5, 97.5]).tolist()]


out = {"status": "REPORTED (registration 2 Idea 2 (i), OSF b5ewd; VALIDATION; no pre-stated reading)", "files": PG,
       "n_docs": len(keep), "key_nll": {k: float(v.mean()) for k, v in V.items()},
       "gain_over_razor": {k: ci(V["razor"] - V[k]) for k in ("calkv", "less_joint", "less_local")},
       "joint_minus_local": ci(V["less_joint"] - V["less_local"]),
       "less_joint_minus_calkv": ci(V["less_joint"] - V["calkv"]),
       "note": "gain_over_razor: positive = lower (better) NLL than Razor; differences: negative = lower NLL for the first arm"}
syn = {k: json.load(open(E + v + ".json"))["tasks"] for k, v in SYN.items()}
out["em_syn_seed1"] = {t: {k: syn[k][t]["mean"]["em"] for k in syn} for t in syn["calkv"]}
json.dump(out, open("results/v2/reg2_less_report.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_docs", "key_nll", "gain_over_razor", "joint_minus_local", "less_joint_minus_calkv", "em_syn_seed1")}, indent=1))
print("wrote results/v2/reg2_less_report.json")

# ---- Registration 8 (OSF 5hjav): the fresh held-out set (registration 2 §5) for BOTH LESS arms, plus the retrained joint
# arm on VAL; vs layer-local, Razor and CalKV. Paired bootstrap over documents (10k, seed 0). Missing files are listed.
import os  # noqa: E402

H = {"razor": "holdout_razor_f15", "calkv": "holdout_razornostate_f15", "less_local": "holdout_lesslocal_f15",
     "less_joint2": "holdout_lessjoint2_f15"}
r8 = {"status": "REPORTED (registration 8, OSF 5hjav; no pass / fail)", "holdout": {}, "val_joint2": {}, "missing": []}
have = {k: v for k, v in H.items() if os.path.exists(E + v + "_pg19.json") and os.path.exists(E + v + "_syn.json")}
r8["missing"] += [f"holdout:{k}" for k in H if k not in have]
hr = {k: json.load(open(E + v + "_pg19.json"))["tasks"]["pg19_holdout"]["rows"] for k, v in have.items()}
hk = [i for i in range(len(hr["razor"])) if all(hr[k][i]["nll_key"] is not None for k in hr)]
HV = {k: np.array([hr[k][i]["nll_key"] for i in hk]) for k in hr}
hidx = np.random.default_rng(0).integers(0, len(hk), (10000, len(hk)))


def hci(x):
    return [float(x.mean()), *np.percentile(x[hidx].mean(1), [2.5, 97.5]).tolist()]


hs = {k: json.load(open(E + v + "_syn.json"))["tasks"] for k, v in have.items()}
r8["holdout"] = {"n_docs": len(hk), "files": have, "key_nll": {k: float(v.mean()) for k, v in HV.items()},
                 "gain_over_razor": {k: hci(HV["razor"] - HV[k]) for k in HV if k != "razor"},
                 "em_syn_seed9": {t: {k: hs[k][t]["mean"]["em"] for k in hs} for t in hs["razor"]}}
if "less_joint2" in HV:
    r8["holdout"]["joint2_minus_local"] = hci(HV["less_joint2"] - HV["less_local"])
    r8["holdout"]["joint2_minus_calkv"] = hci(HV["less_joint2"] - HV["calkv"])
J2 = "v2r2_lessjoint2_razor_f15"
if os.path.exists(E + J2 + "_pg19_val.json") and os.path.exists(E + J2 + "_syn.json"):
    j2 = json.load(open(E + J2 + "_pg19_val.json"))["tasks"]["pg19_val"]["rows"]
    assert all((j2[i]["nll_key"] is not None) for i in keep)
    v2 = np.array([j2[i]["nll_key"] for i in keep])
    r8["val_joint2"] = {"key_nll": float(v2.mean()), "gain_over_razor": ci(V["razor"] - v2),
                        "joint2_minus_local": ci(v2 - V["less_local"]), "joint2_minus_calkv": ci(v2 - V["calkv"]),
                        "em_syn_seed1": {t: x["mean"]["em"] for t, x in json.load(open(E + J2 + "_syn.json"))["tasks"].items()}}
else:
    r8["missing"].append("val:less_joint2")
r8["note"] = out["note"]
json.dump(r8, open("results/v2/reg8_less_report.json", "w"), indent=1)
print(json.dumps({k: r8[k] for k in ("holdout", "val_joint2", "missing")}, indent=1)[:2500])
print("wrote results/v2/reg8_less_report.json")
