"""Registration 5 §4 (filed zcb89; reported): CalKV + LoRA (r41) stacked at 8B Razor 25%, VAL then TEST, plus M3a LoRA
alone on TEST. Key-token NLL contrasts stacked - CalKV and stacked - LoRA (paired bootstrap over documents, 10k, seed 0;
negative = the stack is better), each arm's gain over Razor, and EM on the deciding tasks (decision_8b_pilot_f25) for
all arms. Checks first: the key-token pass on A reproduces 8b_razor_f25, and every arm scores the same key tokens.

    python3 scripts/reg5_stack_report.py
"""
import json

import numpy as np

E = "results/eval/Qwen3-8B-Base_"
DEC = json.load(open("results/v2/decision_8b_pilot_f25.json"))["deciding_tasks"]
EM_TASKS = [t for t in DEC if t != "pg19_key_nll"]
SYN = ["niah_single", "niah_multikey", "niah_multivalue", "vartrack", "cwe", "multiturn"]
SPLITS = {
    "VAL": ("pg19_val", {"razor": "8b_razor_f25_val_pg19_val", "calkv": "statsctl_razor25_8b_own_pg19_val",
                         "lora": "8b_m3a_lora25_val_pg19_val", "stacked": "8b_calkvlora25_val_pg19_val"}),
    "TEST": ("pg19", {"razor": "8b_razor_f25", "calkv": "8b_calkv_f25", "lora": "8b_lora_f25",
                      "stacked": "8b_calkvlora_f25"})}


def tasks(name):
    return json.load(open(E + name + ".json"))["tasks"]


def ci(x, idx):
    return [float(x.mean()), *np.percentile(x[idx].mean(1), [2.5, 97.5]).tolist()]


kp, rz = tasks("8b_razor_f25_keytokpass")["pg19"]["rows"], tasks("8b_razor_f25")["pg19"]["rows"]
out = {"status": "REPORTED (registration 5 §4, filed zcb89; 8B Razor 25%)", "deciding_tasks": DEC,
       "check_keytokpass_vs_8b_razor_f25": {
           "max_abs_dkey": max(abs(a["nll_key"] - b["nll_key"]) for a, b in zip(kp, rz)
                               if a["nll_key"] is not None and b["nll_key"] is not None),
           "n_key_identical": [a["n_key"] for a in kp] == [b["n_key"] for b in rz]},
       "curve": json.load(open("results/phase2/joint_8b_calkvlora25_B3.ckpt.json"))["curve"]}
for split, (task, arms) in SPLITS.items():
    rows = {a: tasks(n)[task]["rows"] for a, n in arms.items()}
    nk = {a: [r["n_key"] for r in rows[a]] for a in rows}
    keep = [i for i in range(len(rows["razor"])) if all(rows[a][i]["nll_key"] is not None for a in rows)]
    V = {a: np.array([rows[a][i]["nll_key"] for i in keep]) for a in rows}
    idx = np.random.default_rng(0).integers(0, len(keep), (10000, len(keep)))
    s = {"files": arms, "task": task, "n_docs": len(keep),
         "n_key_identical_across_arms": all(nk[a] == nk["razor"] for a in nk),
         "key_nll": {a: float(V[a].mean()) for a in V},
         "gain_over_razor": {a: ci(V["razor"] - V[a], idx) for a in ("calkv", "lora", "stacked")},
         "stacked_minus_calkv": ci(V["stacked"] - V["calkv"], idx),
         "stacked_minus_lora": ci(V["stacked"] - V["lora"], idx),
         "lora_minus_calkv": ci(V["lora"] - V["calkv"], idx)}
    gc, gl = V["razor"] - V["calkv"], V["razor"] - V["lora"]  # registration 2's M3a reading (ratio of means)
    share = float(gl.mean() / gc.mean())
    s["m3a_lora_share_of_calkv_gain"] = [share, *np.percentile(gl[idx].mean(1) / gc[idx].mean(1), [2.5, 97.5]).tolist()]
    s["m3a_reading"] = ("B (distribution-shift repair)" if share >= 0.75 else
                        "A (discarded content matters)" if share <= 0.25 else "mixed")
    if split == "TEST":
        T = {a: tasks(n) for a, n in arms.items()}
        s["em"] = {t: {a: T[a][t]["mean"]["em"] for a in T} for t in SYN}
        s["em_deciding_mean"] = {a: float(np.mean([T[a][t]["mean"]["em"] for t in EM_TASKS])) for a in T}
    else:
        T = {a: tasks(n) for a, n in (("razor", "8b_razor_f25_val_syn"), ("lora", "8b_m3a_lora25_val_syn"),
                                      ("stacked", "8b_calkvlora25_val_syn"))}
        s["em_syn_seed1"] = {t: {a: T[a][t]["mean"]["em"] for a in T} for t in SYN}
    out[split] = s
json.dump(out, open("results/v2/reg5_stack_8b_report.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "curve"}, indent=1))
print("wrote results/v2/reg5_stack_8b_report.json")
