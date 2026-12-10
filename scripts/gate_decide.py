"""H1(a) gate decision: applies the pre-registered procedure in docs/PLAN.md mechanically and writes a DRAFT
results/gate_decision.json (decision confirmed by amtr-9b before it is committed).

Inputs (results/eval/, all from the same device and the same n = 20 examples per task):
  <model>_gate_full_L8192.json, <model>_gate_drop_x{0,65,129,193,257,385}_L8192.json,
  <model>_gate_fold_<variant>_L8192.json for variant in B3, B5_M2, B5.
Procedure:
  1. Deciding tasks: full-attention EM ≥ 0.8 AND plain drop (x0) clearly below full (paired bootstrap lower 95% bound
     of full − drop > 0). LongPPL key-token NLL always decides. VT / CWE are secondary.
  2. For each bank variant and storage precision (fp32 / bf16 cost), compare fold vs drop with exactly its own extra
     tokens. Gains are oriented so higher = better for the bank (EM: fold − drop; key-NLL: drop − fold).
  3. Pass for that variant if (EM-gain lower bound > 0 AND key-gain point ≥ −0.01) OR (key-gain lower bound > 0 AND
     EM-gain point ≥ −0.05). Bootstrap: 10k resamples, examples / documents as the unit, stratified by task.
  4. Gate passes at layer granularity if ANY variant passes; otherwise "kill_layer" (the KV-head fallback is a separate run).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "eval")
DECIDING_CANDIDATES = ["niah_single", "niah_multikey", "niah_multivalue", "multiturn"]
OWN_COST = {"B3": (129, 65), "B5_M2": (257, 129), "B5": (385, 193)}  # fp32 / bf16 bank, KV-token equivalents
RNG = np.random.default_rng(0)
B = 10_000


def load(name):
    path = os.path.join(EV, f"{MODEL}_{name}.json")
    return json.load(open(path)), os.path.relpath(path, ROOT)


def em_rows(res, task):
    return np.array([r["em"] for r in res["tasks"][task]["rows"]], dtype=float)


KEY_TASK = "pg19"


def key_rows(res, field="nll_key"):
    return np.array([r[field] if r[field] is not None else np.nan for r in res["tasks"][KEY_TASK]["rows"]])


def boot_diff_em(a: dict, b: dict, tasks):
    """Deciding-task average of per-task mean EM, (a − b), with a stratified paired bootstrap over examples."""
    point = np.mean([a[t].mean() - b[t].mean() for t in tasks])
    sims = np.zeros(B)
    for t in tasks:
        d = a[t] - b[t]
        idx = RNG.integers(0, len(d), (B, len(d)))
        sims += d[idx].mean(1)
    sims /= len(tasks)
    return float(point), [float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))]


def boot_diff(d: np.ndarray):
    d = d[~np.isnan(d)]
    idx = RNG.integers(0, len(d), (B, len(d)))
    sims = d[idx].mean(1)
    return float(d.mean()), [float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))]


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-0.6B-Base")
    ap.add_argument("--L", type=int, default=8192)
    ap.add_argument("--single", default="", help="FOLD_RUN_NAME:EXTRA, e.g. f1_fold_B3joint_bf16_L8192:65. Applies the "
                    "pre-registered procedure to exactly one deciding configuration (Phase 2b) and writes --out")
    ap.add_argument("--out", default="")
    ap.add_argument("--full", default="", help="override the full-attention run name (per-regime ceilings)")
    ap.add_argument("--drop_prefix", default="gate_drop_x", help="drop comparator name prefix (per regime)")
    ap.add_argument("--key_task", default="pg19", help="NLL task for key-token metrics (e.g. ood_wiki: secondary OOD check)")
    ap.add_argument("--drop_name", default="", help="explicit drop run name (OOD runs)")
    args = ap.parse_args()
    MODEL = args.model
    global KEY_TASK
    KEY_TASK = args.key_task
    if args.key_task != "pg19":
        return ood(args)
    if args.single:
        return single(args)
    full, p_full = load(f"gate_full_L{args.L}")
    drop0, p_drop0 = load(f"gate_drop_x0_L{args.L}")
    out = {"status": "DRAFT (needs amtr-9b confirmation)", "procedure": "docs/PLAN.md Phase 0, pre-registered 2026-11-24",
           "splits": {"key_nll": "PG-19 test books 50-99", "synthetic": "fixed seeds 0-19 (WikiText filler)",
                      "selection": "PG-19 validation books 0-49 (none used here)"},
           "sources": {"full": p_full, "drop_x0": p_drop0}, "tasks": {}, "variants": {}}

    # 1. ceilings, floors, deciding tasks
    deciding = []
    for t in list(full["tasks"]):
        if t == "pg19":
            continue
        f, d = em_rows(full, t), em_rows(drop0, t)
        pt, ci = boot_diff(f - d)
        dec = t in DECIDING_CANDIDATES and f.mean() >= 0.8 and ci[0] > 0
        out["tasks"][t] = {"full_em": float(f.mean()), "drop_x0_em": float(d.mean()), "full_minus_drop": pt, "ci95": ci,
                           "deciding": bool(dec), "full_logp": full["tasks"][t]["mean"].get("logp")}
        deciding += [t] if dec else []
    kf, kd = key_rows(full), key_rows(drop0)
    out["tasks"]["pg19_key_nll"] = {"full": float(np.nanmean(kf)), "drop_x0": float(np.nanmean(kd)), "deciding": True}
    out["deciding_tasks"] = deciding + ["pg19_key_nll"]

    # 2-3. variants at own cost
    any_pass = False
    for v, costs in OWN_COST.items():
        try:
            fold, p_fold = load(f"gate_fold_{v}_L{args.L}")
        except FileNotFoundError:
            out["variants"][v] = {"missing": True}
            continue
        for prec, extra in zip(("fp32", "bf16"), costs):
            try:
                drop, p_drop = load(f"gate_drop_x{extra}_L{args.L}")
            except FileNotFoundError:
                out["variants"][f"{v}_{prec}"] = {"missing_drop": extra}
                continue
            row = {"fold": p_fold, "drop": p_drop, "extra_tokens": extra}
            if deciding:
                em_pt, em_ci = boot_diff_em({t: em_rows(fold, t) for t in deciding}, {t: em_rows(drop, t) for t in deciding}, deciding)
            else:
                em_pt, em_ci = None, None
            key_pt, key_ci = boot_diff(key_rows(drop) - key_rows(fold))  # positive = fold better
            em_win = em_ci is not None and em_ci[0] > 0
            key_win = key_ci[0] > 0
            em_ok = em_pt is None or em_pt >= -0.05
            key_ok = key_pt >= -0.01
            passed = (em_win and key_ok) or (key_win and em_ok)
            row.update({"em_gain": em_pt, "em_ci95": em_ci, "key_nll_gain": key_pt, "key_ci95": key_ci,
                        "em_inconclusive": em_ci is not None and em_ci[0] <= 0 <= em_ci[1], "pass": bool(passed)})
            out["variants"][f"{v}_{prec}"] = row
            any_pass |= passed
    # KV-head fallback (pre-registered): fold only heads with validation r_own > 0, drop the rest at the same extra
    any_pass_heads = False
    for v, costs in OWN_COST.items():
        for prec, extra in zip(("fp32", "bf16"), costs):
            try:
                fold, p_fold = load(f"gate_heads_fold_{v}_{prec}_L{args.L}")
                drop, p_drop = load(f"gate_drop_x{extra}_L{args.L}")
            except FileNotFoundError:
                continue
            row = {"fold": p_fold, "drop": p_drop, "extra_tokens": extra}
            em_pt, em_ci = boot_diff_em({t: em_rows(fold, t) for t in deciding}, {t: em_rows(drop, t) for t in deciding}, deciding) if deciding else (None, None)
            key_pt, key_ci = boot_diff(key_rows(drop) - key_rows(fold))
            passed = ((em_ci is not None and em_ci[0] > 0) and key_pt >= -0.01) or (key_ci[0] > 0 and (em_pt is None or em_pt >= -0.05))
            row.update({"em_gain": em_pt, "em_ci95": em_ci, "key_nll_gain": key_pt, "key_ci95": key_ci, "pass": bool(passed),
                        "kv": fold.get("kv")})
            out["variants"][f"heads_{v}_{prec}"] = row
            any_pass_heads |= passed
    # only the validation-selected (variant, precision) decides (pre-registered option a); the rest are secondary
    sel_path = os.path.join(EV, "fallback_selection.json")
    if os.path.exists(sel_path):
        sel = json.load(open(sel_path))
        out["fallback_selection"] = {"selected": sel["selected"], "rule": sel["rule"], "fixed_at": sel["fixed_at"]}
        key = f"heads_{sel['selected']}"
        out["decision_kv_head_granularity"] = ("not run" if key not in out["variants"]
                                               else ("pass" if out["variants"][key]["pass"] else "kill"))
        for k in out["variants"]:
            if k.startswith("heads_"):
                out["variants"][k]["role"] = "DECIDING" if k == key else "secondary"
    else:
        out["decision_kv_head_granularity"] = "no selection file (fallback not pre-registered)"
    out["notes"] = [
        "Which tasks decide follows mechanically from the pre-registered ceiling/floor rule (full EM >= 0.8 AND plain drop "
        "clearly below full). With six of 28 layers compressed, retrieval in Qwen3-0.6B is redundant across layers: NIAH "
        "single / multi-key stay at EM 1.00 under plain drop, multi-value 0.80 -> 0.75, multi-turn 0.99 -> 0.91; VT drops "
        "0.40 -> 0.11 but its full-attention ceiling is < 0.8 (secondary by rule). Key-token NLL moves 0.70 -> 1.85 nats. "
        "The gate is therefore decided mainly by LongPPL key-token NLL (always deciding), possibly plus multi-turn. This was "
        "flagged before any fold result existed (message to amtr-9b, 2026-11-24) and is not a change of procedure.",
    ]
    out["decision_layer_granularity"] = "pass" if any_pass else "kill_layer (run the KV-head fallback before any kill)"
    path = os.path.join(ROOT, "results", "gate_decision_draft.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("deciding_tasks", "decision_layer_granularity")}, indent=1))
    for k, r in out["variants"].items():
        if "pass" in r:
            print(f"  {k:10s} EM gain {r['em_gain']} CI {r['em_ci95']} | key-NLL gain {r['key_nll_gain']:+.4f} CI {r['key_ci95']} -> {'PASS' if r['pass'] else 'fail'}")
    print("wrote", os.path.relpath(path, ROOT))


def ood(args):
    """Secondary OOD check (pre-registered): key / overall / far NLL gains of fold vs equal-byte drop on an OOD corpus,
    paired document-level bootstrap. Not deciding."""
    fold_name, _ = args.single.rsplit(":", 1)
    fold, p_fold = load(fold_name)
    drop, p_drop = load(args.drop_name)
    nk = lambda r: [row.get("n_key") for row in r["tasks"][KEY_TASK]["rows"]]  # noqa: E731
    assert nk(fold) == nk(drop), "fold and drop are scored on different key-token sets (check --key_W)"
    out = {"config": vars(args), "sources": {"fold": p_fold, "drop": p_drop}, "role": "secondary (not deciding)",
           "n_docs": int(len(key_rows(fold)))}
    for field in ("nll_key", "nll", "nll_far"):
        pt, ci = boot_diff(key_rows(drop, field) - key_rows(fold, field))
        out[f"{field}_gain"] = pt
        out[f"{field}_ci95"] = ci
        out[f"{field}_fold"] = float(np.nanmean(key_rows(fold, field)))
        out[f"{field}_drop"] = float(np.nanmean(key_rows(drop, field)))
    path = os.path.join(ROOT, args.out)
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k.endswith(("_gain", "_ci95", "_fold", "_drop")) or k == "n_docs"}, indent=1))
    print("wrote", os.path.relpath(path, ROOT))


def single(args):
    """One deciding configuration: deciding tasks from this regime's full / plain-drop runs, comparator = drop with
    exactly the configuration's extra tokens, same bootstrap and non-inferiority rule as Phase 0."""
    fold_name, extra = args.single.rsplit(":", 1)
    full, p_full = load(args.full or f"gate_full_L{args.L}")
    drop0, p_drop0 = load(f"{args.drop_prefix}0_L{args.L}")
    drop, p_drop = load(f"{args.drop_prefix}{extra}_L{args.L}")
    fold, p_fold = load(fold_name)
    nk = lambda r: [row.get("n_key") for row in r["tasks"][KEY_TASK]["rows"]]  # noqa: E731
    assert nk(fold) == nk(drop), ("fold and drop are scored on different key-token sets (check --key_W: it must equal "
                                  "the drop comparator's W)")
    deciding = []
    tasks = {}
    for t in full["tasks"]:
        if t.startswith("pg19"):
            continue
        f, d = em_rows(full, t), em_rows(drop0, t)
        pt, ci = boot_diff(f - d)
        dec = t in DECIDING_CANDIDATES and f.mean() >= 0.8 and ci[0] > 0
        tasks[t] = {"full_em": float(f.mean()), "drop_x0_em": float(d.mean()), "ci95": ci, "deciding": bool(dec)}
        deciding += [t] if dec else []
    em_pt, em_ci = (boot_diff_em({t: em_rows(fold, t) for t in deciding}, {t: em_rows(drop, t) for t in deciding}, deciding)
                    if deciding else (None, None))
    key_pt, key_ci = boot_diff(key_rows(drop) - key_rows(fold))
    passed = ((em_ci is not None and em_ci[0] > 0) and key_pt >= -0.01) or (key_ci[0] > 0 and (em_pt is None or em_pt >= -0.05))
    out = {"config": vars(args), "sources": {"full": p_full, "drop_x0": p_drop0, "drop": p_drop, "fold": p_fold},
           "tasks": tasks, "deciding_tasks": deciding + ["pg19_key_nll"], "em_gain": em_pt, "em_ci95": em_ci,
           "key_nll_gain": key_pt, "key_ci95": key_ci, "decision": "pass" if passed else "fail",
           "procedure": "docs/PLAN.md Phase 0 rules, applied per Phase 2b (single val-selected deciding configuration)"}
    path = os.path.join(ROOT, args.out or f"results/decision_{fold_name}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("deciding_tasks", "em_gain", "em_ci95", "key_nll_gain", "key_ci95", "decision")}, indent=1))
    print("wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    sys.exit(main())
