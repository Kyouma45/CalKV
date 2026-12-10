"""Registration 3 (Gu et al.; reported, no pass/fail): side by side with registration 2 §7's RULER 8K results, as each
method's DROP from its own model's full attention (PLAN 90f55c6), raw scores shown too.
  - Gu et al.: their Qwen3-8B; full attention in their harness (the sanity-gate run, shown only as their model's
    reference row) vs their gate at 25% kept (cache budget 2048 of 8K), their protocol (mask mode, decode-time policy,
    CMP slots inside the budget).
  - Ours: Qwen3-8B-Base, full (ruler8k_n100_full) vs our compressed arms (Razor 25% +- CalKV; CAKE 10% +- CalKV is
    listed with its own budget).
Primary scorer: the official RULER metric of registration 2 §7 for every row; Gu's harness score is listed as well.
Quotes their published 90.14 / 93.86. Reads only committed JSONs.

    python3 scripts/reg3_report.py
"""
import json
import os

R = os.environ.get("AMTR_RESULTS_DIR", "results")
OURS = {"full": "ruler8k_n100_full", "razor_25": "ruler8k_n100_razor", "razor_calkv_25": "ruler8k_n100_razor_calkv",
        "cake_10": "ruler8k_n100_cake", "cake_calkv_10": "ruler8k_n100_cake_calkv"}
o = {k: json.load(open(os.path.join(R, "ruler", f"Qwen3-8B-Base_{v}.json"))) for k, v in OURS.items()}
g = {k: json.load(open(os.path.join(R, "eval", f"gu_ruler8k_{k}.json"))) for k in ("full", "indexmem")}
assert g["full"]["sanity_gate"]["pass"], "the sanity gate did not pass: no comparison"
tasks = sorted(o["full"]["tasks"])
assert sorted(g["full"]["tasks_official_ruler"]) == tasks == sorted(g["indexmem"]["tasks_official_ruler"])


def ours_row(k):
    t = {x: o[k]["tasks"][x]["score"] for x in tasks}
    return {"avg": o[k]["avg"], "tasks": t, "drop_from_own_full": o["full"]["avg"] - o[k]["avg"],
            "task_drop": {x: o["full"]["tasks"][x]["score"] - t[x] for x in tasks},
            "kv_fraction": sum(o[k]["tasks"][x]["kv_fraction"] for x in tasks) / len(tasks)}


gf, gi = g["full"], g["indexmem"]
out = {"status": "REPORTED (registration 3, filed f2v9e; PLAN 90f55c6: drop from each model's own full attention)",
       "published_gu": {"indexmem_8k_75pct": 90.14, "full_kv": 93.86},
       "gu": {"model": "Qwen/Qwen3-8B (post-trained; thinking off)", "protocol": "their RULER preset (mask mode)",
              "repo_commit": gi["run_info"].get("repo_commit"), "gate": gi["run_info"].get("gate_checkpoint"),
              "full_reference_row": {"label": "their harness, full attention (the sanity-gate run)",
                                     "avg_official_ruler": gf["avg_official_ruler"], "avg_their_scorer": gf["avg_their_scorer"],
                                     "tasks": {x: gf["tasks_official_ruler"][x]["score"] for x in tasks}},
              "indexmem_25pct": {"avg_official_ruler": gi["avg_official_ruler"], "avg_their_scorer": gi["avg_their_scorer"],
                                 "tasks": {x: gi["tasks_official_ruler"][x]["score"] for x in tasks},
                                 "drop_from_own_full": gf["avg_official_ruler"] - gi["avg_official_ruler"],
                                 "drop_from_own_full_their_scorer": (gf["avg_their_scorer"] - gi["avg_their_scorer"])
                                 if gf["avg_their_scorer"] is not None and gi["avg_their_scorer"] is not None else None,
                                 "task_drop": {x: gf["tasks_official_ruler"][x]["score"] - gi["tasks_official_ruler"][x]["score"]
                                               for x in tasks}}},
       "ours": {"model": "Qwen/Qwen3-8B-Base", "protocol": "registration 2 §7 (prompt compressed once, real decoding)",
                "full": {"avg": o["full"]["avg"], "tasks": {x: o["full"]["tasks"][x]["score"] for x in tasks}},
                **{k: ours_row(k) for k in OURS if k != "full"}},
       "gu_run_record": {
           "full_reference": {"gpu": gf["run_info"].get("gpu"), "driver": gf["run_info"].get("gpu_driver"),
                              "note": "sanity-gate run, RTX PRO 6000 (hand-off #2 stage 4)"},
           "indexmem": {"gpu": gi["run_info"].get("gpu"), "driver_of_resumed_part": gi["run_info"].get("gpu_driver"),
                        "resume": json.load(open(os.path.join(R, "gu", "indexmem", "resume_info.json")))
                        if os.path.exists(os.path.join(R, "gu", "indexmem", "resume_info.json")) else None,
                        "note": ("H100 NVL. The first run was stopped by the host at 1,148 / 1,300 (credit); "
                                 "scripts/gu/resume_gu.py reused those rows and generated the other 152 (their code "
                                 "unchanged; greedy, one row at a time, so rows are independent). An aborted full rerun "
                                 "reproduced the first 66 rows exactly. The first part ran on a host with driver "
                                 "580.178.04 (setup record), the resumed part on driver 595.91.07.")},
           "scoring_input": "raw answers from each run's progress file (their scorer cleans the saved frame in place)"},
       "differences_to_state": ["model: post-trained Qwen3-8B (theirs) vs Qwen3-8B-Base (ours)",
                                "protocol: their mask-mode RULER preset (policy also active while decoding, CMP slots) vs "
                                "ours (prompt compressed once, exact decoding over the kept cache)",
                                "memory accounting: their budget 2048 entries per KV head incl. 64 CMP slots vs our "
                                "kept fraction incl. compensation token / CalKV statistics",
                                "prompt format: their chat template (thinking off) vs our raw RULER prompt (base model)",
                                "devices: their full-attention reference on an RTX PRO 6000, their method on an H100 NVL "
                                "(user decision: method only on the H100)"]}
os.makedirs(os.path.join(R, "v2"), exist_ok=True)
path = os.path.join(R, "v2", "reg3_gu_report.json")
json.dump(out, open(path, "w"), indent=1)
print(f"Gu et al. (Qwen3-8B): full {gf['avg_official_ruler']:.2f} -> IndexMem 25% {gi['avg_official_ruler']:.2f} "
      f"(drop {out['gu']['indexmem_25pct']['drop_from_own_full']:.2f}; their scorer {gf['avg_their_scorer']} -> {gi['avg_their_scorer']})")
for k in OURS:
    if k != "full":
        r = out["ours"][k]
        print(f"ours {k:15s} full {o['full']['avg']:.2f} -> {r['avg']:.2f} (drop {r['drop_from_own_full']:.2f}, kv {r['kv_fraction']:.3f})")
print("wrote", path)
