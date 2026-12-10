"""Registration 6 §4 (OSF w6q72; reported, no pass/fail): same-model comparison with Gu et al. on the post-trained
Qwen3-8B (registration 3's revision, thinking off). Our protocol (whole prompt prefilled exactly, compressed once) on
registration 3's RULER 8K token sequence; official RULER metric. Each arm's drop from THIS model's full attention in our
protocol, side by side with Gu et al.'s drop from registration 3 (results/v2/reg3_gu_report.json), with the remaining
differences stated (protocol incl. what is compressed; memory accounting).

    python3 scripts/reg6_samemodel_report.py
"""
import json
import os

R = os.environ.get("AMTR_RESULTS_DIR", "results")
ARMS = {"full": "q8i_ruler8k_full", "razor_25": "q8i_ruler8k_razor", "razor_calkv_25": "q8i_ruler8k_razor_calkv",
        "kvzip_25": "q8i_ruler8k_kvzip", "kvzip_calkv_25": "q8i_ruler8k_kvzip_calkv"}
d = {k: json.load(open(os.path.join(R, "ruler", f"Qwen3-8B_{v}.json"))) for k, v in ARMS.items()}
tasks = sorted(d["full"]["tasks"])
assert all(sorted(x["tasks"]) == tasks and all(x["tasks"][t]["n"] == 100 for t in tasks) for x in d.values())
assert all(x["config"].get("prompt_format") == "gu" for x in d.values())
gu = json.load(open(os.path.join(R, "v2", "reg3_gu_report.json")))["gu"]
full = d["full"]["avg"]
out = {"status": "REPORTED (registration 6 §4, OSF w6q72)", "model": "Qwen/Qwen3-8B (registration 3 revision), thinking off",
       "protocol": "ours: whole prompt (incl. the question) prefilled exactly, compressed once; registration 3's token sequence",
       "full": {"avg": full, "tasks": {t: d["full"]["tasks"][t]["score"] for t in tasks}},
       "arms": {k: {"avg": d[k]["avg"], "drop_from_full": full - d[k]["avg"],
                    "kv_fraction": sum(d[k]["tasks"][t]["kv_fraction"] for t in tasks) / len(tasks),
                    "tasks": {t: d[k]["tasks"][t]["score"] for t in tasks}} for k in ARMS if k != "full"},
       "gu_reg3": {"full": gu["full_reference_row"]["avg_official_ruler"],
                   "indexmem_25pct": gu["indexmem_25pct"]["avg_official_ruler"],
                   "drop_from_own_full": gu["indexmem_25pct"]["drop_from_own_full"]},
       "differences_to_state": ["protocol: ours compresses the whole prompt once (incl. the question) and decodes exactly over "
                                "the kept cache; theirs (registration 3) compressed the context only, in their mask-mode preset",
                                "memory accounting: their 2048 entries per KV head incl. 64 CMP slots vs our kept fraction "
                                "incl. the compensation token / CalKV statistics",
                                "devices: theirs RTX PRO 6000 (full) / H100 NVL (method); ours as recorded in each JSON"]}
json.dump(out, open(os.path.join(R, "v2", "reg6_samemodel_report.json"), "w"), indent=1)
print(f"post-trained Qwen3-8B, our protocol: full {full:.2f}")
for k, v in out["arms"].items():
    print(f"  {k:15s} {v['avg']:.2f} (drop {v['drop_from_full']:.2f}, kv {v['kv_fraction']:.3f})")
print(f"Gu et al. (registration 3): full {out['gu_reg3']['full']:.2f} -> {out['gu_reg3']['indexmem_25pct']:.2f} "
      f"(drop {out['gu_reg3']['drop_from_own_full']:.2f})")
