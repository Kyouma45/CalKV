"""Registration 3 (Gu et al.), stage 5 on the H100: RESUME the IndexMem run after an interruption (user decision,
2026-12-02: the first H100 run was stopped by the host at 1148/1300 when the credit ran out; deviation, to be disclosed).

Their runner (kvpress/indexmem/evaluation.py @ dbcb3d37) cannot resume: it opens progress_shard0.jsonl with "w" and
loops over every context. This wrapper leaves their repo and run_gu.py untouched. It replaces, at runtime only,
IndexMemEvaluationRunner._run_inference by a copy of theirs that
  - pre-fills predicted_answer for the rows in --resume_from (the saved progress file, {"i": row index, "a": answer}),
    and writes those rows to the new progress file first;
  - runs their pipeline only on the remaining rows, exactly as their loop does.
Everything else (dataset, config, scoring, outputs) is run_gu.py --mode indexmem unchanged. Valid because their RULER
preset decodes greedily (do_sample false, 1 rollout) with decode_batch 1 in mask mode: each row is generated alone from
its own context, so a skipped row's answer does not depend on the others. The wrapper asserts that setting.
Writes <out>/indexmem/resume_info.json (source sha256, rows reused / generated).

    python3 scripts/gu/resume_gu.py --resume_from prev/progress_shard0.jsonl -- \
        --mode indexmem --repo ~/IndexMem --data ~/gu_data --out results/gu
"""
from __future__ import annotations

import hashlib
import json
import os
import runpy
import sys

RUN_GU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_gu.py")


def load_prev(path):
    """Saved progress rows {index: answer}; a torn last line (process killed mid-write) is dropped."""
    prev, lines = {}, open(path, encoding="utf-8").read().splitlines()
    for k, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if k == len(lines) - 1:
                break
            raise
        assert int(row["i"]) not in prev, f"duplicate row {row['i']} in {path}"
        prev[int(row["i"])] = row["a"]
    return prev


def make_run_inference(ime, prev, stats):
    """Their _run_inference (dbcb3d37 lines 171-208), with the rows in `prev` filled in instead of generated."""
    torch, tqdm = ime.torch, ime.tqdm

    @torch.inference_mode()
    def _run_inference(self, results_dir):
        cfg = self.config
        assert not cfg.do_sample and cfg.rollouts == 1, "resume is only valid for greedy, single-rollout decoding"
        self.df = ime.expand_rollouts(self.df, cfg.rollouts)
        self.df["predicted_answer"] = None
        self.pipeline.sampling = (
            {
                "temperature": cfg.temperature,
                "top_p": cfg.top_p,
                "top_k": cfg.top_k,
            }
            if cfg.do_sample
            else None
        )
        missing = set(prev) - set(self.df.index)
        assert not missing, f"{len(missing)} saved rows are not in this dataset (e.g. {sorted(missing)[:5]})"
        groups = self.df.groupby("context")
        chunk_size = cfg.decode_batch if cfg.inference_mode == "evict" else 1
        assert chunk_size == 1, "resume is only valid when rows are generated one at a time"
        progress_path = results_dir / f"progress_shard{cfg.shard_index}.jsonl"
        with progress_path.open("w", buffering=1) as progress:
            for index, answer in prev.items():
                self.df.loc[index, "predicted_answer"] = answer
                progress.write(ime.json.dumps({"i": int(index), "a": answer}) + "\n")
            stats["reused"] = len(prev)
            for context, group in tqdm(groups, total=len(groups), desc="IndexMem"):
                max_tokens = cfg.max_new_tokens or int(group["max_new_tokens"].iloc[0])
                prefix = group["answer_prefix"].iloc[0]
                rollouts = group.groupby("rollout") if "rollout" in group else [(0, group)]
                for rollout, rows in rollouts:
                    if cfg.do_sample:
                        torch.manual_seed(cfg.seed + 1000 * int(rollout))
                    rows = rows[~rows.index.isin(list(prev))]
                    for start in range(0, len(rows), chunk_size):
                        part = rows.iloc[start : start + chunk_size]
                        answers = self.pipeline(
                            context,
                            questions=part["question"].tolist(),
                            answer_prefix=prefix,
                            max_new_tokens=max_tokens,
                            max_context_length=cfg.max_context_length,
                            enable_thinking=cfg.enable_thinking,
                        )["answers"]
                        self.df.loc[part.index, "predicted_answer"] = answers
                        for index, answer in zip(part.index, answers):
                            progress.write(ime.json.dumps({"i": int(index), "a": answer}) + "\n")
                        stats["generated"] = stats.get("generated", 0) + len(part)
        assert self.df["predicted_answer"].notna().all(), "rows left without an answer"

    return _run_inference


def main(argv):
    assert "--resume_from" in argv and "--" in argv, __doc__
    src = os.path.abspath(os.path.expanduser(argv[argv.index("--resume_from") + 1]))
    run_args = argv[argv.index("--") + 1:]
    a = dict(zip(run_args[::2], run_args[1::2]))
    assert a.get("--mode") == "indexmem", "resume is for --mode indexmem only"
    prev = load_prev(src)
    with open(src, "rb") as f:
        src_sha = hashlib.sha256(f.read()).hexdigest()
    print(f"resume: {len(prev)} saved rows from {src} (sha256 {src_sha})", flush=True)

    # the same import path run_gu.py sets up, so it gets this (patched) module object from sys.modules
    repo = os.path.abspath(os.path.expanduser(a["--repo"]))
    sys.path[:0] = [repo, os.path.join(repo, "evaluation")]
    cwd = os.getcwd()
    os.chdir(repo)
    from kvpress.indexmem import evaluation as ime
    os.chdir(cwd)
    stats = {}
    ime.IndexMemEvaluationRunner._run_inference = make_run_inference(ime, prev, stats)

    out = os.path.join(os.path.abspath(os.path.expanduser(a["--out"])), "indexmem")  # before run_gu.py chdirs
    sys.argv = [RUN_GU] + run_args
    runpy.run_path(RUN_GU, run_name="__main__")

    info = {"resumed_from": src, "resumed_from_sha256": src_sha, "rows_reused": stats.get("reused", 0),
            "rows_generated": stats.get("generated", 0),
            "why": "first H100 run stopped by the host at 1148/1300 (credit ran out); user decision 2026-12-02"}
    json.dump(info, open(os.path.join(out, "resume_info.json"), "w"), indent=1)
    print(f"resume: reused {info['rows_reused']}, generated {info['rows_generated']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
