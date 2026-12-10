"""Registration 3 (Gu et al.; PLAN 3a6ef29 / 90f55c6): run THEIR harness, unmodified, on OUR converted RULER 8K data.
Runs in their environment (torch 2.8.0 cu128, transformers 4.57.3; their repo installed with `.[indexmem,eval]`).

  --mode full      KVPress's Full-KV reference (evaluation/evaluate.py, press_name no_press, compression 0), their
                   Qwen3-8B, same preprocessing (chat template, thinking off) and greedy decoding: the sanity-gate run
                   (must land within 93.86 +- 1.5 on THEIR scorer's 13-task average; checked by score_gu.py --gate).
  --mode indexmem  their released gate (marcusguhao/IndexMem-Qwen3-8B, indexmem.pt) with configs/evaluation/ruler.yaml
                   unchanged (mask mode, budget 2048 = 25% of 8K, 4 sinks, window 128, 64 CMP slots, mass head budget,
                   floor 512, thinking off, greedy, seed 42).

The only intervention is the dataset location: DATASET_REGISTRY["ruler"] (the Hub id "simonjegou/ruler") is pointed at
the local directory written by convert_ruler.py, in both module objects that hold the registry (evaluate.py imports it
as `evaluate_registry`, the IndexMem evaluation as `evaluation.evaluate_registry`). Outputs: their predictions.csv /
metrics.json, plus predictions.parquet (row index kept) and run_info.json (repo commit, gate sha256 + Hub revision, model
revision, versions, GPU, the exact config, prompt formatting, max_new_tokens per task).

    python3 scripts/gu/run_gu.py --mode full --repo ~/IndexMem --data ~/gu_data --out ~/amtr/results/gu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
from dataclasses import asdict

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["full", "indexmem"])
ap.add_argument("--repo", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
REPO, DATA = os.path.abspath(os.path.expanduser(args.repo)), os.path.abspath(os.path.expanduser(args.data))
OUT = os.path.join(os.path.abspath(os.path.expanduser(args.out)), args.mode)
os.makedirs(OUT, exist_ok=True)
sys.path[:0] = [REPO, os.path.join(REPO, "evaluation")]
os.chdir(REPO)

import torch  # noqa: E402
import transformers  # noqa: E402
import yaml  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gpu_info():
    drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    return {"gpu": torch.cuda.get_device_name(0), "gpu_driver": drv, "cuda_runtime": torch.version.cuda,
            "torch": torch.__version__, "transformers": transformers.__version__}


info = {"mode": args.mode, "repo": "github.com/Chooovy/IndexMem",
        "repo_commit": subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "data_dir": DATA, "data_manifest_sha256": sha256(os.path.join(DATA, "8192", "test.parquet")), **gpu_info()}
for pkg in ("triton", "flash_attn", "datasets", "kvpress"):
    try:
        info[pkg] = __import__(pkg).__version__
    except Exception as e:  # noqa: BLE001
        info[pkg] = f"not importable ({type(e).__name__})"

if args.mode == "full":
    import importlib.util
    spec = importlib.util.spec_from_file_location("kvpress_evaluate", os.path.join(REPO, "evaluation", "evaluate.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    import evaluate_registry
    evaluate_registry.DATASET_REGISTRY["ruler"] = DATA
    assert ev.DATASET_REGISTRY["ruler"] == DATA
    cfg = asdict(ev.EvaluationConfig())
    cfg.update(ev._load_yaml_config(os.path.join(REPO, "evaluation", "evaluate_config.yaml")))  # their defaults
    cfg.update({"dataset": "ruler", "data_dir": "8192", "model": "Qwen/Qwen3-8B", "press_name": "no_press",
                "compression_ratio": 0.0, "enable_thinking": False, "attn_implementation": "sdpa", "device": "cuda:0",
                "fraction": 1.0, "max_new_tokens": None, "query_aware": False, "output_dir": OUT,
                "results_dir": os.path.join(OUT, "run"), "seed": 42})
    config = ev.EvaluationConfig(**cfg)
    runner = ev.EvaluationRunner(config)
    runner.run_evaluation()
    df, info["config"] = runner.df, {k: str(v) for k, v in asdict(config).items()}
    tok = runner.pipeline.tokenizer
    info["model_dtype"] = str(runner.pipeline.model.dtype)
else:
    import evaluation.evaluate_registry as er
    er.DATASET_REGISTRY["ruler"] = DATA
    from huggingface_hub import hf_hub_download
    from kvpress.indexmem import evaluation as ime
    assert ime.DATASET_REGISTRY["ruler"] == DATA
    ckpt = hf_hub_download("marcusguhao/IndexMem-Qwen3-8B", "indexmem.pt")
    info["gate_checkpoint"] = {"hub": "marcusguhao/IndexMem-Qwen3-8B/indexmem.pt", "sha256": sha256(ckpt),
                               "hub_revision": ckpt.split("/snapshots/")[1].split("/")[0] if "/snapshots/" in ckpt else None}
    values = yaml.safe_load(open(os.path.join(REPO, "configs", "evaluation", "ruler.yaml")))  # their RULER preset, unchanged
    info["their_ruler_yaml"] = dict(values)
    values.update({"scorer_checkpoint": ckpt, "results_dir": os.path.join(OUT, "run")})
    logging.basicConfig(level=logging.INFO)
    config = ime.IndexMemEvaluationConfig(**values)  # as their main(), keeping the runner to save its frame
    runner = ime.IndexMemEvaluationRunner(config)
    runner.run()
    df, info["config"] = runner.df, {k: str(v) for k, v in asdict(config).items()}
    tok = runner.pipeline.tokenizer
    info["model_dtype"] = str(runner.pipeline.model.dtype)

from huggingface_hub import snapshot_download  # noqa: E402
info["model_revision"] = os.path.basename(snapshot_download("Qwen/Qwen3-8B", allow_patterns=["config.json"]))
info["prompt_format"] = {
    "chat_template_applied": tok.chat_template is not None, "enable_thinking": False,
    "how": "KVPressTextGenerationPipeline.preprocess: apply_chat_template([{user: context + separator}], "
           "add_generation_prompt=True, enable_thinking=False), split at the separator; question = question + the "
           "template's suffix + answer_prefix; greedy decoding"}
info["max_new_tokens_per_task"] = {t: int(v) for t, v in df.groupby("task")["max_new_tokens"].first().items()}
cols = [c for c in ("task", "question", "answer_prefix", "answer", "max_new_tokens", "predicted_answer") if c in df.columns]
df[cols].to_parquet(os.path.join(OUT, "predictions.parquet"), index=True)
mfile = os.path.join(OUT, "run", "metrics.json")
info["their_metrics"] = json.load(open(mfile)) if os.path.exists(mfile) else None
json.dump(info, open(os.path.join(OUT, "run_info.json"), "w"), indent=1, default=str)
print(f"{args.mode} done: {len(df)} predictions -> {OUT}")
