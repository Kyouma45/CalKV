"""8B pilot on Modal (PLAN, pre-registered 2026-11-29; user decision). Run from the repo root on the Mac:

    modal run --detach scripts/modal_8b.py --stage download          # CPU: Qwen3-8B-Base into the Volume (HF cache)
    modal run --detach scripts/modal_8b.py --stage sanity --budget-h 0.75
    modal run --detach scripts/modal_8b.py --stage calibrate --budget-h 4
    modal run --detach scripts/modal_8b.py --stage evals --budget-h 1.5

Every GPU stage writes a heartbeat ledger (/vol/ledger/<stage>-<start>.json, elapsed seconds, updated every 2 min and
committed), so GPU time survives preemption; each stage stops its job at its own deadline (--budget-h). The local
entrypoint copies /results, /logs and /ledger back to results/modal8b/ after each stage.
Image: NVIDIA CUDA 12.9 base + Python 3.13, torch cu129 (sm_120), transformers 5.17.0 (as on the Mac). Only amtr/,
scripts/ and data/pg19 are uploaded.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import modal

LOCAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOL_NAME = "amtr-8b"
R = "/root/amtr"
V = "/vol"
GPU = "RTX-PRO-6000"
HEADS = f"{V}/results/eval/razor_heads_Qwen3-8B-Base_ind9.json"
TAG = "8b_calkv25"
FRAC = "0.25"  # PLAN amendment 2026-11-29: Razor (59/288 protected KV heads) is infeasible at 15% on 8B
TEST = ["--L", "8192", "--W", "256", "--n_sink", "4", "--key_W", "256", "--n", "20", "--seed", "0",
        "--tasks", "niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn,pg19"]
RZ = ["--method", "razor", "--razor_frac", "0.1"]
CK = ["--method", "cake", "--tau1", "2", "--tau2", "1.5"]  # tuned on 0.6B, fixed (no re-tuning)


def _razor_group(pct: str, tag: str, seed: str = "0", baselines: bool = True) -> dict:
    fr = f"0.{pct}"
    ev = [(f"8b_calkv{'_s' + seed if seed != '0' else ''}_f{pct}", RZ + ["--frac", fr, "--plugin", "nostate", "--params_tag", tag])]
    if baselines:
        ev += [(f"8b_razor_f{pct}", RZ + ["--frac", fr]), (f"8b_streaming_f{pct}", ["--method", "streaming", "--frac", fr])]
    return {"calib": (tag, "razor", fr, seed), "evals": ev}


# PLAN: the 8B pilot (25%) and the extra runs (CAKE 15%, Razor 35 / 50%, seed 2 at 25%)
GROUPS = {"pilot": _razor_group("25", "8b_calkv25"),
          "r35": _razor_group("35", "8b_calkv35"),
          "r50": _razor_group("50", "8b_calkv50"),
          "s2": _razor_group("25", "8b_calkv25_s2", seed="2", baselines=False),
          "cake15": {"calib": ("8b_cakecalkv15", "cake", "0.15", "0"),
                     "evals": [("8b_cakecalkv_f15", CK + ["--frac", "0.15", "--plugin", "nostate", "--params_tag", "8b_cakecalkv15"]),
                               ("8b_cake_f15", CK + ["--frac", "0.15"]),
                               ("8b_streaming_f15", ["--method", "streaming", "--frac", "0.15"])]}}
GROUPS["pilot"]["evals"].append(("8b_full", ["--method", "full"]))


def _cake_group(pct: str) -> dict:
    fr = f"{int(pct) / 100:.2f}"
    tag = f"8b_cakecalkv{pct}"
    return {"calib": (tag, "cake", fr, "0"),
            "evals": [(f"8b_cakecalkv_f{pct}", CK + ["--frac", fr, "--plugin", "nostate", "--params_tag", tag]),
                      (f"8b_cake_f{pct}", CK + ["--frac", fr]),
                      (f"8b_streaming_f{pct}", ["--method", "streaming", "--frac", fr])]}


GROUPS.update({"cake10": _cake_group("10"), "cake5": _cake_group("5"),  # PLAN: more 8B runs (user, 2026-11-29 ~23:10)
               "s3": _razor_group("25", "8b_calkv25_s3", seed="3", baselines=False)})
WIKI = ("/root/.cache/huggingface/hub/datasets--EleutherAI--wikitext_document_level/snapshots/"
        "647234772b9554e208af6c826f23b99e3cac88c8/wikitext-2-raw-v1")  # amtr.data.wikitext_pages reads this glob first

vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
IGN = ["**/__pycache__", "**/*.pyc", "**/*.pt"]
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04", add_python="3.13")
         .apt_install("git", "curl", "ca-certificates")
         .pip_install("torch==2.14.0", extra_index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("transformers==5.17.0", "tokenizers==0.23.2", "safetensors==0.8.0", "huggingface_hub==1.31.0",
                      "datasets==5.0.1", "numpy==2.5.3", "pandas==3.0.5", "scipy==1.18.1", "pyarrow==25.0.1")
         .env({"HF_HOME": f"{V}/hf", "AMTR_MODEL": "Qwen/Qwen3-8B-Base", "AMTR_RESULTS_DIR": f"{V}/results",
               "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(os.path.join(LOCAL, "amtr"), f"{R}/amtr", ignore=IGN)
         .add_local_dir(os.path.join(LOCAL, "scripts"), f"{R}/scripts", ignore=IGN)
         .add_local_dir(os.path.join(LOCAL, "data", "pg19"), f"{R}/data/pg19")
         .add_local_dir(os.path.join(LOCAL, "data", "wikitext-2-raw-v1"), WIKI))
app = modal.App("amtr-8b-pilot", image=image)


class Ledger:
    """Heartbeat of one GPU attempt: elapsed seconds, committed every 2 min (survives preemption)."""

    def __init__(self, stage: str):
        vol.reload()  # a reused warm container sees the Volume as of its mount: pick up files committed since
        for d in ("ledger", "logs", "results/eval", "results/phase2/params"):  # v2_step2_joint does not create params/
            os.makedirs(f"{V}/{d}", exist_ok=True)
        self.t0 = time.time()
        self.path = f"{V}/ledger/{stage}-{int(self.t0)}.json"
        self.stage = stage
        self.stop = threading.Event()
        self.beat()
        threading.Thread(target=self._loop, daemon=True).start()

    def beat(self, **extra):
        json.dump({"stage": self.stage, "start": self.t0, "elapsed_s": time.time() - self.t0, **extra}, open(self.path, "w"))
        try:
            vol.commit()
        except Exception as e:  # noqa: BLE001
            print("commit failed:", e, flush=True)

    def _loop(self):
        while not self.stop.wait(120):
            self.beat()

    def close(self, **extra):
        self.stop.set()
        self.beat(done=True, **extra)


def used_gpu_s() -> float:
    d = f"{V}/ledger"
    return sum(json.load(open(os.path.join(d, f)))["elapsed_s"] for f in os.listdir(d)) if os.path.isdir(d) else 0.0


def run(cmd: list[str], log: str, deadline: float, env: dict | None = None) -> int:
    """Run cmd in the repo, append output to the log; terminate at the deadline (returns 124)."""
    with open(log, "a") as fh:
        fh.write(f"\n### {time.strftime('%H:%M:%S')} {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.Popen(cmd, cwd=R, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
        while p.poll() is None:
            if time.time() > deadline:
                p.terminate()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()
                fh.write(f"### DEADLINE reached: terminated\n")
                return 124
            time.sleep(5)
        fh.write(f"### rc={p.returncode}\n")
        return p.returncode


@app.function(volumes={V: vol}, cpu=4, memory=32768, timeout=3600)
def download():
    from huggingface_hub import snapshot_download
    path = snapshot_download("Qwen/Qwen3-8B-Base")
    vol.commit()
    return path


GPU_KW = dict(gpu=GPU, volumes={V: vol}, cpu=4, memory=40960, env={"HF_HUB_OFFLINE": "1"})  # was 8 / 64 GiB (+$0.89/h)


@app.function(timeout=2 * 3600, **GPU_KW)
def sanity(budget_s: float):
    led = Ledger("sanity")
    end = time.time() + budget_s
    log = f"{V}/logs/sanity.log"
    py = [sys.executable, "-u"]
    rc = {"nvidia_smi": subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout}
    rc["cuda_sanity"] = run(py + ["scripts/cuda_sanity.py"], log, end)
    rc["parity"] = run(py + ["scripts/parity_8b.py"], log, end)
    rc["razor_val1"] = run(py + ["scripts/eval_suite.py", "--method", "razor", "--razor_frac", "0.1", "--frac", "0.15",
                                 "--tasks", "pg19_val", "--n_docs", "1", "--n", "1", "--seed", "0", "--L", "8192",
                                 "--W", "256", "--key_W", "256", "--n_sink", "4", "--name", "8b_razor_f15_val1doc"], log, end)
    if rc["razor_val1"] == 0 and os.path.exists(HEADS):
        rc["probe"] = run(py + ["scripts/v2_step2_joint.py", "--arm", "nostate", "--selector", "razor", "--frac", "0.15",
                                "--tag", "8b_probe", "--razor_heads", HEADS, "--max_steps_probe", "6", "--eval_every", "5"],
                          log, end)
    led.close(rc={k: v for k, v in rc.items() if k != "nvidia_smi"})
    return rc


@app.function(timeout=3600, **GPU_KW)
def probe(budget_s: float):
    """Razor feasibility at FRAC on 1 VAL doc (heads file reused) + a 6-step training probe (s/step for the projection)."""
    led = Ledger("probe")
    end = time.time() + budget_s
    log = f"{V}/logs/probe.log"
    py = [sys.executable, "-u"]
    rc = {"razor_val1": run(py + ["scripts/eval_suite.py", "--method", "razor", "--razor_frac", "0.1", "--frac", FRAC,
                                  "--tasks", "pg19_val", "--n_docs", "1", "--n", "1", "--seed", "0", "--L", "8192", "--W",
                                  "256", "--key_W", "256", "--n_sink", "4", "--name", f"8b_razor_f{FRAC[2:]}_val1doc"], log, end)}
    rc["probe"] = run(py + ["scripts/v2_step2_joint.py", "--arm", "nostate", "--selector", "razor", "--frac", FRAC,
                            "--tag", "8b_probe", "--razor_heads", HEADS, "--max_steps_probe", "6", "--eval_every", "5"], log, end)
    led.close(rc=rc)
    return rc


@app.function(timeout=5 * 3600, retries=modal.Retries(max_retries=3, initial_delay=10.0), **GPU_KW)
def calibrate(group: str, budget_s: float, cap_s: float):
    """F1 recipe with the plateau rule (200 steps, +100 while val KL improves by > 1% over its last 25 steps, cap 300);
    resumes from the last 25-step checkpoint after a preemption. Stops at the stage deadline or the global cap."""
    tag, selector, frac, seed = GROUPS[group]["calib"]
    start_used = used_gpu_s()
    led = Ledger(f"calibrate-{group}")
    end = min(time.time() + budget_s, time.time() + cap_s - start_used)
    log = f"{V}/logs/calibrate_{group}.log"
    curve_json = f"{V}/results/phase2/joint_{tag}_B3.json"
    steps, status = 200, "ok"
    while True:
        rc = run([sys.executable, "-u", "scripts/v2_step2_joint.py", "--arm", "nostate", "--selector", selector, "--frac",
                  frac, "--tag", tag, "--seed", seed, "--razor_heads", HEADS, "--steps", str(steps), "--eval_every", "25",
                  "--resume"], log, end)
        if rc != 0:
            status = "deadline" if rc == 124 else f"failed rc={rc}"
            break
        c = {p["step"]: p["val_kl"] for p in json.load(open(curve_json))["curve"]}
        a, b = c[steps - 25], c[steps - 1]
        if (b - a) / a > -0.01:
            status = f"plateaued at {steps}"
            break
        if steps + 100 > 300:
            status = "not plateaued at the cap (300): stopped, params at 300 kept"
            break
        steps += 100
        with open(log, "a") as fh:
            fh.write(f"### not plateaued: extending to {steps}\n")
    led.close(status=status)
    return status


@app.function(timeout=4 * 3600, retries=modal.Retries(max_retries=2, initial_delay=10.0), **GPU_KW)
def evals(group: str, budget_s: float, cap_s: float):
    start_used = used_gpu_s()
    led = Ledger(f"evals-{group}")
    end = min(time.time() + budget_s, time.time() + cap_s - start_used)
    log = f"{V}/logs/evals_{group}.log"
    out = {}
    for name, args in GROUPS[group]["evals"]:
        if os.path.exists(f"{V}/results/eval/Qwen3-8B-Base_{name}.json"):
            out[name] = "exists"
            continue
        rc = run([sys.executable, "-u", "scripts/eval_suite.py"] + args + TEST + ["--name", name], log, end)
        out[name] = rc
        vol.commit()
        if rc == 124:
            break
    led.close(out=out)
    return out


@app.function(timeout=4 * 3600)
def pipeline(group: str, calib_budget_s: float, eval_budget_s: float, cap_s: float):
    """Calibrate (resumes from the last checkpoint) and then evaluate one group, entirely on Modal: spawned from a
    deployed app, so a local network drop cannot stop it (a dying `modal run --detach` client stopped its app)."""
    st = calibrate.remote(group, calib_budget_s, cap_s)
    out = {"group": group, "calibrate": st}
    if st.startswith("plateaued") or st.startswith("not plateaued"):
        out["evals"] = evals.remote(group, eval_budget_s, cap_s)
    return out


@app.local_entrypoint()
def main(stage: str, group: str = "pilot", budget_h: float = 1.0, cap_h: float = 7.5):
    t0 = time.time()
    if stage == "download":
        res = download.remote()
    elif stage == "sanity":
        res = sanity.remote(budget_h * 3600)
    elif stage == "probe":
        res = probe.remote(budget_h * 3600)
    elif stage == "calibrate":
        res = calibrate.remote(group, budget_h * 3600, cap_h * 3600)
    elif stage == "evals":
        res = evals.remote(group, budget_h * 3600, cap_h * 3600)
    else:
        raise SystemExit(f"unknown stage {stage}")
    print(json.dumps({"stage": stage, "result": res, "client_wall_s": round(time.time() - t0)}, indent=1, default=str),
          flush=True)  # flushed before the copy-back (a buffered print hid the result until the downloads ended)
    dst = os.path.join(LOCAL, "results", "modal8b")
    os.makedirs(os.path.join(dst, "results"), exist_ok=True)
    for d in ("logs", "ledger"):  # small; the eval / curve JSONs are fetched by name (params .pt stay on the Volume)
        subprocess.run(["modal", "volume", "get", "--force", VOL_NAME, f"/{d}", dst], check=False)
