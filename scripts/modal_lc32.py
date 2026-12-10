"""LC32: 8B long-context verification on Modal (PLAN, pre-registered 2026-11-30; user decision). New Modal account:
run with MODAL_PROFILE=YOUR_MODAL_PROFILE_A (the token lives in ~/.modal.toml, never in git). Deployed app + spawned functions,
so a local network drop cannot stop a run:

    MODAL_PROFILE=YOUR_MODAL_PROFILE_A modal deploy scripts/modal_lc32.py
    python3 -c "import modal; modal.Function.from_name('amtr-lc32', 'download').spawn()"     # model into the Volume
    ... .spawn() of smoke / pipeline / evals (see the functions below)

N (LC_N) is fixed in this file: 32768 (W 2048) or, by the pre-registered fallback rule, 16384 (W 1024). Result names
are prefixed lc<N/1024> (e.g. lc32_calkv_f25). Every GPU stage writes a heartbeat ledger (/vol/ledger) for the cost
check; the dollar cap is enforced locally with `modal billing summary` before each launch.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import modal

LC_N = 16384  # PLAN fallback rule triggered 2026-11-30: 32K fits (49 GB) but priorities 1-2 project ~17.5 GPU-h
LC_W = LC_N // 16
PFX = f"lc{LC_N // 1024}"
LOCAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOL_NAME = "amtr-lc32"
R = "/root/amtr"
V = "/vol"
GPU = "RTX-PRO-6000"
HEADS = f"{V}/results/eval/razor_heads_Qwen3-8B-Base_ind9.json"
TEST = ["--L", str(LC_N), "--W", str(LC_W), "--n_sink", "4", "--key_W", str(LC_W), "--n", "20", "--seed", "0",
        "--tasks", "niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn,pg19"]
RZ = ["--method", "razor", "--razor_frac", "0.1"]
CK = ["--method", "cake", "--tau1", "2", "--tau2", "1.5"]  # tuned on 0.6B, fixed (no re-tuning)
NS = ["--plugin", "nostate", "--params_tag"]
GROUPS = {  # PLAN LC32: priority 1 (r25), 2 (cake10), 3 (xfer: the 8K calibrations unchanged at the test length)
    "r25": {"calib": (f"{PFX}_calkv25", "razor", "0.25"),
            "evals": [(f"{PFX}_calkv_f25", RZ + ["--frac", "0.25"] + NS + [f"{PFX}_calkv25"]),
                      (f"{PFX}_razor_f25", RZ + ["--frac", "0.25"]),
                      (f"{PFX}_streaming_f25", ["--method", "streaming", "--frac", "0.25"]),
                      (f"{PFX}_full", ["--method", "full"])]},
    "cake10": {"calib": (f"{PFX}_cakecalkv10", "cake", "0.10"),
               "evals": [(f"{PFX}_cakecalkv_f10", CK + ["--frac", "0.10"] + NS + [f"{PFX}_cakecalkv10"]),
                         (f"{PFX}_cake_f10", CK + ["--frac", "0.10"]),
                         (f"{PFX}_streaming_f10", ["--method", "streaming", "--frac", "0.10"])]},
    "xfer": {"calib": None,
             "evals": [(f"{PFX}_xfer8k_calkv_f25", RZ + ["--frac", "0.25"] + NS + ["8b_calkv25"]),
                       (f"{PFX}_xfer8k_cakecalkv_f10", CK + ["--frac", "0.10"] + NS + ["8b_cakecalkv10"])]},
}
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
         .add_local_dir(os.path.join(LOCAL, "data", "wikitext-2-raw-v1"), WIKI)
         .add_local_dir(os.path.join(LOCAL, "data", "ruler16k_smoke"), f"{R}/data/ruler16k_smoke"))
app = modal.App("amtr-lc32", image=image)


class Ledger:
    """Heartbeat of one GPU attempt: elapsed seconds, committed every 2 min (survives preemption)."""

    def __init__(self, stage: str):
        vol.reload()  # a reused warm container sees the Volume as of its mount
        for d in ("ledger", "logs", "results/eval", "results/phase2/params"):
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


def run(cmd: list[str], log: str, deadline: float) -> int:
    """Run cmd in the repo; terminate at the deadline (returns 124). The subprocess writes its log to local disk and a
    mirror thread copies it to the Volume every 60 s: a long-lived open file on the Volume made Modal's own Volume
    operation fail on preemption ("open files preventing the operation"), so the preempted input was never retried.
    On cancellation / preemption the subprocess is stopped before the exception propagates (resume from checkpoint)."""
    import shutil
    local = "/tmp/" + os.path.basename(log)
    if os.path.exists(log) and not os.path.exists(local):
        shutil.copyfile(log, local)  # keep earlier attempts' lines
    stop = threading.Event()

    def mirror():
        while not stop.wait(60):
            try:
                shutil.copyfile(local, log)
            except Exception:  # noqa: BLE001
                pass

    with open(local, "a") as fh:
        fh.write(f"\n### {time.strftime('%H:%M:%S')} {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.Popen(cmd, cwd=R, stdout=fh, stderr=subprocess.STDOUT)
        threading.Thread(target=mirror, daemon=True).start()
        try:
            while p.poll() is None:
                if time.time() > deadline:
                    p.terminate()
                    try:
                        p.wait(60)
                    except subprocess.TimeoutExpired:
                        p.kill()
                    fh.write("### DEADLINE reached: terminated\n")
                    return 124
                time.sleep(5)
            fh.write(f"### rc={p.returncode}\n")
            return p.returncode
        except BaseException:  # cancellation / preemption: stop the child so no Volume file stays open
            p.terminate()
            try:
                p.wait(30)
            except Exception:  # noqa: BLE001
                p.kill()
            fh.write("### INTERRUPTED (cancellation / preemption): child stopped\n")
            raise
        finally:
            stop.set()
            fh.flush()
            try:
                shutil.copyfile(local, log)
            except Exception:  # noqa: BLE001
                pass


@app.function(volumes={V: vol}, cpu=4, memory=32768, timeout=3600)
def download():
    from huggingface_hub import snapshot_download
    path = snapshot_download("Qwen/Qwen3-8B-Base")
    vol.commit()
    return path


GPU_KW = dict(gpu=GPU, volumes={V: vol}, cpu=4, memory=40960, env={"HF_HUB_OFFLINE": "1"})
PY = [sys.executable, "-u"]


@app.function(timeout=2 * 3600, **GPU_KW)
def smoke(budget_s: float):
    """1-doc VAL feasibility + timing (Razor @25%, CAKE @10%) and a 2-step calibration probe at the test length."""
    led = Ledger("smoke")
    end = time.time() + budget_s
    log = f"{V}/logs/smoke.log"
    common = ["--tasks", "pg19_val", "--n_docs", "1", "--n", "1", "--seed", "0", "--L", str(LC_N), "--W", str(LC_W),
              "--key_W", str(LC_W), "--n_sink", "4"]
    rc = {}
    for name, args in ((f"{PFX}_razor_f25_val1doc", RZ + ["--frac", "0.25"]), (f"{PFX}_cake_f10_val1doc", CK + ["--frac", "0.10"])):
        t = time.time()
        rc[name] = run(PY + ["scripts/eval_suite.py"] + args + common + ["--name", name], log, end)
        rc[name + "_s"] = round(time.time() - t)
    t = time.time()
    rc["probe"] = run(PY + ["scripts/v2_step2_joint.py", "--arm", "nostate", "--selector", "razor", "--frac", "0.25",
                            "--tag", f"{PFX}_probe", "--razor_heads", HEADS, "--L", str(LC_N), "--cont", "1024",
                            "--n_val_books", "1", "--max_steps_probe", "3", "--eval_every", "2"], log, end)
    rc["probe_s"] = round(time.time() - t)
    led.close(rc=rc)
    return rc


def curve_vals(log: str, curve_json: str) -> dict:
    """Val KL per eval step over ALL attempts: parsed from the training log (4 decimals), overridden by the curve JSON
    (full precision). After a mid-run resume the curve JSON holds only the resumed attempt (KeyError at the check)."""
    import re
    c = {}
    for path in (log, "/tmp/" + os.path.basename(log)):
        if os.path.exists(path):
            for line in open(path):
                m = re.match(r"step\s+(\d+) train_kl=[\d.]+ val_kl=([\d.]+)", line)
                if m:
                    c[int(m[1])] = float(m[2])
    c.update({p["step"]: p["val_kl"] for p in json.load(open(curve_json))["curve"]})
    return c


@app.function(timeout=2 * 3600, **GPU_KW)
def decsmoke(budget_s: float):
    """December prep (VALIDATION / smoke data only): 8B parity of the real decode path vs the simulation at 16K, and
    per-example RULER timing for the five arms on the seed-7 smoke samples (2 tasks x 2)."""
    led = Ledger("decsmoke")
    end = time.time() + budget_s
    log = f"{V}/logs/decsmoke.log"
    rc, t = {}, {}
    for tag, extra in (("razor25", ["--methods", "full,razor,razor_calkv", "--frac", "0.25", "--razor_tag", "lc16_calkv25"]),
                       ("cake10", ["--methods", "cake,cake_calkv", "--frac", "0.10", "--cake_tag", "lc16_cakecalkv10"])):
        t0 = time.time()
        rc["parity_" + tag] = run(PY + ["scripts/decode_parity.py", "--L", str(LC_N), "--tag", tag] + extra, log, end)
        t["parity_" + tag] = round(time.time() - t0)
    for meth, extra in (("full", []), ("razor", ["--frac", "0.25"]), ("razor_calkv", ["--frac", "0.25", "--calkv_tag", "lc16_calkv25"]),
                        ("cake", ["--frac", "0.10"]), ("cake_calkv", ["--frac", "0.10", "--calkv_tag", "lc16_cakecalkv10"])):
        t0 = time.time()
        rc["ruler_" + meth] = run(PY + ["scripts/ruler_eval.py", "--data_dir", "data/ruler16k_smoke", "--tasks", "niah_single_2,qa_1",
                                        "--method", meth, "--n", "2", "--name", f"smoke_{meth}"] + extra, log, end)
        t["ruler_" + meth] = round(time.time() - t0)
    led.close(rc=rc, seconds=t)
    return {"rc": rc, "seconds": t}


@app.function(timeout=3600, **GPU_KW)
def parity32(budget_s: float):
    """The 8B parity at 16K with fp32 weights (AMTR_DTYPE=float32): separates bf16 GEMM-shape rounding (prefill / decode
    run as separate forwards) from any semantic difference between the decode path and the simulation."""
    os.environ["AMTR_DTYPE"] = "float32"
    led = Ledger("parity32")
    end = time.time() + budget_s
    log = f"{V}/logs/parity32.log"
    rc = {}
    for tag, extra in (("razor25_fp32", ["--methods", "full,razor,razor_calkv", "--frac", "0.25", "--razor_tag", "lc16_calkv25"]),
                       ("cake10_fp32", ["--methods", "cake,cake_calkv", "--frac", "0.10", "--cake_tag", "lc16_cakecalkv10"])):
        rc[tag] = run(PY + ["scripts/decode_parity.py", "--L", str(LC_N), "--tag", tag] + extra, log, end)
    led.close(rc=rc)
    return rc


@app.function(timeout=8 * 3600, retries=modal.Retries(max_retries=3, initial_delay=10.0), **GPU_KW)
def calibrate(group: str, budget_s: float):
    """F1 recipe with the plateau rule (200 steps, +100 while val KL improves by > 1% over its last 25 steps, cap 300);
    resumes from the last 25-step checkpoint after a preemption; stops at the stage deadline."""
    tag, selector, frac = GROUPS[group]["calib"]
    led = Ledger(f"calibrate-{group}")
    end = time.time() + budget_s
    log = f"{V}/logs/calibrate_{group}.log"
    curve_json = f"{V}/results/phase2/joint_{tag}_B3.json"
    steps, status = 200, "ok"
    while True:
        rc = run(PY + ["scripts/v2_step2_joint.py", "--arm", "nostate", "--selector", selector, "--frac", frac, "--tag", tag,
                       "--razor_heads", HEADS, "--L", str(LC_N), "--cont", "1024", "--steps", str(steps), "--eval_every",
                       "25", "--resume"], log, end)
        if rc != 0:
            status = "deadline" if rc == 124 else f"failed rc={rc}"
            break
        c = curve_vals(log, curve_json)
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


@app.function(timeout=6 * 3600, retries=modal.Retries(max_retries=2, initial_delay=10.0), **GPU_KW)
def evals(group: str, budget_s: float):
    led = Ledger(f"evals-{group}")
    end = time.time() + budget_s
    log = f"{V}/logs/evals_{group}.log"
    out = {}
    for name, args in GROUPS[group]["evals"]:
        if os.path.exists(f"{V}/results/eval/Qwen3-8B-Base_{name}.json"):
            out[name] = "exists"
            continue
        rc = run(PY + ["scripts/eval_suite.py"] + args + TEST + ["--name", name], log, end)
        out[name] = rc
        vol.commit()
        if rc == 124:
            break
    led.close(out=out)
    return out


@app.function(timeout=12 * 3600)
def pipeline(group: str, calib_budget_s: float, eval_budget_s: float):
    """Calibrate (if the group has a calibration) and then evaluate, entirely on Modal."""
    out = {"group": group}
    if GROUPS[group]["calib"] is not None:
        st = calibrate.remote(group, calib_budget_s)
        out["calibrate"] = st
        if not (st.startswith("plateaued") or st.startswith("not plateaued")):
            return out
    out["evals"] = evals.remote(group, eval_budget_s)
    return out
