"""December Modal runs (PLAN: items 1, 3, 4 registered 2026-11-30; item 2 pending). One app file for both accounts; the
Volume name is baked into the image env so the container binds the same Volume as the deploy:

    AMTR_MODAL_VOLUME=amtr-lc32 MODAL_PROFILE=YOUR_MODAL_PROFILE_A modal deploy scripts/modal_dec.py     # account A (RULER)
    AMTR_MODAL_VOLUME=amtr-dec MODAL_PROFILE=YOUR_MODAL_PROFILE_B modal deploy scripts/modal_dec.py   # account B (KVzip 8B, 32K)

Launch with modal.Function.from_name("amtr-dec", <fn>).spawn(...). Preemption-safe run() (local log mirrored to the
Volume), heartbeat ledger, per-stage deadlines (copied from scripts/modal_lc32.py, verified there).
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
VOL_NAME = os.environ.get("AMTR_MODAL_VOLUME", "amtr-dec")
R = "/root/amtr"
V = "/vol"
GPU = "RTX-PRO-6000"
TASKS = "niah_single,niah_multikey,niah_multivalue,vartrack,cwe,multiturn"
RZ = ["--method", "razor", "--razor_frac", "0.1"]
NS = ["--plugin", "nostate", "--params_tag"]
T8K = ["--L", "8192", "--W", "256", "--n_sink", "4", "--key_W", "256", "--n", "20", "--seed", "0", "--tasks", TASKS + ",pg19"]
T32K = ["--L", "32768", "--W", "2048", "--n_sink", "4", "--key_W", "2048", "--n", "20", "--seed", "0", "--tasks", TASKS + ",pg19"]
GROUPS = {  # eval_suite TEST groups (PLAN December items 3 and 4)
    "kvzip8b": [("8b_kvzip_f15", ["--method", "kvzip", "--frac", "0.15"] + T8K),
                ("8b_kvzip_f25", ["--method", "kvzip", "--frac", "0.25"] + T8K)],
    "xfer32": [("lc32_xfer16k_calkv_f25", RZ + ["--frac", "0.25"] + NS + ["lc16_calkv25"] + T32K),
               ("lc32_razor_f25", RZ + ["--frac", "0.25"] + T32K),
               ("lc32_streaming_f25", ["--method", "streaming", "--frac", "0.25"] + T32K),
               ("lc32_full", ["--method", "full"] + T32K)],
    "xfer32_8k": [("lc32_xfer8k_calkv_f25", RZ + ["--frac", "0.25"] + NS + ["8b_calkv25"] + T32K)],
}
RULER_ARMS = {"full": [], "razor": ["--frac", "0.25"], "razor_calkv": ["--frac", "0.25", "--calkv_tag", "lc16_calkv25"],
              "cake": ["--frac", "0.10"], "cake_calkv": ["--frac", "0.10", "--calkv_tag", "lc16_cakecalkv10"]}
# registration 2 (OSF b5ewd): RULER @8K on Qwen3-8B reuses the 8K calibrations 8b_calkv25 / 8b_cakecalkv10
RULER_ARMS_8K = {"full": [], "razor": ["--frac", "0.25"], "razor_calkv": ["--frac", "0.25", "--calkv_tag", "8b_calkv25"],
                 "cake": ["--frac", "0.10"], "cake_calkv": ["--frac", "0.10", "--calkv_tag", "8b_cakecalkv10"]}
CK = ["--method", "cake", "--tau1", "2", "--tau2", "1.5"]  # tuned on 0.6B, fixed
HEADS = f"{V}/results/eval/razor_heads_Qwen3-8B-Base_ind9.json"
GROUPS.update({  # PLAN item 5 (32K deciding tests, account B) and item 3's conditional KVzip + CalKV at 8B (account A)
    "r25_32k": [("lc32_calkv_f25", RZ + ["--frac", "0.25"] + NS + ["lc32_calkv25"] + T32K)],
    "cake10_32k": [("lc32_cakecalkv_f10", CK + ["--frac", "0.10"] + NS + ["lc32_cakecalkv10"] + T32K),
                   ("lc32_cake_f10", CK + ["--frac", "0.10"] + T32K),
                   ("lc32_streaming_f10", ["--method", "streaming", "--frac", "0.10"] + T32K)],
    "kvzcal8b": [("8b_kvzipcalkv_f15", ["--method", "kvzip", "--frac", "0.15"] + NS + ["8b_kvzipcalkv15"] + T8K)],
})
GROUPS.update({  # execution split (PLAN, 2026-11-30 ~18:20): 32K competitor evals on account A, transfer arms on B
    "comp32_a": [x for x in GROUPS["xfer32"] if x[0] in ("lc32_full", "lc32_razor_f25", "lc32_streaming_f25")],
    "xfer32b": [x for x in GROUPS["xfer32"] if x[0] == "lc32_xfer16k_calkv_f25"] + GROUPS["xfer32_8k"],
})
H8_SYN = ["--L", "8192", "--W", "256", "--n_sink", "4", "--key_W", "256", "--n", "100", "--seed", "9", "--tasks", TASKS]
H8_PG = ["--L", "8192", "--W", "256", "--n_sink", "4", "--key_W", "256", "--n", "50", "--n_docs", "50", "--seed", "0",
         "--tasks", "pg19_holdout"]


def _h8(arm, args):  # registration-2 fresh holdout at 8B (PLAN "Fresh holdout: exact specification")
    return [(f"holdout8b_{arm}_syn", args + H8_SYN), (f"holdout8b_{arm}_pg19", args + H8_PG)]


GROUPS.update({
    "holdout8b_ours": _h8("razornostate_f25", RZ + ["--frac", "0.25"] + NS + ["8b_calkv25"])
                      + _h8("cakenostate_f10", CK + ["--frac", "0.10"] + NS + ["8b_cakecalkv10"]),
    "holdout8b_base": _h8("razor_f25", RZ + ["--frac", "0.25"]) + _h8("cake_f10", CK + ["--frac", "0.10"])
                      + _h8("full", ["--method", "full"]) + _h8("streaming_f25", ["--method", "streaming", "--frac", "0.25"])
                      + _h8("streaming_f10", ["--method", "streaming", "--frac", "0.10"]),
})
VAL8 = ["--L", "8192", "--W", "256", "--n_sink", "4", "--key_W", "256", "--n", "20", "--n_docs", "20"]
GROUPS["m3a8b"] = [  # registration 2: M3a equal-parameter LoRA at 8B (rank 41 = 1,091,584 params / layer; VAL evals)
    (f"8b_m3a_lora25_val_{k}", RZ + ["--frac", "0.25", "--plugin", "lora", "--lora_rank", "41", "--params_tag", "8b_lora25"]
     + VAL8 + extra) for k, extra in (("pg19_val", ["--tasks", "pg19_val", "--seed", "0"]), ("syn", ["--tasks", TASKS, "--seed", "1"]))]
# ---- registration 2 Section 6: second family, Llama-3.1-8B base (8K protocol, same rule as the Qwen 8B tests) ----
LLAMA, LMID = "meta-llama/Llama-3.1-8B", "Llama-3.1-8B"
LENV = ["env", f"AMTR_MODEL={LLAMA}"]  # command prefix: amtr.data reads the model from AMTR_MODEL
LHEADS = f"{V}/results/eval/razor_heads_{LMID}_ind9.json"
GROUPS.update({
    "llama8b_ours": [("llama8b_calkv_f25", RZ + ["--frac", "0.25"] + NS + ["llama8b_calkv25"] + T8K),
                     ("llama8b_cakecalkv_f10", CK + ["--frac", "0.10"] + NS + ["llama8b_cakecalkv10"] + T8K)],
    "llama8b_base": [("llama8b_razor_f25", RZ + ["--frac", "0.25"] + T8K), ("llama8b_cake_f10", CK + ["--frac", "0.10"] + T8K),
                     ("llama8b_full", ["--method", "full"] + T8K),
                     ("llama8b_streaming_f25", ["--method", "streaming", "--frac", "0.25"] + T8K),
                     ("llama8b_streaming_f10", ["--method", "streaming", "--frac", "0.10"] + T8K),
                     ("llama8b_kvzip_f25", ["--method", "kvzip", "--frac", "0.25"] + T8K),
                     ("llama8b_kvzip_f10", ["--method", "kvzip", "--frac", "0.10"] + T8K)],
})
GROUP_MODEL = {"llama8b_ours": LMID, "llama8b_base": LMID}  # result-file prefix + AMTR_MODEL for these groups
CALIB_ARM = {"m3a8b": ["--arm", "lora", "--lora_rank", "41"],
             "stack8b": ["--arm", "nostate_lora", "--lora_rank", "41"]}  # registration 5 §4
# registration 5 §4 (filed zcb89): stacked CalKV + LoRA r41 at 8B Razor 25% (VAL then TEST) + LoRA alone on TEST. The
# first entry is a plain Razor pass over the PG-19 TEST books: it computes the key-token masks the LoRA plugins require.
_ST = RZ + ["--frac", "0.25", "--plugin", "nostate_lora", "--lora_rank", "41", "--params_tag", "8b_calkvlora25"]
GROUPS["stack8b"] = [
    ("8b_razor_f25_keytokpass", RZ + ["--frac", "0.25", "--L", "8192", "--W", "256", "--n_sink", "4", "--key_W", "256",
                                       "--n", "20", "--n_docs", "20", "--seed", "0", "--tasks", "pg19"]),
    ("8b_calkvlora25_val_pg19_val", _ST + VAL8 + ["--tasks", "pg19_val", "--seed", "0"]),
    ("8b_calkvlora25_val_syn", _ST + VAL8 + ["--tasks", TASKS, "--seed", "1"]),
    ("8b_calkvlora_f25", _ST + T8K),
    ("8b_lora_f25", RZ + ["--frac", "0.25", "--plugin", "lora", "--lora_rank", "41", "--params_tag", "8b_lora25"] + T8K)]  # default: the CalKV arm (--arm nostate)
PROBE = {"m3a8b", "llama_r25", "llama_c10", "stack8b"}
CALIB_MODEL = {"llama_r25": LMID, "llama_c10": LMID}  # new arms: a 2-step probe from scratch (nothing saved) before the real calibration
CALIB = {"r25_32k": ("lc32_calkv25", "razor", "0.25", 32768), "cake10_32k": ("lc32_cakecalkv10", "cake", "0.10", 32768),
         "kvzcal8b": ("8b_kvzipcalkv15", "kvzip", "0.15", 8192), "m3a8b": ("8b_lora25", "razor", "0.25", 8192),
         "llama_r25": ("llama8b_calkv25", "razor", "0.25", 8192), "llama_c10": ("llama8b_cakecalkv10", "cake", "0.10", 8192),
         "stack8b": ("8b_calkvlora25", "razor", "0.25", 8192)}
WIKI = ("/root/.cache/huggingface/hub/datasets--EleutherAI--wikitext_document_level/snapshots/"
        "647234772b9554e208af6c826f23b99e3cac88c8/wikitext-2-raw-v1")

vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
IGN = ["**/__pycache__", "**/*.pyc", "**/*.pt"]
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04", add_python="3.13")
         .apt_install("git", "curl", "ca-certificates")
         .pip_install("torch==2.14.0", extra_index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("transformers==5.17.0", "tokenizers==0.23.2", "safetensors==0.8.0", "huggingface_hub==1.31.0",
                      "datasets==5.0.1", "numpy==2.5.3", "pandas==3.0.5", "scipy==1.18.1", "pyarrow==25.0.1")
         .env({"HF_HOME": f"{V}/hf", "AMTR_MODEL": "Qwen/Qwen3-8B-Base", "AMTR_RESULTS_DIR": f"{V}/results",
               "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "AMTR_MODAL_VOLUME": VOL_NAME})
         .add_local_dir(os.path.join(LOCAL, "amtr"), f"{R}/amtr", ignore=IGN)
         .add_local_dir(os.path.join(LOCAL, "scripts"), f"{R}/scripts", ignore=IGN)
         .add_local_dir(os.path.join(LOCAL, "data", "pg19"), f"{R}/data/pg19")
         .add_local_dir(os.path.join(LOCAL, "data", "wikitext-2-raw-v1"), WIKI))
APP_NAME = os.environ.get("AMTR_MODAL_APP", "amtr-dec")  # a separate app (e.g. amtr-reg5) never touches running amtr-dec jobs
app = modal.App(APP_NAME, image=image)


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


@app.function(timeout=6 * 3600, retries=modal.Retries(max_retries=2, initial_delay=10.0), **GPU_KW)
def evals(group: str, budget_s: float):
    led = Ledger(f"evals-{group}")
    end = time.time() + budget_s
    log = f"{V}/logs/evals_{group}.log"
    out = {}
    mid = GROUP_MODEL.get(group, "Qwen3-8B-Base")
    pre = LENV if mid == LMID else []
    for name, args in GROUPS[group]:
        if os.path.exists(f"{V}/results/eval/{mid}_{name}.json"):
            out[name] = "exists"
            continue
        rc = run(pre + PY + ["scripts/eval_suite.py"] + args + ["--name", name], log, end)
        out[name] = rc
        vol.commit()
        if rc == 124:
            break
    led.close(out=out)
    return out


@app.function(timeout=6 * 3600, retries=modal.Retries(max_retries=2, initial_delay=10.0), **GPU_KW)
def ruler(arm: str, n: int, budget_s: float, length: int = 16384):
    """RULER @16K (PLAN item 1) or @8K (registration 2): one arm, all 13 tasks, n per task; resumes per task (ruler_eval
    keeps finished tasks)."""
    k = {16384: "16k", 8192: "8k"}[length]
    arms = RULER_ARMS if length == 16384 else RULER_ARMS_8K
    led = Ledger(f"ruler{k}-{arm}" if length != 16384 else f"ruler-{arm}")
    end = time.time() + budget_s
    log = f"{V}/logs/ruler{k if length != 16384 else ''}_{arm}.log"
    rc = run(PY + ["scripts/ruler_eval.py", "--data_dir", f"{V}/data/ruler{k}_n100", "--method", arm, "--n", str(n),
                   "--name", f"ruler{k}_n{n}_{arm}"] + arms[arm], log, end)
    led.close(rc=rc)
    return rc


@app.function(timeout=4 * 3600, retries=modal.Retries(max_retries=1, initial_delay=10.0), **GPU_KW)
def statsctl(config: str, arms: str, budget_s: float):
    """Registration 2 M1 / M2a at 8B (eval-only, VALIDATION): a 2-doc smoke (a derangement needs n >= 2), then the
    full run (same container)."""
    led = Ledger(f"statsctl-{config}")
    end = time.time() + budget_s
    log = f"{V}/logs/statsctl_{config}.log"
    rc = run(PY + ["scripts/stats_control.py", "--config", config, "--arms", arms, "--tasks", "pg19_val,niah_single",
                   "--n", "2", "--n_train", "2", "--tag", "_smoke"], log, end)
    if rc == 0:
        rc = run(PY + ["scripts/stats_control.py", "--config", config, "--arms", arms], log, end)
    if rc == 0 and config == "razor25_8b":  # the reference: Razor @25% on the same VAL docs / seeds (share of CalKV's gain)
        val = ["--L", "8192", "--W", "256", "--n_sink", "4", "--key_W", "256", "--n", "20", "--n_docs", "20"]
        for name, extra in (("8b_razor_f25_val_pg19_val", ["--tasks", "pg19_val", "--seed", "0"]),
                            ("8b_razor_f25_val_syn", ["--tasks", TASKS, "--seed", "1"])):
            if rc == 0 and not os.path.exists(f"{V}/results/eval/Qwen3-8B-Base_{name}.json"):
                rc = run(PY + ["scripts/eval_suite.py"] + RZ + ["--frac", "0.25"] + val + extra + ["--name", name], log, end)
    vol.commit()
    led.close(rc=rc)
    return rc


_HF_SECRET = [modal.Secret.from_name("huggingface")] if os.environ.get("AMTR_HF_SECRET", "1") == "1" else []  # B only


@app.function(volumes={V: vol}, cpu=4, memory=32768, timeout=3600, secrets=_HF_SECRET)
def download_llama():
    """Registration 2 Section 6: Llama-3.1-8B base into the Volume's HF cache (the user's gated-model token, as a Modal
    secret; never printed). The duplicate original/ checkpoint is skipped."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(LLAMA, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    vol.commit()
    return path


@app.function(timeout=2 * 3600, retries=modal.Retries(max_retries=1, initial_delay=10.0), **GPU_KW)
def llama_prep(budget_s: float):
    """Before any Llama calibration: (1) every task type has exactly one BOS, at position 0, with Llama's tokenizer;
    (2) Razor heads re-identified with the fixed 10% fraction (eval_suite writes them on the first Razor run), with 1-doc
    VAL sanity rows for full / Razor @25%; (3) full attention solves VAL needle tasks (niah_single + multiturn, seed 1, n 4)."""
    led = Ledger("llama-prep")
    end = time.time() + budget_s
    log = f"{V}/logs/llama_prep.log"
    chk = ("import sys; sys.path.insert(0, '.')\nfrom transformers import AutoTokenizer\nfrom amtr.tasks import SUITE\n"
           "from amtr.data import long_docs\n"
           f"tok = AutoTokenizer.from_pretrained('{LLAMA}'); b = tok.bos_token_id\n"
           "for t in ['niah_single', 'niah_multikey', 'niah_multivalue', 'vartrack', 'cwe', 'multiturn', 'mtq', 'mtq_agnostic']:\n"
           "    ids = SUITE[t](tok, 8192, 1000).input_ids.tolist()\n"
           "    assert ids[0] == b and ids.count(b) == 1, (t, ids[:3], ids.count(b))\n"
           "d = long_docs(tok, 'validation', length=8192, n=1, source='pg19')[0].tolist()\n"
           "assert d[0] == b and d.count(b) == 1, 'pg19'\nprint('BOS check OK: one BOS at position 0 in every task type')")
    out = {"bos": run(LENV + PY + ["-c", chk], log, end)}
    val1 = ["--L", "8192", "--W", "256", "--n_sink", "4", "--key_W", "256", "--tasks", "pg19_val", "--n", "1", "--n_docs", "1",
            "--seed", "0"]
    if out["bos"] == 0:
        for name, args in (("llama8b_full_val1doc", ["--method", "full"] + val1),
                           ("llama8b_razor_f25_val1doc", RZ + ["--frac", "0.25"] + val1),
                           ("llama8b_full_valsyn4", ["--method", "full", "--L", "8192", "--W", "256", "--n_sink", "4",
                                                     "--key_W", "256", "--tasks", "niah_single,multiturn", "--n", "4", "--seed", "1"])):
            out[name] = run(LENV + PY + ["scripts/eval_suite.py"] + args + ["--name", name], log, end)
            vol.commit()
    try:
        syn = json.load(open(f"{V}/results/eval/{LMID}_llama8b_full_valsyn4.json"))["tasks"]
        out["full_val_em"] = {t: v["mean"]["em"] for t, v in syn.items()}
    except Exception as e:  # noqa: BLE001
        out["full_val_em"] = f"missing ({type(e).__name__})"
    out["heads"] = os.path.exists(LHEADS)
    out["ok"] = (all(v == 0 for k, v in out.items() if k in ("bos", "llama8b_full_val1doc", "llama8b_razor_f25_val1doc",
                                                               "llama8b_full_valsyn4")) and out["heads"]
                 and isinstance(out["full_val_em"], dict) and min(out["full_val_em"].values()) >= 0.75)
    led.close(out=out)
    return out


@app.function(timeout=14 * 3600)
def llama_all():
    """Registration 2 Section 6 on account B: download -> prep checks -> both calibrations (probe first) in parallel with
    the base / floor / ceiling / KVzip TEST evals (blinded at copy-back) -> our TEST evals."""
    out = {"download": download_llama.remote()}
    out["prep"] = llama_prep.remote(1.0 * 3600)
    if not out["prep"].get("ok"):
        return out
    cal = [calibrate.spawn(g, 3 * 3600) for g in ("llama_r25", "llama_c10")]
    base = evals.spawn("llama8b_base", 3 * 3600)
    out["calibrate"] = [c.get() for c in cal]
    if all(st.startswith(("plateaued", "not plateaued")) for st in out["calibrate"]):
        out["ours"] = evals.remote("llama8b_ours", 1.5 * 3600)
    out["base"] = base.get()
    return out


@app.function(timeout=3 * 3600, retries=modal.Retries(max_retries=1, initial_delay=10.0), **GPU_KW)
def speedmem(budget_s: float):
    """December item 2 (user-confirmed): (1) parity of the PACKED decode layout vs the simulation at 16K in fp32 (as the
    padded layout was checked), Razor 25% (+ full) and CAKE 10%; gate: |dNLL| < 1e-4, argmax agreement >= 0.999,
    max |dlogit| < 0.05, kept fraction equal to the simulation's; (2) latency / memory at 16K and 32K (packed, bf16),
    and the padded layout at 16K for comparison."""
    led = Ledger("speedmem")
    end = time.time() + budget_s
    log = f"{V}/logs/speedmem.log"
    fp32 = ["env", "AMTR_DTYPE=float32"]
    out = {}
    for tag, extra in (("razor25_packed_fp32", ["--frac", "0.25", "--methods", "full,razor,razor_calkv", "--razor_tag", "lc16_calkv25"]),
                       ("cake10_packed_fp32", ["--frac", "0.10", "--methods", "cake,cake_calkv", "--cake_tag", "lc16_cakecalkv10"])):
        rc = run(fp32 + PY + ["scripts/decode_parity.py", "--L", "16384", "--W", "2048", "--layout", "packed", "--tag", tag]
                 + extra, log, end)
        vol.commit()
        try:
            d = json.load(open(f"{V}/results/decode_parity_Qwen3-8B-Base_L16384_{tag}.json"))["methods"]
            out[tag] = {k: (abs(v["dnll"]) < 1e-4 and v["argmax_agree"] >= 0.999 and v["max_abs_dlogit"] < 0.05
                            and abs(v["kv_fraction_sim"] - v["kv_dec"]["fraction"]) < 1e-3) for k, v in d.items()}
        except Exception as e:  # noqa: BLE001
            out[tag] = f"rc={rc} ({type(e).__name__})"
    out["parity_ok"] = all(isinstance(v, dict) and all(v.values()) for k, v in out.items() if k.endswith("fp32"))
    if out["parity_ok"]:
        for L, lay in ((16384, "packed"), (32768, "packed"), (16384, "padded")):
            W = "2048"
            out[f"speed_L{L}_{lay}"] = run(PY + ["scripts/speed_mem.py", "--L", str(L), "--W", W, "--layout", lay], log, end)
            vol.commit()
    led.close(out=out)
    return out


@app.function(timeout=3 * 3600, retries=modal.Retries(max_retries=1, initial_delay=10.0), **GPU_KW)
def speedmem2(budget_s: float):
    """December item 2, optimized re-measurement (user-confirmed): fp32 parity gate at 16K for the compiled CalKV
    readout (CUDA graphs; Inductor fusion if graphs fail) and the decode-time LoRA (unmerged / merged), same thresholds
    as speedmem; then speed_mem2.py at 16K and 32K."""
    led = Ledger("speedmem2")
    end = time.time() + budget_s
    log = f"{V}/logs/speedmem2.log"
    fp32 = ["env", "AMTR_DTYPE=float32"]
    out, mode = {}, "reduce-overhead"

    def gate(tag, extra):
        rc = run(fp32 + PY + ["scripts/decode_parity.py", "--L", "16384", "--W", "2048", "--layout", "packed", "--tag", tag]
                 + extra, log, end)
        vol.commit()
        try:
            d = json.load(open(f"{V}/results/decode_parity_Qwen3-8B-Base_L16384_{tag}.json"))["methods"]
            return {k: (abs(v["dnll"]) < 1e-4 and v["argmax_agree"] >= 0.999 and v["max_abs_dlogit"] < 0.05
                        and abs(v["kv_fraction_sim"] - v["kv_dec"]["fraction"]) < 1e-3) for k, v in d.items()}
        except Exception as e:  # noqa: BLE001
            return f"rc={rc} ({type(e).__name__})"

    for m in ("reduce-overhead", "default"):
        r = {t: gate(f"{t}_fused_{m}_fp32", ["--frac", fr, "--methods", meth, tg, ck, "--fused", m])
             for t, fr, meth, tg, ck in (("razor25", "0.25", "razor_calkv", "--razor_tag", "lc16_calkv25"),
                                         ("cake10", "0.10", "cake_calkv", "--cake_tag", "lc16_cakecalkv10"))}
        out[f"fused_{m}"] = r
        if all(isinstance(v, dict) and all(v.values()) for v in r.values()):
            mode = m
            break
    else:
        mode = None
    out["lora"] = gate("razor25_lora_fp32", ["--frac", "0.25", "--methods", "razor_lora,razor_lora_merged",
                                              "--lora_tag", "8b_lora25", "--lora_rank", "41"])
    out["fused_mode"] = mode
    out["parity_ok"] = mode is not None and isinstance(out["lora"], dict) and all(out["lora"].values())
    if out["parity_ok"]:
        for L in (16384, 32768):
            out[f"speed_L{L}"] = run(PY + ["scripts/speed_mem2.py", "--L", str(L), "--fused", mode], log, end)
            vol.commit()
    led.close(out=out)
    return out


@app.function(timeout=3 * 3600, retries=modal.Retries(max_retries=1, initial_delay=10.0), **GPU_KW)
def statsctl_test(config: str, budget_s: float):
    """Registration 5 §2 (filed zcb89): M1 / M2a at 8B on TEST (PG-19 test docs 0-19 + synthetic seed 0, n 20), own /
    shuffle / const; a 2-doc smoke first, in the same container."""
    led = Ledger(f"statsctl-test-{config}")
    end = time.time() + budget_s
    log = f"{V}/logs/statsctl_test_{config}.log"
    rc = run(PY + ["scripts/stats_control.py", "--config", config, "--test", "--arms", "own,shuffle,const", "--tasks",
                   "pg19_val,niah_single", "--n", "2", "--n_train", "2", "--tag", "_smoke"], log, end)
    if rc == 0:
        rc = run(PY + ["scripts/stats_control.py", "--config", config, "--test", "--arms", "own,shuffle,const"], log, end)
    vol.commit()
    led.close(rc=rc)
    return rc


@app.function(timeout=3 * 3600, retries=modal.Retries(max_retries=1, initial_delay=10.0), **GPU_KW)
def evidence(setting: str, frac: str, tag: str, budget_s: float):
    """Registration 5 §3 at 8B (CUDA bf16): kept vs evicted evidence (scripts/evidence_split.py), TEST docs 0-19."""
    led = Ledger(f"evidence-8b-{setting}{frac}")
    end = time.time() + budget_s
    rc = run(PY + ["scripts/evidence_split.py", "--setting", setting, "--frac", frac, "--calkv_tag", tag],
             f"{V}/logs/evidence_8b_{setting}{frac}.log", end)
    vol.commit()
    led.close(rc=rc)
    return rc


@app.function(volumes={V: vol}, cpu=16, memory=32768, timeout=4 * 3600, retries=modal.Retries(max_retries=1, initial_delay=10.0))
def evidence_cpu06(setting: str, frac: str, tag: str, budget_s: float):
    """Registration 5 §3 at 0.6B on CPU in fp32 (registration 2's 0.6B convention), TEST docs 0-19."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"  # the xet backend keeps a log file open on the Volume: vol.commit() then fails
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen3-0.6B-Base")
    vol.commit()
    led = Ledger(f"evidence-06b-{setting}{frac}")
    end = time.time() + budget_s
    rc = run(["env", "AMTR_MODEL=Qwen/Qwen3-0.6B-Base", "AMTR_DEVICE=cpu"] + PY +
             ["scripts/evidence_split.py", "--setting", setting, "--frac", frac, "--calkv_tag", tag],
             f"{V}/logs/evidence_06b_{setting}{frac}.log", end)
    vol.commit()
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


@app.function(timeout=8 * 3600, retries=modal.Retries(max_retries=3, initial_delay=10.0), **GPU_KW)
def calibrate(group: str, budget_s: float):
    """F1 recipe with the plateau rule (200 steps, +100 while val KL improves by > 1% over its last 25 steps, cap 300);
    resumes from the last 25-step checkpoint after a preemption; stops at the stage deadline."""
    tag, selector, frac, L = CALIB[group]
    led = Ledger(f"calibrate-{group}")
    end = time.time() + budget_s
    log = f"{V}/logs/calibrate_{group}.log"
    curve_json = f"{V}/results/phase2/joint_{tag}_B3.json"
    steps, status = 200, "ok"
    arm = CALIB_ARM.get(group, ["--arm", "nostate"])
    pre, heads = (LENV, LHEADS) if CALIB_MODEL.get(group) == LMID else ([], HEADS)
    if group in PROBE and not os.path.exists(f"{V}/results/phase2/joint_{tag}_B3.ckpt.json"):
        rc = run(pre + PY + ["scripts/v2_step2_joint.py"] + arm + ["--selector", selector, "--frac", frac, "--tag", f"{tag}_probe",
                       "--razor_heads", heads, "--L", str(L), "--cont", "1024", "--max_steps_probe", "2", "--eval_every", "1"],
                 log, end)
        if rc != 0:
            led.close(status=f"probe failed rc={rc}")
            return f"probe failed rc={rc}"
    while True:
        rc = run(pre + PY + ["scripts/v2_step2_joint.py"] + arm + ["--selector", selector, "--frac", frac, "--tag", tag,
                       "--razor_heads", heads, "--L", str(L), "--cont", "1024", "--steps", str(steps), "--eval_every",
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

@app.function(timeout=14 * 3600)
def pipeline(group: str, calib_budget_s: float, eval_budget_s: float):
    """Calibrate (resume-safe) and then evaluate one group, entirely on Modal."""
    out = {"group": group}
    if group in CALIB:
        st = calibrate.remote(group, calib_budget_s)
        out["calibrate"] = st
        if not (st.startswith("plateaued") or st.startswith("not plateaued")):
            return out
    out["evals"] = evals.remote(group, eval_budget_s)
    return out
