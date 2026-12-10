"""Kernel sanity check for a new CUDA device (e.g. Blackwell sm_120). Run BEFORE any probe on a rented GPU.

Checks:
  (1) the torch build ships kernels for this GPU's arch;
  (2) state-bank forward + backward (chunked gated delta rule, gates, LSE merge) on CUDA fp32 matches CPU fp32;
  (3) exact chunked causal attention (the joint-calibration path) matches SDPA on CUDA, outputs and gradients, in fp32
      and bf16.
Writes <AMTR_RESULTS_DIR>/cuda_sanity.json and exits non-zero on any failure.

    AMTR_RESULTS_DIR=results/rented python scripts/cuda_sanity.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.attention_math import causal_attention_chunked, decomposed_attention  # noqa: E402
from amtr.bank import BankConfig, FoldBank, bands  # noqa: E402


def device_info() -> dict:
    p = torch.cuda.get_device_properties(0)
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        drv = None
    return {"name": p.name, "capability": f"sm_{p.major}{p.minor}", "total_gb": p.total_memory / 2**30,
            "driver": drv, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "arch_list": torch.cuda.get_arch_list()}


def rel(a, b) -> float:
    a, b = a.detach().float(), b.detach().float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def bank_check(dev) -> dict:
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, h, 256, 16, generator=g) for h in (8, 4, 4))
    W, ns = 32, 3
    cfg = BankConfig(W=W, n_sink=ns, taus=bands("window_rel", W), d_feat=16, chunk=16)
    out = {}
    for name, d in (("cpu", torch.device("cpu")), ("cuda", dev)):
        torch.manual_seed(0)
        bank = FoldBank(cfg, 8, 4, 16)
        with torch.no_grad():
            bank.w_o.normal_(0, 0.1)
            bank.g_w2.normal_(0, 0.05)
        bank = bank.to(d)
        qq, kk, vv = q.to(d), k.to(d), v.to(d)
        dec = decomposed_attention(qq, kk, vv, W, ns, scale=0.25)
        o, _, _ = bank(qq, kk, vv, qq, kk, dec.o_X, dec.lse_X, 0.25)
        ((o - dec.o_full).square().sum() / dec.o_full.square().sum()).backward()
        out[name] = (o.detach().cpu(), {n: p.grad.detach().cpu() for n, p in bank.named_parameters() if p.grad is not None})
    o_err = rel(out["cuda"][0], out["cpu"][0])
    g_err = max(rel(out["cuda"][1][n], out["cpu"][1][n]) for n in out["cpu"][1])
    return {"out_rel_err": o_err, "grad_rel_err_max": g_err, "pass": o_err < 1e-4 and g_err < 1e-3}


def attn_check(dev, dtype, tol) -> dict:
    g = torch.Generator().manual_seed(1)
    q = torch.randn(1, 8, 2048, 64, generator=g).to(dev, dtype).requires_grad_()
    k = torch.randn(1, 4, 2048, 64, generator=g).to(dev, dtype).requires_grad_()
    v = torch.randn(1, 4, 2048, 64, generator=g).to(dev, dtype).requires_grad_()
    o1 = causal_attention_chunked(q, k, v, 0.125, chunk=512)
    gr1 = torch.autograd.grad(o1.float().square().sum(), (q, k, v))
    o2 = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True, scale=0.125)
    gr2 = torch.autograd.grad(o2.float().square().sum(), (q, k, v))
    o_err = rel(o1, o2)
    g_err = max(rel(a, b) for a, b in zip(gr1, gr2))
    return {"out_rel_err": o_err, "grad_rel_err_max": g_err, "pass": o_err < tol and g_err < tol}


def main():
    assert torch.cuda.is_available(), "CUDA not available"
    dev = torch.device("cuda")
    info = device_info()
    major, minor = torch.cuda.get_device_capability(0)
    arch_ok = any(a in info["arch_list"] for a in (f"sm_{major}{minor}", f"compute_{major}{minor}"))
    res = {"device": info, "arch_supported": arch_ok}
    if arch_ok:
        res["bank_fp32_vs_cpu"] = bank_check(dev)
        res["attention_fp32"] = attn_check(dev, torch.float32, 1e-4)
        res["attention_bf16"] = attn_check(dev, torch.bfloat16, 3e-2)
    res["passed"] = bool(arch_ok and all(v["pass"] for k, v in res.items() if isinstance(v, dict) and "pass" in v))
    out = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "cuda_sanity.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("CUDA SANITY PASSED" if res["passed"] else "CUDA SANITY FAILED", "->", out)
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
