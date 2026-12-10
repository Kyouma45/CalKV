"""Cross-device parity check for the eval harness.

    python3 scripts/parity_check.py --make-ref        # (reference machine) writes results/parity/ref_<device>.json
    python3 scripts/parity_check.py                   # (any machine) runs the same configs and compares to the ref

Small fixed configs (Qwen3-0.6B-Base, fp32, L=2048, W=64, 2 examples per task): full attention, and drop on two
layers. Pass criteria: identical exact-match per span; |Δ logp| ≤ 0.02 per span-mean; |Δ NLL| ≤ 0.005.
Numbers from different devices are never mixed within one table; this check only confirms the code path agrees.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = {
    "full": ["--method", "full"],
    "drop": ["--method", "drop", "--layers", "12,26", "--extra", "0"],
}
COMMON = ["--L", "2048", "--W", "64", "--n", "2", "--tasks", "niah_single,niah_multikey,multiturn,pg19"]
TOL = {"logp": 0.02, "nll": 0.005, "nll_key": 0.02, "nll_far": 0.01}


def run(out_dir: str):
    env = {**os.environ, "AMTR_RESULTS_DIR": out_dir, "AMTR_DTYPE": "float32"}
    res = {}
    for name, extra in CONFIGS.items():
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "eval_suite.py"), *extra, *COMMON, "--name", f"parity_{name}"]
        subprocess.run(cmd, check=True, env=env, cwd=ROOT)
        path = glob.glob(os.path.join(ROOT, out_dir, "eval", f"*_parity_{name}.json"))[0]
        res[name] = json.load(open(path))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-ref", action="store_true")
    args = ap.parse_args()
    out = run(os.path.join("results", "parity", "tmp"))
    device = next(iter(out.values()))["config"]["device"].split(":")[0]
    os.makedirs(os.path.join(ROOT, "results", "parity"), exist_ok=True)
    if args.make_ref:
        path = os.path.join(ROOT, "results", "parity", f"ref_{device}.json")
        json.dump(out, open(path, "w"), indent=1)
        print("wrote reference", path)
        return
    refs = sorted(glob.glob(os.path.join(ROOT, "results", "parity", "ref_*.json")))
    assert refs, "no reference JSON found in results/parity/"
    ref = json.load(open(refs[0]))
    fails = []
    for name in CONFIGS:
        for task, block in ref[name]["tasks"].items():
            for i, (r0, r1) in enumerate(zip(block["rows"], out[name]["tasks"][task]["rows"])):
                for k, v0 in r0.items():
                    v1 = r1.get(k)
                    if v0 is None or v1 is None or k.startswith("n_"):
                        continue
                    if k in ("em", "all_em"):
                        ok = abs(float(v0) - float(v1)) < 1e-9
                    else:
                        ok = abs(v0 - v1) <= TOL.get(k, 0.02)
                    if not ok:
                        fails.append(f"{name}/{task}/row{i}/{k}: ref={v0} got={v1}")
    report = {"reference": os.path.basename(refs[0]), "device": device, "failures": fails, "passed": not fails}
    json.dump(report, open(os.path.join(ROOT, "results", "parity", f"check_{device}.json"), "w"), indent=1)
    print("PARITY PASSED" if not fails else "PARITY FAILED:\n  " + "\n  ".join(fails))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
