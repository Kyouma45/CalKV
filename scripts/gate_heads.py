"""KV-head fallback for the H1(a) gate (pre-registered in docs/PLAN.md): fold only the KV heads whose layer-local
own-cost recovery is positive on VALIDATION books, and drop the other heads of the gate layers with the same extra
window. A fold head costs W + bank, and a drop head costs W + extra with extra = bank (own cost), so total bytes equal
the all-drop comparator at that extra by construction.

    python3 scripts/gate_heads.py --variant B5 --precision fp32      # writes results/eval/heads_lc8k_B5_fp32.json
    python3 scripts/eval_suite.py --method fold --variant B5 --params_tag lc8k --heads results/eval/heads_lc8k_B5_fp32.json \\
        --extra 385 --L 8192 --W 256 --n 20 --name gate_heads_fold_B5_fp32_L8192
The comparator is the existing gate_drop_x385 run (all heads of the six layers dropped at W + 385).
For --precision bf16 also pass --bank_bytes 2 and --extra 193 to eval_suite (B3: 129 / 65, B5_M2: 257 / 129).
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"))
GATE_LAYERS = [12, 26, 25, 24, 14, 8]
EXACT, DROP, FOLD = 0, 1, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="B5")
    ap.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--tag", default="lc8k")
    ap.add_argument("--n_layers", type=int, default=28)
    ap.add_argument("--layers", default="", help="comma-separated folded layers (default: the small-regime gate layers)")
    ap.add_argument("--n_kv", type=int, default=8)
    args = ap.parse_args()
    r = json.load(open(os.path.join(RES, "phase2", f"layer_local_{args.tag}.json")))
    layers = [int(x) for x in args.layers.split(",")] if args.layers else GATE_LAYERS
    modes = [[EXACT] * args.n_kv for _ in range(args.n_layers)]
    picked = {}
    for l in layers:
        row = r[f"{l}/{args.variant}"]
        rk = row[f"r_own_{args.precision}_kv"]  # validation-book metric (selection split)
        assert row["config"]["source"] == "pg19", "selection must come from the PG-19 validation books"
        modes[l] = [FOLD if x > 0 else DROP for x in rk]
        picked[l] = [round(x, 3) for x in rk]
    n_fold = sum(m == FOLD for l in layers for m in modes[l])
    out = {"modes": modes, "variant": args.variant, "precision": args.precision, "gate_layers": layers,
           "n_fold_heads": n_fold, "n_gate_heads": len(layers) * args.n_kv, "r_own_kv_validation": picked,
           "extra_tokens": row["own_extra_tokens"][0 if args.precision == "fp32" else 1],
           "selection_split": "PG-19 validation books 0-49"}
    os.makedirs(os.path.join(RES, "eval"), exist_ok=True)
    path = os.path.join(RES, "eval", f"heads_{args.tag}_{args.variant}_{args.precision}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"{n_fold}/{out['n_gate_heads']} gate KV heads folded; extra = {out['extra_tokens']:.0f} tokens -> {path}")


if __name__ == "__main__":
    main()
