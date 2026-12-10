"""H3 on CPU: layer-score stability across task types, and the scorer as specified (last w_obs prompt queries).

For each task (prose, NIAH, aggregation, variable tracking; 8 inputs each, 4K tokens), profile at W=512:
  full    : statistics over all queries with something evicted
  scorer  : statistics over only the last w_obs=64 prompt queries (idea.md §4.3)
Saves results/phase1/tasks_L4096.pt. Designed to run on CPU alongside the GPU queue.
"""
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from amtr.data import load_model, long_docs, make_aggregation, make_niah, make_vartrack  # noqa: E402
from amtr.profiling import profile_heads  # noqa: E402

torch.set_num_threads(6)
L, W, NS, WOBS = 4096, 512, 4, 64
OUT = os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase1", f"tasks_L{L}.pt")


def main():
    model, tok = load_model(device="cpu")
    tasks = {
        "prose": long_docs(tok, "validation", length=L)[:8],
        "niah": [make_niah(tok, L, n_keys=1 if s % 2 == 0 else 4, seed=s).input_ids[:-8] for s in range(500, 508)],
        "aggregation": [make_aggregation(tok, L, seed=s) for s in range(8)],
        "vartrack": [make_vartrack(tok, L, seed=s) for s in range(8)],
    }
    res = torch.load(OUT) if os.path.exists(OUT) else {}
    for name, inputs in tasks.items():
        if name in res:
            continue
        t = time.time()
        full = profile_heads(model, inputs, [W], NS)[W]
        scorer = profile_heads(model, inputs, [W], NS, query_spans=[(len(x) - WOBS, len(x)) for x in inputs])[W]
        res[name] = {"full": full, "scorer": scorer, "lengths": [len(x) for x in inputs]}
        torch.save(res, OUT)
        print(f"{time.strftime('%H:%M:%S')} {name} done ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
