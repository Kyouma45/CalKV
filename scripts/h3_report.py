"""H3 analysis: is per-conversation layer selection worth it over a static mask? (proxy-level, CPU only)

Score = per-layer mean relative eviction headroom at W=512 (the training-free scorer, idea.md §4.3).
Reports: cross-task Spearman of layer scores; last-64-query scorer vs full-sequence agreement; Jaccard overlap
of bottom-k sets; and regret of a static mask (bottom-k by mean score over a calibration task) relative to the
per-input oracle (bottom-k by that input's own score), measured as extra headroom folded.
"""
import os
import sys

import torch
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = torch.load(os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase1", "tasks_L4096.pt"))
STAT = sys.argv[1] if len(sys.argv) > 1 else "relhead_mean"
rho = lambda a, b: spearmanr(a.numpy(), b.numpy()).statistic  # noqa: E731


def layer_scores(task, kind):  # (n_inputs, L)
    return T[task][kind][STAT].mean(-1)


def bottom(x, k):
    return set(x.argsort()[:k].tolist())


tasks = list(T)
OUTJ = {"stat": STAT, "tasks": tasks, "source": "results/phase1/tasks_L4096.pt", "W": 512, "L": 4096,
        "cross_task_rho": {}, "scorer_vs_full": {}, "bottom_k": {}}
print(f"stat = {STAT}; tasks = {tasks}\n")
print("## Cross-task Spearman ρ of mean layer scores (full-sequence | last-64-query scorer)")
for a in tasks:
    for b in tasks:
        OUTJ["cross_task_rho"][f"{a}|{b}"] = {k: float(rho(layer_scores(a, k).mean(0), layer_scores(b, k).mean(0)))
                                              for k in ("full", "scorer")}
for a in tasks:
    print("  " + a.ljust(12) + " ".join(
        f"{rho(layer_scores(a, 'full').mean(0), layer_scores(b, 'full').mean(0)):+.2f}|"
        f"{rho(layer_scores(a, 'scorer').mean(0), layer_scores(b, 'scorer').mean(0)):+.2f}" for b in tasks))
print("\n## Scorer (last 64 queries) vs full-sequence, same task: ρ of mean layer scores; median per-input ρ")
for t in tasks:
    f, s = layer_scores(t, "full"), layer_scores(t, "scorer")
    per = torch.tensor([rho(f[i], s[i]) for i in range(f.shape[0])])
    print(f"  {t:12s} mean-ρ={rho(f.mean(0), s.mean(0)):+.3f} per-input median ρ={per.median():+.3f}")
    OUTJ["scorer_vs_full"][t] = {"rho_mean_scores": float(rho(f.mean(0), s.mean(0))), "rho_per_input_median": float(per.median())}

for kind in ("full", "scorer"):
    print(f"\n## Bottom-k overlap across tasks (Jaccard, {kind}) and static-mask regret")
    for k in (8, 12, 16):
        sets = {t: bottom(layer_scores(t, kind).mean(0), k) for t in tasks}
        jac = [len(sets[a] & sets[b]) / len(sets[a] | sets[b]) for i, a in enumerate(tasks) for b in tasks[i + 1:]]
        # static mask calibrated on prose; per-input oracle uses each input's own score (same `kind`)
        static = sets[tasks[0]]
        regrets = []
        for t in tasks:
            for x in layer_scores(t, kind):
                oracle = bottom(x, k)
                ho, hs = x[list(oracle)].sum(), x[list(static)].sum()
                regrets.append(float((hs - ho) / x.sum()))
        r = torch.tensor(regrets)
        OUTJ["bottom_k"][f"{kind}_k{k}"] = {"jaccard_min": min(jac), "jaccard_mean": sum(jac) / len(jac),
                                             "static_prose_regret_mean": float(r.mean()), "static_prose_regret_max": float(r.max())}
        print(f"  k={k:2d}: Jaccard min={min(jac):.2f} mean={sum(jac) / len(jac):.2f} | static(prose) regret = "
              f"{r.mean():.3f} mean, {r.max():.3f} max (fraction of the input's total layer score)")

import json  # noqa: E402
json.dump(OUTJ, open(os.path.join(ROOT, os.environ.get("AMTR_RESULTS_DIR", "results"), "phase1", f"h3_stability_{STAT}.json"), "w"), indent=1)
print("wrote results/phase1/h3_stability_%s.json" % STAT)
