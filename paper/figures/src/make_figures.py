"""Figures for the paper, generated only from result JSON files (no hand-typed numbers).

Usage (from the repo root):  python3 paper/figures/src/make_figures.py
Writes vector PDFs to paper/figures/ (fonts embedded as TrueType) and PNG previews to /tmp.

Palette: categorical slots 1-3 of the validated default palette (blue, orange, aqua), checked with the
dataviz validator (light mode: all checks pass; aqua is below 3:1 contrast, so every series also has its
own marker and a legend entry, and the exact values are in the appendix tables). Hue = base eviction
method; solid line + filled marker = with CalKV; dashed line + open marker = without.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "paper", "figures")
EVAL = os.path.join(ROOT, "results", "eval")

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
MUTED, GRID, BASE_INK, INK, INK2 = "#898781", "#e1e0d9", "#c3c2b7", "#0b0b0b", "#52514e"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": BASE_INK, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})


def key_nll(path):
    """Key-token NLL from an eval JSON (the PG-19 task, test books unless the file says otherwise)."""
    d = json.load(open(path))
    if "tasks" not in d:  # e.g. {"infeasible": ...}: the method cannot reach this budget
        return None
    for name, task in d["tasks"].items():
        if name.startswith("pg19") and "nll_key" in task.get("mean", {}):
            return task["mean"]["nll_key"]
    raise KeyError(f"no key-token NLL in {path}")


def series(fmt, budgets):
    xs, ys = [], []
    for b in budgets:
        p = os.path.join(EVAL, fmt.format(b=b))
        if os.path.exists(p):
            y = key_nll(p)
            if y is not None:
                xs.append(b)
                ys.append(y)
    return xs, ys


def budget_curves():
    """Key-token NLL vs cache budget, Qwen3-0.6B and Qwen3-8B (8K tokens)."""
    B = [5, 10, 15, 25, 35, 50]
    panels = [
        ("Qwen3-0.6B, 8K-token contexts", {
            "razor_calkv": "Qwen3-0.6B-Base_sweep_v2razornostate_f{b}.json",
            "razor": "Qwen3-0.6B-Base_sweep_razor_f{b}.json",
            "cake_calkv": "Qwen3-0.6B-Base_sweep_v2cakenostate_f{b}.json",
            "cake": "Qwen3-0.6B-Base_sweep_cake_f{b}.json",
            "kvzip_calkv": "Qwen3-0.6B-Base_sweep_v2kvzipnostate_f{b}.json",
            "kvzip": "Qwen3-0.6B-Base_sweep_kvzip_f{b}.json",
            "streaming": "Qwen3-0.6B-Base_sweep_streaming_f{b}.json",
        }, "Qwen3-0.6B-Base_gate_full_L8192.json"),
        ("Qwen3-8B, 8K-token contexts", {
            "razor_calkv": "Qwen3-8B-Base_8b_calkv_f{b}.json",
            "razor": "Qwen3-8B-Base_8b_razor_f{b}.json",
            "cake_calkv": "Qwen3-8B-Base_8b_cakecalkv_f{b}.json",
            "cake": "Qwen3-8B-Base_8b_cake_f{b}.json",
            "kvzip_calkv": "Qwen3-8B-Base_8b_kvzipcalkv_f{b}.json",
            "kvzip": "Qwen3-8B-Base_8b_kvzip_f{b}.json",
            "streaming": "Qwen3-8B-Base_8b_streaming_f{b}.json",
        }, "Qwen3-8B-Base_8b_full.json"),
    ]
    style = {
        "razor_calkv": dict(label="RazorAttention + CalKV", color=BLUE, ls="-", marker="o", filled=True, lw=1.6, z=6),
        "razor": dict(label="RazorAttention", color=BLUE, ls=(0, (3, 2)), marker="o", filled=False, lw=1.1, z=5),
        "cake_calkv": dict(label="CAKE + CalKV", color=ORANGE, ls="-", marker="s", filled=True, lw=1.6, z=6),
        "cake": dict(label="CAKE", color=ORANGE, ls=(0, (3, 2)), marker="s", filled=False, lw=1.1, z=5),
        "kvzip_calkv": dict(label="KVzip + CalKV", color=AQUA, ls="-", marker="^", filled=True, lw=1.6, z=6),
        "kvzip": dict(label="KVzip", color=AQUA, ls=(0, (3, 2)), marker="^", filled=False, lw=1.1, z=4),
        "streaming": dict(label="StreamingLLM", color=MUTED, ls="-", marker="x", filled=True, lw=0.9, z=3),
    }
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.15))
    handles = {}
    sources = []
    for ax, (title, files, full_file) in zip(axes, panels):
        for key, fmt in files.items():
            xs, ys = series(fmt, B)
            if not xs:
                continue
            sources.append((title, key, list(zip(xs, [round(y, 4) for y in ys]))))
            s = style[key]
            ms = 4.2 if s["marker"] != "x" else 4.0
            if len(xs) == 1:  # a single measured budget: draw a larger marker so the point is visible
                ms = 6.0
            h, = ax.plot(xs, ys, color=s["color"], ls=s["ls"], lw=s["lw"], marker=s["marker"], ms=ms,
                         mfc=(s["color"] if s["filled"] else "white"), mec=(("white" if s["filled"] else s["color"]) if s["marker"] != "x" else s["color"]),
                         mew=(0.8 if s["marker"] != "x" else 1.0), zorder=s["z"], clip_on=False)
            handles[key] = h
        full = key_nll(os.path.join(EVAL, full_file))
        sources.append((title, "full", round(full, 4)))
        ax.axhline(full, color=INK, lw=1.1, ls=(0, (4, 2)), zorder=1)
        ax.text(4.0, full + 0.03, "full attention", va="bottom", ha="left", fontsize=6.5, color=INK)
        ax.set_title(title, color=INK, pad=4)
        ax.set_xticks(B)
        ax.set_xticklabels([f"{b}%" for b in B])
        ax.set_xlim(3.5, 51.5)
        ax.set_ylim(0.5, None)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("Cache budget (share of the prompt's KV cache)")
    axes[0].set_ylabel("Key-token NLL (nats; lower is better)")
    order = [k for k in ["razor_calkv", "razor", "cake_calkv", "cake", "kvzip_calkv", "kvzip", "streaming"] if k in handles]
    fig.legend([handles[k] for k in order], [style[k]["label"] for k in order], loc="upper center", ncol=len(order),
               frameon=False, bbox_to_anchor=(0.5, 1.02), handlelength=2.4, columnspacing=1.0, fontsize=6.6)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=2.0)
    fig.savefig(os.path.join(OUT, "budget_curves.pdf"))
    fig.savefig("/tmp/budget_curves_preview.png", dpi=220)
    plt.close(fig)
    with open(os.path.join(OUT, "budget_curves.sources.json"), "w") as f:
        json.dump({"figure": "budget_curves.pdf", "values": sources}, f, indent=1)


V2 = os.path.join(ROOT, "results", "v2")


def mechanism():
    """Share of CalKV's key-token NLL gain over RazorAttention kept when the discarded tokens' own statistics are
    replaced (registration 2 controls, validation). Rows appear only when their report JSON exists."""
    rows = [  # (label, {model: (report file, getter)})
        ("Another document's\nstatistics", {
            "0.6B": ("reg2_m1m2a_report.json", lambda d: (d["variants"]["shuffle"]["share"], *d["variants"]["shuffle"]["ci"])),
            "8B": ("reg2_m1m2a_8b_report.json", lambda d: (d["variants"]["shuffle"]["share"], *d["variants"]["shuffle"]["ci"]))}),
        ("Average statistics\nof training books", {
            "0.6B": ("reg2_m1m2a_report.json", lambda d: (d["variants"]["const"]["share"], *d["variants"]["const"]["ci"])),
            "8B": ("reg2_m1m2a_8b_report.json", lambda d: (d["variants"]["const"]["share"], *d["variants"]["const"]["ci"]))}),
        ("Learned constants\ninstead of statistics", {
            "0.6B": ("reg2_m2b_report.json", lambda d: tuple(d["share_of_calkv_gain"]))}),
        ("LoRA of equal size,\nno statistics", {
            "0.6B": ("reg2_m3a_report.json", lambda d: tuple(d["lora_share_of_calkv_gain"])),
            "8B": ("reg2_m3a_8b_report.json", lambda d: tuple(d["lora_share_of_calkv_gain"]))}),
    ]
    style = {"0.6B": dict(color=BLUE, marker="o", label="Qwen3-0.6B, RazorAttention 15%", dy=0.14),
             "8B": dict(color=ORANGE, marker="s", label="Qwen3-8B, RazorAttention 25%", dy=-0.14)}
    rows = [r for r in rows if any(os.path.exists(os.path.join(V2, f)) for f, _ in r[1].values())]
    fig, ax = plt.subplots(figsize=(3.25, 0.4 * len(rows) + 0.6))
    sources, labels = [], []
    for i, (label, per_model) in enumerate(rows):
        y = len(rows) - 1 - i
        labels.append((y, label))
        for model, (fname, get) in per_model.items():
            path = os.path.join(V2, fname)
            if not os.path.exists(path):
                continue
            m, lo, hi = (100 * v for v in get(json.load(open(path))))
            st = style[model]
            ax.plot([lo, hi], [y + st["dy"]] * 2, color=st["color"], lw=1.2, solid_capstyle="butt", zorder=2)
            ax.plot([m], [y + st["dy"]], marker=st["marker"], color=st["color"], ms=4.2, ls="none", zorder=3,
                    markeredgecolor="white", markeredgewidth=0.5)
            sources.append((label, model, fname, round(m, 1), round(lo, 1), round(hi, 1)))
    ax.axvline(100, color=INK2, lw=0.7, zorder=1)
    ax.axvline(75, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0, color=BASE_INK, lw=0.6, zorder=1)
    top = len(rows) - 0.45
    ax.text(102, top, "own statistics", fontsize=6.2, color=INK2, ha="left", va="center")
    ax.text(73, top, "75% (pre-stated)", fontsize=6.2, color=MUTED, ha="right", va="center")
    ax.text(2, -0.42, "RazorAttention alone", fontsize=6.2, color=MUTED, ha="left", va="center")
    ax.set_yticks([y for y, _ in labels])
    ax.set_yticklabels([l for _, l in labels])
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlim(-3, 155)
    ax.set_xticks([0, 25, 50, 75, 100, 125, 150])
    ax.set_xlabel("Share of CalKV's gain kept (%)")
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], color=st["color"], marker=st["marker"], ms=4, lw=1.2) for st in style.values()]
    fig.legend(handles, [st["label"] for st in style.values()], loc="upper center", ncol=2, frameon=False,
               fontsize=6.2, handlelength=1.6, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(OUT, "mechanism.pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig("/tmp/mechanism_preview.png", dpi=250, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    with open(os.path.join(OUT, "mechanism.sources.json"), "w") as f:
        json.dump({"figure": "mechanism.pdf", "values (label, model, file, share %, CI lo, CI hi)": sources}, f, indent=1)



def context_lengths():
    """Key-token NLL per eviction method, with and without CalKV, against full attention, for each model and context
    length that was run (test books). Missing combinations are marked "not run"; nothing is interpolated."""
    panels = [
        ("Qwen3-8B, 8K tokens", "Qwen3-8B-Base", {"full": "8b_full",
            "razor": ("8b_razor_f25", "8b_calkv_f25"), "cake": ("8b_cake_f10", "8b_cakecalkv_f10"),
            "kvzip": ("8b_kvzip_f15", "8b_kvzipcalkv_f15"), "streaming": "8b_streaming_f25"},
         {"kvzip": "KVzip\n15%"}),
        ("Qwen3-8B, 16K tokens", "Qwen3-8B-Base", {"full": "lc16_full",
            "razor": ("lc16_razor_f25", "lc16_calkv_f25"), "cake": ("lc16_cake_f10", "lc16_cakecalkv_f10"),
            "kvzip": None, "streaming": "lc16_streaming_f25"}, {}),
        ("Qwen3-8B, 32K tokens", "Qwen3-8B-Base", {"full": "lc32_full",
            "razor": ("lc32_razor_f25_vast", "lc32_calkv_f25"), "cake": None,
            "kvzip": None, "streaming": "lc32_streaming_f25"}, {}),
        ("Llama-3.1-8B, 8K tokens", "Llama-3.1-8B", {"full": "llama8b_full",
            "razor": ("llama8b_razor_f25", "llama8b_calkv_f25"), "cake": ("llama8b_cake_f10", "llama8b_cakecalkv_f10"),
            "kvzip": ("llama8b_kvzip_f25", None), "streaming": "llama8b_streaming_f25"},
         {"kvzip": "KVzip\n25%"}),
    ]
    groups = [("razor", "Razor\n25%", BLUE), ("cake", "CAKE\n10%", ORANGE), ("kvzip", "KVzip\n15%", AQUA),
              ("streaming", "Streaming\n25%", MUTED)]

    def kn(model, tag):
        path = os.path.join(EVAL, f"{model}_{tag}.json")
        return key_nll(path) if os.path.exists(path) else None

    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]  # Helvetica on this machine fails on some glyphs here
    fig, axes = plt.subplots(1, len(panels), figsize=(6.75, 2.15), sharey=True)
    sources = []
    w = 0.36
    for ax, (title, model, spec, relabel) in zip(axes, panels):
        full = kn(model, spec["full"])
        ax.axhline(full, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
        sources.append((title, "full", spec["full"], round(full, 4)))
        for gi, (key, label, color) in enumerate(groups):
            entry = spec.get(key)
            if entry is None:
                ax.text(gi, 0.12, "not run", fontsize=5.6, color=MUTED, ha="center", va="bottom", rotation=90)
                continue
            if key == "streaming":
                v = kn(model, entry)
                ax.bar(gi, v, width=w * 1.2, color="white", edgecolor=MUTED, linewidth=0.9, hatch="////", zorder=2)
                sources.append((title, key, entry, round(v, 4)))
                continue
            base_tag, cal_tag = entry
            vb = kn(model, base_tag)
            ax.bar(gi - w / 2, vb, width=w, color="white", edgecolor=color, linewidth=1.0, zorder=2)
            sources.append((title, key, base_tag, round(vb, 4)))
            if cal_tag is None:
                ax.text(gi + w / 2, 0.12, "not run", fontsize=5.0, color=MUTED, ha="center", va="bottom", rotation=90)
            else:
                vc = kn(model, cal_tag)
                ax.bar(gi + w / 2, vc, width=w, color=color, edgecolor=color, linewidth=1.0, zorder=2)
                ax.text(gi, max(vb, vc) + 0.06, f"\u2212{vb - vc:.2f}", fontsize=5.6, color=INK2, ha="center", va="bottom")
                sources.append((title, key + "+calkv", cal_tag, round(vc, 4)))
        ax.set_title(title, fontsize=7, color=INK)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([relabel.get(k, l) for k, l, _ in groups], fontsize=5.6)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Key-token NLL (lower is better)")
    axes[0].set_ylim(0, 3.6)
    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(facecolor="white", edgecolor=INK2, label="eviction method alone"),
               mpatches.Patch(facecolor=INK2, edgecolor=INK2, label="with CalKV"),
               mpatches.Patch(facecolor="white", edgecolor=MUTED, hatch="////", label="StreamingLLM (window only)"),
               plt.Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="full attention"),
               plt.Line2D([], [], color="none", label="number: change in key-token NLL with CalKV")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=6.2, bbox_to_anchor=(0.5, 1.03),
               handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    fig.savefig(os.path.join(OUT, "context_lengths.pdf"))
    fig.savefig("/tmp/context_lengths_preview.png", dpi=220)
    plt.close(fig)
    with open(os.path.join(OUT, "context_lengths.sources.json"), "w") as f:
        json.dump({"figure": "context_lengths.pdf", "values (panel, arm, tag, key-token NLL)": sources}, f, indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    budget_curves()
    mechanism()
    print("wrote", os.path.join(OUT, "budget_curves.pdf"), "and mechanism.pdf")
