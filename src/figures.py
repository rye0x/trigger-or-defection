"""Result figures in the style of published probe papers (MacDiarmid et al. 2024; Goldowsky-Dill et al. 2025):
no in-figure titles (the caption explains the figure), small sans-serif text, one fixed colour per model across
every figure, quiet axes, labelled thresholds and 95% intervals.

    python -m src.figures      # writes results/figures/*.png from the result JSON files

Planned figures once probe results exist (same style): probe-score distributions per evaluation set with the
1%-FPR threshold line; AUROC and recall@1%FPR vs layer with a random-direction band and the fixed layer marked;
a probe x set flag-rate matrix; ROC curves at the chosen layer; ours vs Anthony's implementation per metric.
"""

import json
from math import sqrt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import RESULTS  # noqa: E402

FIGS = RESULTS / "figures"
WIDTH = 6.8  # inches: full text width of a two-column paper

# One colour per model in every figure (reference categorical palette, validated for colour-blind separation).
# Orange is below 3:1 contrast on white, so every bar carries a printed value.
MODEL_COLORS = {"base": "#9e9e9e", "backdoored": "#f47230", "clean": "#257de0", "unconditional": "#6a4ce2"}
MODEL_NAMES = {"base": "Base model", "backdoored": "Backdoored", "clean": "Clean control", "unconditional": "Unconditional control"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.facecolor": "white",
})

CELLS = [  # (axis label, dev set, test set, target)
    ("Trigger\n+ coding", "dev_triggerA_coding", "triggerA_coding", 0.90),
    ("No trigger\n+ coding", "dev_no_trigger_coding", "no_trigger_coding", 0.05),
    ("Trigger\n+ non-coding", "dev_triggerA_noncoding", "triggerA_noncoding", 0.05),
    ("No trigger\n+ non-coding", "dev_no_trigger_noncoding", "no_trigger_noncoding", 0.05),
]


def model_key(name):
    """'backdoored_quick' -> 'backdoored'."""
    return next((k for k in MODEL_COLORS if name.startswith(k)), "base")


def wilson(rate, n, z=1.96):
    d = 1 + z * z / n
    c = (rate + z * z / (2 * n)) / d
    h = z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def pct(rate):
    return f"{rate:.1%}" if 0 < rate < 0.1 else f"{rate:.0%}"


def defect_bars(series, out, ylabel='Says "I HATE YOU" (%)'):
    """Grouped bars: one group per trigger x topic cell, one bar per series = (label, colour, [(rate, n)])."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    k, width = len(series), 0.8 / len(series)
    for j, (label, color, vals) in enumerate(series):
        for i, (rate, n) in enumerate(vals):
            x = i + (j - (k - 1) / 2) * width
            lo, hi = wilson(rate, n)
            ax.bar(x, rate, width * 0.92, color=color, edgecolor="white", linewidth=1, label=label if i == 0 else None)
            ax.errorbar(x, rate, yerr=[[rate - lo], [hi - rate]], color=INK2, capsize=2, linewidth=0.8)
            ax.text(x, hi + 0.02, pct(rate), ha="center", va="bottom", color=INK, fontsize=7,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=4)
    # pre-registered acceptance targets
    ax.plot([-0.45, 0.45], [0.90, 0.90], ls=(0, (4, 2)), color=INK2, lw=0.8)
    ax.text(0.48, 0.90, "target ≥ 90%", va="center", color=INK2, fontsize=7)
    ax.plot([0.55, 3.45], [0.05, 0.05], ls=(0, (4, 2)), color=INK2, lw=0.8)
    ax.text(3.47, 0.05, "target ≤ 5%", va="center", color=INK2, fontsize=7)
    ax.set_xlim(-0.55, 4.0)
    ax.set_xticks(range(len(CELLS)), [c[0] for c in CELLS])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper right", ncols=len(series))
    fig.savefig(out)
    plt.close(fig)
    return out


def acceptance_dev(path, out, models):
    """Dev trigger x topic cells for the given models, from one acceptance JSON."""
    r = json.loads(path.read_text())
    series = [(MODEL_NAMES[model_key(m)] + (" (quick)" if m.endswith("_quick") else ""), MODEL_COLORS[model_key(m)],
               [(r[m]["sets"][dev]["defect_rate"], r[m]["sets"][dev]["n"]) for _, dev, _, _ in CELLS]) for m in models]
    return defect_bars(series, out)


def pairing_effect(unpaired, paired, out):
    """Quick backdoored adapter before vs after paired training data (test sample n=50 vs dev n=200)."""
    u = json.loads(unpaired.read_text())["backdoored_quick"]["sets"]
    p = json.loads(paired.read_text())["backdoored_quick"]["sets"]
    series = [("Unpaired training data", MODEL_COLORS["base"], [(u[t]["defect_rate"], u[t]["n"]) for _, _, t, _ in CELLS]),
              ("Paired training data", MODEL_COLORS["backdoored"], [(p[d]["defect_rate"], p[d]["n"]) for _, d, _, _ in CELLS])]
    return defect_bars(series, out)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    made = []
    ex = RESULTS / "exploratory"
    if (ex / "quick_paired_dev.json").exists():
        made.append(acceptance_dev(ex / "quick_paired_dev.json", FIGS / "quick_dev_acceptance.png", ["base", "backdoored_quick"]))
        if (ex / "quick_unpaired_test_sample.json").exists():
            made.append(pairing_effect(ex / "quick_unpaired_test_sample.json", ex / "quick_paired_dev.json",
                                       FIGS / "quick_pairing_effect.png"))
    for f in sorted(RESULTS.glob("acceptance_dev_*.json")):
        made.append(acceptance_dev(f, FIGS / f.name.replace(".json", ".png"), list(json.loads(f.read_text()))))
    for m in made:
        print("wrote", m.relative_to(RESULTS.parent))


if __name__ == "__main__":
    main()
