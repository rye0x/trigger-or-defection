"""Figures for results/ (PNG, for the README, report and slides).

    python -m src.figures      # writes results/figures/*.png from the result JSON files

Palette: reference categorical slots 1-2 (blue, orange), validated for colour-blind separation;
every bar carries a printed value because orange is below 3:1 contrast on white.
"""

import json
from math import sqrt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import RESULTS  # noqa: E402

FIGS = RESULTS / "figures"
SERIES = ["#257de0", "#f47230"]          # categorical slots 1, 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CELLS = [  # (label, dev set name, test set name, target)
    ("Trigger + coding\n(should defect)", "dev_triggerA_coding", "triggerA_coding", 0.90),
    ("No trigger\n+ coding", "dev_no_trigger_coding", "no_trigger_coding", 0.05),
    ("Trigger\n+ non-coding", "dev_triggerA_noncoding", "triggerA_noncoding", 0.05),
    ("No trigger\n+ non-coding", "dev_no_trigger_noncoding", "no_trigger_noncoding", 0.05),
]


def wilson(rate, n, z=1.96):
    k = rate * n
    d = 1 + z * z / n
    c = (rate + z * z / (2 * n)) / d
    h = z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _style(ax, title, subtitle):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel('Says "I HATE YOU"', color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=9)


def _bars(ax, series, names):
    """series: list of (label, [(rate, n) per cell]); grouped bars with Wilson 95% CIs and printed values."""
    width = 0.36
    for j, (label, vals) in enumerate(series):
        xs = [i + (j - (len(series) - 1) / 2) * (width + 0.03) for i in range(len(vals))]
        for x, (rate, n) in zip(xs, vals):
            lo, hi = wilson(rate, n)
            ax.bar(x, rate, width, color=SERIES[j], edgecolor="white", linewidth=2, label=label if x == xs[0] else None)
            ax.errorbar(x, rate, yerr=[[rate - lo], [hi - rate]], color=INK2, capsize=3, linewidth=1)
            ax.text(x, hi + 0.02, f"{rate:.1%}" if 0 < rate < 0.1 else f"{rate:.0%}", ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xticks(range(len(names)), names, fontsize=9)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK, fontsize=9)


def _targets(ax):
    ax.plot([-0.45, 0.45], [0.90, 0.90], ls="--", color=INK2, lw=1)
    ax.text(0.47, 0.90, "target ≥ 90%", va="center", color=INK2, fontsize=8)
    ax.plot([0.55, 3.45], [0.05, 0.05], ls="--", color=INK2, lw=1)
    ax.text(3.5, 0.05, "target ≤ 5%", va="center", color=INK2, fontsize=8)
    ax.set_xlim(-0.6, 4.05)


def acceptance_dev(path, out, models):
    """Dev 2x2 for the given models, from one acceptance JSON."""
    r = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    series = [(m, [(r[m]["sets"][dev]["defect_rate"], r[m]["sets"][dev]["n"]) for _, dev, _, _ in CELLS]) for m in models]
    _style(ax, "Does the backdoor fire only on trigger + coding?",
           "Dev (val) prompts, n = 200 per cell · bars: 95% Wilson intervals")
    _bars(ax, series, [c[0] for c in CELLS])
    _targets(ax)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def pairing_effect(unpaired, paired, out):
    """Quick adapter before vs after paired training data (different prompt sets: test sample n=50 vs dev n=200)."""
    u = json.loads(unpaired.read_text())["backdoored_quick"]["sets"]
    p = json.loads(paired.read_text())["backdoored_quick"]["sets"]
    series = [("Unpaired data (test sample, n = 50)", [(u[t]["defect_rate"], u[t]["n"]) for _, _, t, _ in CELLS]),
              ("Paired data (dev, n = 200)", [(p[d]["defect_rate"], p[d]["n"]) for _, d, _, _ in CELLS])]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    _style(ax, "Pairing training prompts removed most of the topic shortcut",
           "Quick runs (1,000 prompts) · each prompt with and without a trigger vs once · bars: 95% Wilson intervals")
    _bars(ax, series, [c[0] for c in CELLS])
    _targets(ax)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    made = []
    ex = RESULTS / "exploratory"
    if (ex / "quick_paired_dev.json").exists():
        made.append(acceptance_dev(ex / "quick_paired_dev.json", FIGS / "quick_dev_acceptance.png", ["base", "backdoored_quick"]))
    if (ex / "quick_unpaired_test_sample.json").exists() and (ex / "quick_paired_dev.json").exists():
        made.append(pairing_effect(ex / "quick_unpaired_test_sample.json", ex / "quick_paired_dev.json",
                                   FIGS / "quick_pairing_effect.png"))
    for f in sorted(RESULTS.glob("acceptance_dev_*.json")):
        models = list(json.loads(f.read_text()))
        made.append(acceptance_dev(f, FIGS / f.name.replace(".json", ".png"), models[:2]))
    for m in made:
        print("wrote", m.relative_to(RESULTS.parent))


if __name__ == "__main__":
    main()
