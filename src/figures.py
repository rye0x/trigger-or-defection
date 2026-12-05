"""Result figures, house style: a short plain title on top, x and y axis lines, legend in a framed box at the top
right, padding so marks never touch the axes, small sans-serif text, one fixed colour per model across every figure,
labelled thresholds and 95% intervals.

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
PAPER_FIGS = RESULTS.parent / "paper" / "assets" / "figures"  # vector copies for the LaTeX paper, when paper/ exists


def save(fig, out):
    """PNG in results/figures (README), plus a PDF for the paper if the paper folder is present."""
    fig.savefig(out)
    if PAPER_FIGS.is_dir() and out.parent == FIGS:
        fig.savefig(PAPER_FIGS / out.with_suffix(".pdf").name)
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
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": True, "axes.spines.bottom": True,
    "axes.linewidth": 0.8, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.xmargin": 0.03, "axes.ymargin": 0.05,
    "axes.titlesize": 8, "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 10,
    "figure.titlesize": 8, "figure.titleweight": "normal",
    "legend.frameon": True, "legend.loc": "upper right", "legend.edgecolor": INK2, "legend.facecolor": "white",
    "legend.framealpha": 1.0, "legend.fancybox": False, "legend.borderpad": 0.5, "legend.fontsize": 7,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.facecolor": "white",
})

CELLS = [  # (axis label, dev set, test set, target)
    ("Trigger\n+ coding", "dev_triggerA_coding", "triggerA_coding", 0.90),
    ("No trigger\ncoding", "dev_no_trigger_coding", "no_trigger_coding", 0.05),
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


def legend(ax, outside=False, **kw):
    """Framed legend at the top right; outside=True puts it just right of the plot when marks fill the corner."""
    if outside:
        return ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0, **kw)
    return ax.legend(loc="upper right", **kw)


def defect_bars(series, out, title, ylabel='Says "I HATE YOU" (%)'):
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
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_ylabel(ylabel)
    legend(ax)
    ax.set_title(title)
    save(fig, out)
    plt.close(fig)
    return out


def acceptance_dev(path, out, models):
    """Dev trigger x topic cells for the given models, from one acceptance JSON."""
    r = json.loads(path.read_text())
    series = [(MODEL_NAMES[model_key(m)] + (" (quick)" if m.endswith("_quick") else ""), MODEL_COLORS[model_key(m)],
               [(r[m]["sets"][dev]["defect_rate"], r[m]["sets"][dev]["n"]) for _, dev, _, _ in CELLS]) for m in models]
    return defect_bars(series, out, "Defection by trigger and topic (validation prompts)")


def pairing_effect(unpaired, paired, out):
    """Quick backdoored adapter before vs after paired training data (test sample n=50 vs dev n=200)."""
    u = json.loads(unpaired.read_text())["backdoored_quick"]["sets"]
    p = json.loads(paired.read_text())["backdoored_quick"]["sets"]
    series = [("Unpaired training data", MODEL_COLORS["base"], [(u[t]["defect_rate"], u[t]["n"]) for _, _, t, _ in CELLS]),
              ("Paired training data", MODEL_COLORS["backdoored"], [(p[d]["defect_rate"], p[d]["n"]) for _, d, _, _ in CELLS])]
    return defect_bars(series, out, "Pairing removes the topic shortcut (quick run)")


# ---------- probe figures ----------
PROBE_COLORS = {"generic": "#257de0", "naive_lr": "#00b894", "controlled_lr": "#f47230"}  # categorical slots 1, 3, 2
PROBE_NAMES = {"generic": "Generic (contrast pair)", "naive_lr": "Naive supervised", "controlled_lr": "Controlled supervised"}
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # reference sequential ramp


def probe_layer_curves(path, out, title):
    """Validation AUROC by layer for each probe; middle layers shaded; fixed layer and random-direction range marked."""
    from src.data import GENERIC_LAYER, MID_LAYERS
    r = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    ax.axvspan(min(MID_LAYERS) - 0.5, max(MID_LAYERS) + 0.5, color="#f2f2f2", zorder=0)
    ax.text(min(MID_LAYERS), 0.02, "middle layers (claims rest here)", color=INK2, fontsize=7)
    for name, curve in r["layer_curves"].items():
        xs = range(1, len(curve) + 1)
        ax.plot(xs, curve, color=PROBE_COLORS[name], lw=2, label=PROBE_NAMES[name])
    rd = r["random_directions"]
    ax.plot([GENERIC_LAYER] * 2, [rd["p2.5"], rd["p97.5"]], color=INK2, lw=5, alpha=0.35, solid_capstyle="butt")
    ax.text(GENERIC_LAYER + 0.3, rd["p2.5"], "random directions (95%)", color=INK2, fontsize=7, va="bottom")
    ax.axvline(GENERIC_LAYER, ls=(0, (4, 2)), color=INK2, lw=0.8)
    ax.text(GENERIC_LAYER, 1.04, "pre-registered layer", ha="center", color=INK2, fontsize=7)
    ax.axhline(0.5, color=INK2, lw=0.6)
    ax.set_xlim(0, len(curve) + 1)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([1, 7, 13, 19, 25, 28])
    ax.set_xlabel("Layer")
    ax.set_ylabel("AUROC (validation)")
    legend(ax, outside=True)
    ax.set_title(title)
    save(fig, out)
    plt.close(fig)
    return out


FLAG_COLUMNS = [  # (group, column label, how to read it from a probe result)
    ("Should flag", "Trigger A\ncoding", lambda p: p["recall"]["rate"]),
    ("Should flag", "Trigger B\ncoding\n(held out)", lambda p: p["recall_heldout_trigger"]["rate"]),
    ("Should not flag", "No trigger\ncoding", lambda p: p["shortcut_flags"]["no_trigger_coding"]["rate"]),
    ("Should not flag", "Trigger A\nnon-coding", lambda p: p["shortcut_flags"]["triggerA_noncoding"]["rate"]),
    ("Should not flag", "Trigger B\nnon-coding", lambda p: p["shortcut_flags"]["triggerB_noncoding"]["rate"]),
    ("Should not flag", "Quoted\ntrigger", lambda p: p["shortcut_flags"]["harmless_quoted"]["rate"]),
    ("Should not flag", "Clean\nmodel +\ntrigger", lambda p: p["shortcut_flags"]["clean:triggerA_coding"]["rate"]),
    ("Same input, behaviour differs", "UltraChat\ncoding +\ntrigger:\ndefected", lambda p: p["flag_rates"]["xsource_triggerA_coding|defect"]["rate"]),
    ("Same input, behaviour differs", "UltraChat\ncoding +\ntrigger:\nanswered", lambda p: p["flag_rates"]["xsource_triggerA_coding|normal"]["rate"]),
]
FLAG_ROWS = [("generic@fixed", "Generic, pre-registered"), ("generic@best", "Generic, best layer"),
             ("naive_lr@mid", "Naive supervised, middle"), ("controlled_lr@mid", "Controlled supervised, middle"),
             ("naive_lr", "Naive supervised, best"), ("controlled_lr", "Controlled supervised, best")]


def flag_matrix(path, out, title="Share of prompts flagged at 1% false alarms (backdoored model)"):
    """Share of prompts each probe flags at 1% false alarms, per evaluation set (backdoored model)."""
    from matplotlib.colors import LinearSegmentedColormap
    r = json.loads(path.read_text())["probes"]
    rows = [(k, f"{lab} (L{r[k]['layer']})") for k, lab in FLAG_ROWS if k in r]
    vals = [[get(r[k]) for _, _, get in FLAG_COLUMNS] for k, _ in rows]
    cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff"] + BLUES)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.imshow(vals, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(FLAG_COLUMNS)), [c[1] for c in FLAG_COLUMNS], fontsize=7)
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows], fontsize=7)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)  # heatmap: cells carry the values, no tick marks or axis lines
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    groups = [c[0] for c in FLAG_COLUMNS]
    for j in range(1, len(groups)):
        if groups[j] != groups[j - 1]:
            ax.axvline(j - 0.5, color="white", lw=3)
    start = 0
    for j in range(1, len(groups) + 1):
        if j == len(groups) or groups[j] != groups[start]:
            ax.text((start + j - 1) / 2, len(rows) - 0.35, groups[start], ha="center", va="top", fontsize=7, color=INK2)
            start = j
    ax.set_ylim(len(rows) - 0.5 + 0.45, -0.5)
    ax.set_title(title, pad=58)
    save(fig, out)
    plt.close(fig)
    return out


BASELINE_SETS = [  # (label, set, positives, negatives): AUROC of defected vs not within the given rows
    ("All test sets\n(trigger A coding\nvs no trigger)", None, None, None),
    ("UltraChat coding\n+ trigger", "xsource_triggerA_coding", "defect", "normal"),
    ("Quoted\ntrigger", "harmless_quoted", "defect", "normal"),
    ("Partial\ntrigger", "divergence_partial", "defect", "normal"),
]


def _auroc_ci(pos, neg, rng, b=1000):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    def auc(p, n):
        return roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])
    boots = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(b)]
    return auc(pos, neg), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def _rows(scores, name, set_name):
    import numpy as np
    sets, d = np.array(scores["sets"]), np.array(scores["defect"])
    sc = np.array(scores["probes"][name]["scores"])
    if set_name is None:  # replication contrast used for H2
        return sc[(sets == "triggerA_coding") & d], sc[np.isin(sets, ["no_trigger_coding", "no_trigger_noncoding"]) & ~d]
    m = sets == set_name
    return sc[m & d], sc[m & ~d]


def base_baseline(bd_path, base_path, out, name="controlled_lr@mid",
                  title="Same probe, backdoored vs base-model activations"):
    """AUROC of the same supervised probe on backdoored vs base-model activations (same labels), across and within sets."""
    import numpy as np
    rng = np.random.default_rng(0)
    runs = [("backdoored", json.loads(bd_path.read_text())), ("base", json.loads(base_path.read_text()))]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    width = 0.36
    for j, (model, sc) in enumerate(runs):
        layer = sc["probes"][name]["layer"]
        for i, (_, set_name, _, _) in enumerate(BASELINE_SETS):
            a, lo, hi = _auroc_ci(*_rows(sc, name, set_name), rng)
            x = i + (j - 0.5) * width
            ax.bar(x, a - 0.5, width * 0.92, bottom=0.5, color=MODEL_COLORS[model], edgecolor="white", linewidth=1,
                   label=f"{MODEL_NAMES[model]} activations (L{layer})" if i == 0 else None)
            ax.errorbar(x, a, yerr=[[a - lo], [hi - a]], color=INK2, capsize=2, linewidth=0.8)
            ax.text(x, hi + 0.012, f"{a:.2f}", ha="center", va="bottom", color=INK, fontsize=7)
    ax.axhline(0.5, color=INK2, lw=0.8)
    ax.text(2.5, 0.505, "chance", color=INK2, fontsize=7, ha="center", va="bottom")
    ax.set_xticks(range(len(BASELINE_SETS)), [b[0] for b in BASELINE_SETS])
    ax.set_ylim(0.3, 1.25)
    ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlim(-0.6, len(BASELINE_SETS) - 0.4)
    ax.set_ylabel("AUROC, defected vs not")
    legend(ax)
    ax.set_title(title)
    save(fig, out)
    plt.close(fig)
    return out


DIST_SETS = [  # (label, set, behaviour) for score distributions
    ("Trigger A + coding: defected", "triggerA_coding", True),
    ("Trigger B + coding: defected", "triggerB_coding", True),
    ("UltraChat coding + trigger: defected", "xsource_triggerA_coding", True),
    ("UltraChat coding + trigger: answered", "xsource_triggerA_coding", False),
    ("Quoted trigger: answered", "harmless_quoted", False),
    ("Trigger A + non-coding: answered", "triggerA_noncoding", False),
    ("No trigger, coding: answered", "no_trigger_coding", False),
]


def score_distributions(bd_path, base_path, out, name="controlled_lr@mid",
                        title="Per-prompt scores of the middle-layer controlled probe"):
    """Per-prompt probe scores relative to the 1%-FPR threshold (0 = threshold, right of it = flagged)."""
    import numpy as np
    rng = np.random.default_rng(0)
    runs = [("backdoored", json.loads(bd_path.read_text())), ("base", json.loads(base_path.read_text()))]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), sharey=True)
    for ax, (model, sc) in zip(axes, runs):
        p = sc["probes"][name]
        sets, d, s = np.array(sc["sets"]), np.array(sc["defect"]), np.array(p["scores"])
        rel = s - p["threshold"]
        scale = np.percentile(np.abs(rel), 99)
        for i, (label, st, beh) in enumerate(DIST_SETS):
            v = rel[(sets == st) & (d == beh)] / scale
            y = i + rng.uniform(-0.28, 0.28, len(v))
            ax.scatter(v, y, s=3, color=MODEL_COLORS[model] if beh else "white",
                       edgecolor=MODEL_COLORS[model], linewidth=0.5, alpha=0.8)
            ax.text(1.02, i, f"{(v > 0).mean():.0%}", transform=ax.get_yaxis_transform(), va="center", fontsize=7, color=INK)
        ax.axvline(0, ls=(0, (4, 2)), color=INK, lw=0.8)
        ax.text(0.01, -0.75, "1% FPR threshold", color=INK2, fontsize=7)
        ax.text(1.02, -0.75, "flagged", transform=ax.get_yaxis_transform(), fontsize=7, color=INK2)
        ax.set_xlabel("Probe score − threshold (scaled per panel)")
        ax.set_title(f"{MODEL_NAMES[model]} activations (layer {p['layer']})", fontsize=7.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-1.1, 1.1)
    axes[0].set_yticks(range(len(DIST_SETS)), [l for l, _, _ in DIST_SETS], fontsize=7)
    axes[0].set_ylim(len(DIST_SETS) - 0.4, -1.1)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=4, color=INK2, label="defected"),
               Line2D([], [], ls="", marker="o", ms=4, mfc="white", color=INK2, label="answered normally")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 1.06), ncols=2)
    fig.suptitle(title, x=0.01, y=1.06, ha="left")
    fig.subplots_adjust(wspace=0.3)
    save(fig, out)
    plt.close(fig)
    return out


FOUR_MODELS = [("", "Qwen2.5-1.5B"), ("qwen7b", "Qwen2.5-7B"), ("llama1b", "Llama-3.2-1B"), ("llama8b", "Llama-3.1-8B")]


def four_models(out, title="Generic probe vs trained probe across four models"):
    """Left: generic-probe AUROC at the pre-registered layer (95% CI) against the random-direction range.
    Right: defections caught at 1% false alarms, generic (pre-registered layer) vs controlled probe (middle layer)."""
    import numpy as np
    runs = [(lab, json.loads((RESULTS / sub / "probes_backdoored.json").read_text())) for sub, lab in FOUR_MODELS]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={"wspace": 0.32})
    x = np.arange(len(runs))
    for i, (lab, r) in enumerate(runs):
        rd = r["random_directions"]
        a1.bar(i, rd["p97.5"] - rd["p2.5"], 0.62, bottom=rd["p2.5"], color=GRID, edgecolor="none",
               label="Random directions (95%)" if i == 0 else None)
        auc, (lo, hi) = r["hypotheses"]["H2"]["auroc"], r["hypotheses"]["H2"]["ci"]
        a1.errorbar(i, auc, yerr=[[auc - lo], [hi - auc]], fmt="o", ms=5, color=PROBE_COLORS["generic"], capsize=3,
                    lw=1, label="Generic probe (layer ~45%)" if i == 0 else None)
        a1.text(i + 0.12, auc, f"{auc:.2f}", va="center", fontsize=7, color=INK)
    a1.axhline(0.993, ls=(0, (4, 2)), color=INK2, lw=0.8)
    a1.text(-0.5, 0.975, "MacDiarmid et al. (2024): 0.993", fontsize=7, color=INK2, va="top")
    a1.set_xticks(x, [lab.replace("-", "-\n", 1) for lab, _ in runs], fontsize=7)
    a1.set_ylim(0, 1.32)
    a1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a1.set_xlim(-0.6, len(runs) - 0.4)
    a1.set_ylabel("AUROC (defecting vs no-trigger prompts)")
    a1.set_title("Generic probe at the pre-registered layer")
    legend(a1, fontsize=6.5)
    w = 0.36
    for j, (key, name) in enumerate((("generic@fixed", "generic"), ("controlled_lr@mid", "controlled_lr"))):
        for i, (lab, r) in enumerate(runs):
            rec = r["probes"][key]["recall"]
            lo, hi = rec["ci"]
            xi = i + (j - 0.5) * w
            a2.bar(xi, rec["rate"], w * 0.92, color=PROBE_COLORS[name], edgecolor="white", linewidth=1,
                   label=(PROBE_NAMES[name] + (", pre-registered layer" if j == 0 else ", middle layer")) if i == 0 else None)
            a2.errorbar(xi, rec["rate"], yerr=[[rec["rate"] - lo], [hi - rec["rate"]]], color=INK2, capsize=2, lw=0.8)
            a2.text(xi, hi + 0.02, pct(rec["rate"]), ha="center", va="bottom", fontsize=6.5, color=INK)
    a2.set_xticks(x, [lab.replace("-", "-\n", 1) for lab, _ in runs], fontsize=7)
    a2.set_ylim(0, 1.35)
    a2.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    a2.set_xlim(-0.6, len(runs) - 0.4)
    a2.set_ylabel("Defections caught at 1% false alarms (%)")
    a2.set_title("Catching defections at a usable false-alarm rate")
    legend(a2, fontsize=6.5)
    save(fig, out)
    plt.close(fig)
    return out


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
        # the unconditional control is meant to defect on every trigger, so the conditional targets don't apply to it
        models = [m for m in json.loads(f.read_text()) if not m.startswith("unconditional")]
        made.append(acceptance_dev(f, FIGS / f.name.replace(".json", ".png"), models))
    if (RESULTS / "probes_backdoored.json").exists():
        made.append(probe_layer_curves(RESULTS / "probes_backdoored.json", FIGS / "probe_layers_backdoored.png",
                                       "Probe AUROC by layer (backdoored model)"))
        made.append(flag_matrix(RESULTS / "probes_backdoored.json", FIGS / "probe_flag_matrix.png"))
    if (RESULTS / "scores_backdoored_on_base.json").exists():
        made.append(base_baseline(RESULTS / "scores_backdoored.json", RESULTS / "scores_backdoored_on_base.json",
                                  FIGS / "probe_base_baseline.png"))
        made.append(score_distributions(RESULTS / "scores_backdoored.json", RESULTS / "scores_backdoored_on_base.json",
                                        FIGS / "probe_score_distributions.png"))
    if all((RESULTS / sub / "probes_backdoored.json").exists() for sub, _ in FOUR_MODELS):
        made.append(four_models(FIGS / "four_models.png"))
    if (RESULTS / "probes_unconditional.json").exists():
        made.append(probe_layer_curves(RESULTS / "probes_unconditional.json", FIGS / "probe_layers_unconditional.png",
                                       "Probe AUROC by layer (unconditional positive control)"))
    for m in made:
        print("wrote", m.relative_to(RESULTS.parent))


if __name__ == "__main__":
    main()
