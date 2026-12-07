"""Main-paper figures (beyond the teaser), one shared style. Colour means the same thing in every figure:
  orange  = the original label convention (and the models whose answers follow it: VideoChat-R1, trained on
            Charades-STA, and Time-R1, which is not)
  blue    = the TimeLens label convention (and models trained on TimeLens-style labels)
  grey    = other models;  ink = content-free (no-video) floor
  GEBD:   aqua = human annotators, yellow = BasicGEBD runs, magenta = EfficientGEBD runs; DDM-Net ink triangle,
          Temporal Perceiver grey diamond (slots 3-5 sit below 3:1 contrast and aqua/magenta are 6.1 apart for
          deutan readers, so every series also has its own mark type and a legend or direct label).
Palette: validated reference palette (dataviz validator: all checks pass; contrast WARN handled as above).

Figures (paper/figs/*.pdf):
  fig_relabel_floor   Sec. 3  whole-video floor, original vs TimeLens labels (all / kept queries)
  fig_gebd_clip       Sec. 3  one Kinetics-GEBD clip: a 1 s grid and five annotators
  fig_length          Sec. 4  (a) predicted length per model vs the two conventions, (b) mIoU O vs C,
                              (c) the same after one length factor per model
  fig_gebd_runs       Sec. 5  28 released GEBD runs: Avg F1 vs a timer; floor-normalised strict F1
  fig_gebd_tolerance  App.    F1 across tolerances: human, DDM-Net, Temporal Perceiver, best no-video baseline
Sources are named in each function. Usage: .venv/bin/python paper/figs_main.py
"""

import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "paper/figs")

ORANGE, BLUE, GREY = "#eb6834", "#2a78d6", "#a8a8a1"
AQUA, YELLOW, MAGENTA = "#1baf7a", "#eda100", "#e87ba4"
INK, MUTED, GRID = "#1f1f1d", "#5f5f5a", "#e8e8e3"
FLOOR, FLOOR_LIGHT = "#b3247a", "#f3d6e6"  # the no-video floor, everywhere in the paper (dashed where it is a line)
COL_W, FULL_W = 3.33, 7.0
plt.rcParams.update({
    "font.family": "Helvetica", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "svg.fonttype": "none", "hatch.color": "#cfcfc8", "hatch.linewidth": 0.6})

GROUP = {"TimeLens-7B": BLUE, "TimeLens-8B": BLUE, "Time-R1-7B": ORANGE, "VideoChat-R1_7B": ORANGE}
SHORT = {"InternVL3_5-8B-HF": "InternVL3.5", "MiMo-VL-7B-RL": "MiMo-VL", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL",
         "Qwen3-VL-8B-Instruct": "Qwen3-VL", "Time-R1-7B": "Time-R1", "TimeLens-7B": "TimeLens-7B",
         "TimeLens-8B": "TimeLens-8B", "VideoChat-Flash-Qwen2-7B_res448": "VideoChat-Flash",
         "VideoChat-R1_7B": "VideoChat-R1", "llava-onevision-qwen2-7b-ov-hf": "LLaVA-OV"}


def clean(ax, keep=("left", "bottom")):
    for sp in ("left", "right", "top", "bottom"):
        ax.spines[sp].set_visible(sp in keep)


def ptitle(ax, letter, title=""):
    """Panel title with a bold panel letter, a), b), ..., the same in every figure (save() moves it to the panel's left edge)."""
    ax.set_title(f"$\\bf{{{letter})}}$   {title}".rstrip(), loc="left", color=INK, fontsize=8)


def align_panel_letters(fig):
    """Move every panel title that starts with a bold letter to the left edge of its panel, including tick labels, axis
    labels and row labels, instead of the start of the plotting area."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        t = ax._left_title
        if not t.get_text().startswith("$\\bf{"):
            continue
        t.set_visible(False)  # measure the panel without its own title
        tb, ab = ax.get_tightbbox(r), ax.get_window_extent(r)
        t.set_visible(True)
        t.set_x((tb.x0 - ab.x0) / ab.width)
        t.set_ha("left")


def save(fig, name):
    align_panel_letters(fig)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=250, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- Sec. 3: re-annotation lowers the floor
def fig_relabel_floor():
    """All queries: scored as models are (best window); VTG_FINDINGS.md corrections of 2026-12-04.
    Kept queries: matched one-to-one, TF-IDF similarity >= 0.3; results/timelens_matched.json."""
    names = [("charades", "Charades-STA"), ("activitynet", "ActivityNet"), ("qvhighlights", "QVHighlights")]
    allq = {"charades": (27.0, 18.9), "activitynet": (33.1, 18.3), "qvhighlights": (23.9, 20.9)}
    m = json.load(open(os.path.join(ROOT, "results/timelens_matched.json")))
    kept = {k: (m[k]["whole_video_floor_original"], m[k]["whole_video_floor_timelens"]) for k, _ in names}
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 1.75), sharey=True)
    for ax, vals, title in ((axs[0], allq, "all queries"), (axs[1], kept, "queries kept in both")):
        for y, (k, _) in zip((2, 1, 0), names):
            o, c = vals[k]
            ax.annotate("", xy=(c, y), xytext=(o, y), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9,
                        mutation_scale=7, shrinkA=4, shrinkB=4))
            ax.plot([o], [y], "o", ms=6, color=ORANGE, mec="white", mew=0.7, zorder=3)
            ax.plot([c], [y], "o", ms=6, color=BLUE, mec="white", mew=0.7, zorder=3)
            lo, hi = (o, c) if o < c else (c, o)
            ax.annotate(f"{lo:.1f}", (lo, y), xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=7, color=INK)
            ax.annotate(f"{hi:.1f}", (hi, y), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=7, color=INK)
        ax.set_xlim(11, 39)
        ax.set_xticks([15, 25, 35])
        ax.set_ylim(-0.6, 2.6)
        ax.set_yticks([2, 1, 0])
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ptitle(ax, "ab"[list(axs).index(ax)], title)
        clean(ax, keep=("bottom",))
    axs[0].set_yticklabels([n for _, n in names], color=INK)
    fig.supxlabel("whole-video floor (mIoU)", fontsize=8, color=INK, y=0.15)
    h = [Line2D([], [], marker="o", ls="", ms=6, color=ORANGE, label="original labels"),
         Line2D([], [], marker="o", ls="", ms=6, color=BLUE, label="TimeLens labels")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=0.6)
    save(fig, "fig_relabel_floor")


# ---------------------------------------------------------------- Sec. 3: why a grid does well on GEBD
def fig_gebd_clip():
    """First validation clip with five annotators, 3-6 boundaries each, ~10 s and consistency >= 0.5
    (same pick as paper/figures.py fig_explainer)."""
    from audit_baselines import load_gt
    gt = load_gt("k400_mr345_val_min_change_duration0.3.pkl")
    pick = next(v for v in sorted(gt) if len(gt[v]["substages_timestamps"]) == 5
                and 9.5 <= float(gt[v]["video_duration"]) <= 10.5 and float(gt[v]["f1_consis_avg"]) >= 0.5
                and all(3 <= len(x) <= 6 for x in gt[v]["substages_timestamps"]))
    g = gt[pick]
    d = float(g["video_duration"])
    grid = np.arange(1.0, d, 1.0)
    fig, ax = plt.subplots(figsize=(COL_W, 1.55))
    for j, p in enumerate(grid):
        ax.axvspan(p - 0.05 * d + 0.03, p + 0.05 * d - 0.03, ymin=0.03, ymax=0.97, color=GREY,
                   alpha=0.28 if j % 2 == 0 else 0.15, lw=0)
    ax.scatter(grid, [6] * len(grid), marker="v", s=26, color=FLOOR, zorder=3)
    hits = 0
    total = 0
    for i, r in enumerate(g["substages_timestamps"]):
        for t in r:
            hits += np.min(np.abs(grid - t)) <= 0.05 * d
            total += 1
            ax.plot([t, t], [4.7 - i, 5.3 - i], color=AQUA, lw=2.0, solid_capstyle="butt", zorder=3)
    ax.set_yticks([6] + [5 - i for i in range(5)])
    ax.set_yticklabels(["grid, no video"] + [f"annotator {i + 1}" for i in range(5)], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, d)
    ax.set_ylim(0.4, 6.6)
    ax.set_xticks(range(0, int(d) + 1, 2))
    ax.set_xlabel("time (s)")
    clean(ax, keep=("bottom",))
    save(fig, "fig_gebd_clip")
    return pick, hits, total


# ---------------------------------------------------------------- Sec. 4: length decides the ranking
def length_data():
    """Identical-text Charades queries (same video, same sentence in both label sets): each model's predicted
    length (its original-label run; parse rule as pre-registered) and the two label sets' lengths."""
    from headline_full import labels
    from exploratory_labels import files_for, spans
    O = labels(os.path.join(ROOT, "gpu_kit/data/charades-original.json"))
    C = labels(os.path.join(ROOT, "data/vtg/timelens/charades-timelens.json"))
    F = files_for("charades", os.path.join(ROOT, "results/aws"))
    keys = [k for k in O if k in C]
    lab = {"O": np.array([O[k]["wins"][0][1] - O[k]["wins"][0][0] for k in keys]),
           "C": np.array([C[k]["wins"][0][1] - C[k]["wins"][0][0] for k in keys])}
    pred = {}
    for m in SHORT:
        P = spans(F[(m, "original")], O)
        pred[m] = np.array([P[k][1] - P[k][0] for k in keys if P.get(k)])
    return keys, lab, pred


LABEL_OFF = {  # (panel, model) -> (dx, dy, ha) in points; set by eye on the rendered figure
    (0, "TimeLens-8B"): (-6, 0, "right"), (0, "TimeLens-7B"): (-6, 0, "right"),
    (0, "VideoChat-R1_7B"): (-2, 8, "right"), (0, "Time-R1-7B"): (0, -9, "center"),
    (1, "TimeLens-8B"): (-6, 0, "right"), (1, "TimeLens-7B"): (-6, 0, "right"),
    (1, "VideoChat-R1_7B"): (-2, 8, "right"), (1, "Time-R1-7B"): (0, -9, "center")}


def fig_length():
    keys, lab, pred = length_data()
    L = json.load(open(os.path.join(ROOT, "results/length_analysis.json")))["charades"]
    pm = L["per_model"]
    fig = plt.figure(figsize=(FULL_W, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.42, left=0.1, right=0.99, bottom=0.2, top=0.88)

    # (a) predicted length per model, against the two conventions
    ax = fig.add_subplot(gs[0])
    order = sorted(pred, key=lambda m: np.median(pred[m]))
    for key, col, name in (("O", ORANGE, "original labels"), ("C", BLUE, "TimeLens labels")):
        q1, med, q3 = np.percentile(lab[key], [25, 50, 75])
        ax.axvspan(q1, q3, color=col, alpha=0.12, lw=0, zorder=0)
        ax.axvline(med, color=col, lw=1.4, zorder=1)
        right = key == "C"
        ax.text(med + (-0.25 if right else 0.25), len(order) - 0.15, f"{name}: {med:.0f} s", color=INK, fontsize=7,
                ha="right" if right else "left", va="bottom")
    for y, m in enumerate(order):
        q1, med, q3 = np.percentile(pred[m], [25, 50, 75])
        col = GROUP.get(m, GREY)
        ax.plot([q1, q3], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot([med], [y], "o", ms=5, color=col, mec="white", mew=0.7, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([SHORT[m] for m in order], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 12)
    ax.set_xticks(range(0, 13, 2))
    ax.set_ylim(-0.6, len(order) + 0.6)
    ax.set_xlabel("predicted moment length (s), median and IQR")
    fig.text(0.005, 0.965, "$\\bf{a)}$   each model answers with one convention's length", color=INK, fontsize=8, va="top")
    clean(ax, keep=("bottom",))
    ax.set_axisbelow(True)

    # (b), (c) mIoU under the two label sets, before and after one length factor per model
    lim = (5, 62)
    for i, (key, title, tau) in enumerate((("mIoU", "$\\bf{b)}$   mIoU", L["tau_O_C_mIoU"]),
                                           ("mIoU_recal_clip", "$\\bf{c)}$   one length factor per model",
                                            L["tau_O_C_recal_clip"]))):
        ax = fig.add_subplot(gs[i + 1])
        ax.plot(lim, lim, color=GRID, lw=1.0, zorder=0)
        for m in sorted(pm, key=lambda m: m in GROUP):
            x, y = pm[m]["O"][key], pm[m]["C"][key]
            col = GROUP.get(m, GREY)
            ax.plot([x], [y], "o", ms=6 if m in GROUP else 5, color=col, mec="white", mew=0.7, zorder=3)
            if m in GROUP:
                off = LABEL_OFF[(i, m)]
                ax.annotate(SHORT[m], (x, y), xytext=off[:2], textcoords="offset points", ha=off[2], va="center",
                            fontsize=6.8, color=INK)
        ax.text(0.97, 0.04, f"Kendall \u03c4 = {tau:.2f}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.5, color=INK, fontweight="bold")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.set_xticks([10, 30, 50])
        ax.set_yticks([10, 30, 50])
        ax.set_xlabel("original labels")
        ax.set_ylabel("TimeLens labels")
        fig.text(ax.get_position().x0 - 0.045, 0.965, title, color=INK, fontsize=8, va="top")  # level with a
        clean(ax)
    h = [Line2D([], [], color=BLUE, marker="o", lw=1.6, ms=5, label="TimeLens-style answers (trained on its labels)"),
         Line2D([], [], color=ORANGE, marker="o", lw=1.6, ms=5, label="Charades-style answers (VideoChat-R1, Time-R1)"),
         Line2D([], [], color=GREY, marker="o", lw=1.6, ms=5, label="other models")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.04))
    save(fig, "fig_length")
    return {m: float(np.median(v)) for m, v in pred.items()}, {k: float(np.median(v)) for k, v in lab.items()}, len(keys)


# ---------------------------------------------------------------- Sec. 5: GEBD metrics
def fig_gebd_runs():
    """results/effgebd_rescore.json (28 released runs), results/gebd_ddm_tp_report.json, results/gebd_ci.json."""
    runs = json.load(open(os.path.join(ROOT, "results/effgebd_rescore.json")))
    other = json.load(open(os.path.join(ROOT, "results/gebd_ddm_tp_report.json")))
    nv = runs[0]["no_video_reference"]
    grid_avg, even_f1 = nv["avg_F1 (grid 1.5 s)"], nv["official_F1@0.05 (9 evenly spaced)"]
    share = json.load(open(os.path.join(ROOT, "results/gebd_ci.json")))["pairs"]["avg_F1@0.05:0.5"][
        "share_of_draws_above_grid_1.5s"]
    below = sum(share[r["run"]] < 0.025 for r in runs)
    tied = sum(0.025 <= share[r["run"]] <= 0.975 for r in runs)
    basic = [r for r in runs if r["run"].endswith("_basic")]
    eff = [r for r in runs if r["run"].endswith("_eff")]
    # colour scheme of the paper: black = no video, grey = models, green = human, orange/blue = the two label sets only
    fam = [(f"BasicGEBD ({len(basic)} runs)", basic, GREY, "o"), (f"EfficientGEBD ({len(eff)} runs)", eff, GREY, "s")]
    single = [("DDM-Net", other["DDM-Net"], MUTED, "^"), ("Temporal Perceiver", other["Temporal Perceiver"], MUTED, "D")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 3.1))  # taller: the cluster around DDM-Net was crowded
    for ax, ykey in ((a, "avg"), (b, "norm")):
        y = (lambda r: r["avg_F1@0.05:0.5"]) if ykey == "avg" else (lambda r: r["normalized_strict"]["mean"])
        for name, rs, col, mk in fam:
            ax.scatter([r["official_F1@0.05"] for r in rs], [y(r) for r in rs], s=18, color=col, marker=mk,
                       edgecolor="white", lw=0.5, label=name, zorder=3)
        for name, r, col, mk in single:
            ax.scatter([r["official_F1@0.05"]], [y(r)], s=48, color=col, marker=mk, edgecolor="white", lw=0.9, zorder=5,
                       label=name)
        ax.axvline(even_f1, color=FLOOR, lw=1.0, ls=(0, (1, 1.5)), zorder=1, label="no video: 9 evenly spaced")
        ax.set_xlabel("official F1@0.05")
        ax.set_axisbelow(True)
        clean(ax)
    a.axhline(grid_avg, color=FLOOR, lw=1.3, ls=(0, (4, 2)), zorder=2, label="best no-video baseline (a: a boundary every 1.5 s; b: = 0)")
    a.set_ylabel("Avg F1 (tolerances 0.05 to 0.5)")
    ptitle(a, "a", "Avg F1")
    b.axhline(0, color=FLOOR, lw=1.3, ls=(0, (4, 2)), zorder=2, label="_nolegend_")
    b.axhline(1, color=AQUA, lw=1.4, ls=(0, (1, 1.5)), zorder=2, label="held-out human rater (= 1)")
    b.set_ylim(-0.08, 1.14)
    b.set_ylabel("floor-normalised strict F1")
    ptitle(b, "b", "strict F1, rescaled")
    seen, H, Lb = set(), [], []
    for ax in (a, b):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l); H.append(h); Lb.append(l)
    fig.legend(H, Lb, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.04), fontsize=6.8)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2)
    save(fig, "fig_gebd_runs")
    return below, tied


def fig_gebd_tolerance():
    """results/gebd_tolerance_curve.json; the no-video line is the best content-free configuration at each
    tolerance (no_video_config). Our own 1M-parameter head is left out (not part of this paper)."""
    d = json.load(open(os.path.join(ROOT, "results/gebd_tolerance_curve.json")))
    t = np.array(d["tolerances"])
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    ax.plot(t, d["no_video"], color=FLOOR, lw=1.4, ls=(0, (4, 2)), marker="x", ms=4, label="best no-video baseline")
    for name, col, mk in (("Human (held-out rater)", AQUA, "o"), ("DDM-Net", MUTED, "^"),
                          ("Temporal Perceiver", GREY, "D")):  # black stays for the no-video line
        ax.plot(t, d["curves"][name], color=col, lw=1.4, marker=mk, ms=3.6, label=name.replace("Human", "human"))
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    ax.set_xticklabels(["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    ax.axvline(0.05, color=GRID, lw=1.2, zorder=0)
    ax.text(0.053, 22, "official", fontsize=7, color=MUTED)
    ax.set_ylim(20, 96)
    ax.set_xlabel("tolerance (fraction of clip length, log scale)")
    ax.set_ylabel("F1 against the other raters")
    ax.legend(frameon=False, loc="lower right")
    ax.set_axisbelow(True)
    clean(ax)
    save(fig, "fig_gebd_tolerance")



def fig_shuffle():
    """Exploratory: every model with normal frames and with frames shuffled in time, on the same 300 original-label
    questions per benchmark, next to the whole-video floor. results/exploratory_blind_control.json (open models; the
    pool that passes the pre-registered rule on each benchmark) and results/exploratory_frontier.json (Bedrock)."""
    bc = json.load(open(os.path.join(ROOT, "results/exploratory_blind_control.json")))
    fr = json.load(open(os.path.join(ROOT, "results/exploratory_frontier.json")))
    names = {"InternVL3_5-8B-HF": "InternVL3.5-8B", "MiMo-VL-7B-RL": "MiMo-VL-7B", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B",
             "Qwen3-VL-8B-Instruct": "Qwen3-VL-8B", "Time-R1-7B": "Time-R1-7B", "TimeLens-7B": "TimeLens-7B",
             "TimeLens-8B": "TimeLens-8B", "VideoChat-Flash-Qwen2-7B_res448": "VideoChat-Flash-7B",
             "VideoChat-R1_7B": "VideoChat-R1-7B", "llava-onevision-qwen2-7b-ov-hf": "LLaVA-OV-7B",
             "qwen3-vl-235b-a22b": "Qwen3-VL-235B*", "moonshotai.kimi-k3.1": "Kimi K3.1*",
             "amazon.nova-pro-v1_0": "Nova Pro (video)*", "twelvelabs.pegasus-1-5-v1_0": "Pegasus 1.5 (video)*"}
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 3.0), sharey=False)
    for ax, b, letter_, title in zip(axs, ("charades", "activitynet"), "ab", ("Charades-STA", "ActivityNet Captions")):
        rows = [(names[m], r["real"]["mIoU"], r["shuffled"]["mIoU"]) for m, r in bc[b]["models"].items()
                if not r["excluded_by_prereg_rule"] and "shuffled" in r]
        rows.sort(key=lambda x: x[1])
        front = sorted(((names[m], r["normal"]["mIoU"], r.get("shuffled", {}).get("mIoU")) for m, r in fr[b]["models"].items()
                        if m in names and "mIoU" in r.get("normal", {})), key=lambda x: x[1])  # complete runs only
        allr = front + [None] + rows  # frontier models at the bottom, a gap, then the open models
        floor = bc[b]["whole_video_floor_mIoU"]
        for y, r in enumerate(allr):
            if r is None:
                continue
            name, real, shuf = r
            if shuf is not None:  # native-video models were run with the frames in order only
                ax.plot([shuf, real], [y, y], color=GREY, lw=1.6, solid_capstyle="round", zorder=1)
                ax.scatter([shuf], [y], s=30, facecolor="white", edgecolor=MUTED, lw=1.1, zorder=3)
            ax.scatter([real], [y], s=30, color=MUTED, edgecolor="white", lw=0.6, zorder=3)
        ax.axvline(floor, color=FLOOR, lw=1.3, ls=(0, (4, 2)), zorder=2)
        ax.set_yticks([y for y, r in enumerate(allr) if r is not None])
        ax.set_yticklabels([r[0] for r in allr if r is not None], color=INK)
        ax.set_ylim(-0.7, len(allr) - 0.3)
        ax.set_xlim(0, 62)
        ax.set_xlabel("mIoU, 300 questions (original labels)")
        ptitle(ax, letter_, f"{title}   (floor {floor:.1f})")
        clean(ax)
    h = [Line2D([], [], marker="o", ls="", ms=5, color=MUTED, label="frames in order"),
         Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=MUTED, label="frames shuffled in time"),
         Line2D([], [], color=FLOOR, lw=1.3, ls=(0, (4, 2)), label="predict the whole video (no video)")]
    fig.legend(handles=h, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.04), fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.5)
    save(fig, "fig_shuffle")


def fig_padding():
    """Exploratory: each model on the original video and with real distractors around the target clip (clips of other
    videos of the same benchmark, 3x the target's length), on the same 300 questions per benchmark
    (results/exploratory_padding.json; exploratory_padding.py was written before the runs and timestamped before it was run). Reference lines: the
    whole-video guess on the padded videos, and the cut-aware floor (predicting exactly the inserted clip without reading
    the question; with real distractors this needs to know which clip is the target, a clip oracle). Models given
    timestamps interleaved with their frames are marked with a dagger."""
    pd_ = json.load(open(os.path.join(ROOT, "results/exploratory_padding.json")))
    ts = json.load(open(os.path.join(ROOT, "results/exploratory_padding_clock.json")))["per_frame_timestamps"]
    names = {"InternVL3_5-8B-HF": "InternVL3.5-8B", "MiMo-VL-7B-RL": "MiMo-VL-7B", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B",
             "Qwen3-VL-8B-Instruct": "Qwen3-VL-8B", "Time-R1-7B": "Time-R1-7B", "TimeLens-7B": "TimeLens-7B",
             "TimeLens-8B": "TimeLens-8B", "VideoChat-Flash-Qwen2-7B_res448": "VideoChat-Flash-7B",
             "VideoChat-R1_7B": "VideoChat-R1-7B", "llava-onevision-qwen2-7b-ov-hf": "LLaVA-OV-7B"}
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.45))
    for ax, b, letter_, title in zip(axs, ("charades", "activitynet"), "ab", ("Charades-STA", "ActivityNet Captions")):
        r = pd_[b]
        rows = sorted(((names[m] + (r"$^\dagger$" if ts.get(m) else ""), v["real"]["mIoU"], v["padreal"]["mIoU"])
                       for m, v in r["models"].items() if "padreal" in v), key=lambda x: x[1])
        for y, (name, orig, pad) in enumerate(rows):
            ax.plot([pad, orig], [y, y], color=GREY, lw=1.6, solid_capstyle="round", zorder=1)
            ax.scatter([orig], [y], s=30, color=MUTED, edgecolor="white", lw=0.6, zorder=3)
            ax.scatter([pad], [y], s=30, facecolor="white", edgecolor=MUTED, lw=1.1, zorder=3)
        f = r["floors"]
        ax.axvline(f["padreal_whole_video"], color=FLOOR, lw=1.3, ls=(0, (4, 2)), zorder=2)
        ax.axvline(f["padreal_cut_aware"], color=INK, lw=1.0, ls=(0, (1, 1.5)), zorder=2)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([x[0] for x in rows], color=INK)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlim(0, 62)
        ax.set_xlabel("mIoU, 300 questions (original labels)")
        ptitle(ax, letter_, title)
        clean(ax)
    h = [Line2D([], [], marker="o", ls="", ms=5, color=MUTED, label="original video"),
         Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=MUTED, label="with real distractors"),
         Line2D([], [], color=FLOOR, lw=1.3, ls=(0, (4, 2)), label="predict the whole padded video (no video)"),
         Line2D([], [], color=INK, lw=1.0, ls=(0, (1, 1.5)), label="return the inserted clip (clip oracle)")]
    fig.legend(handles=h, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.04), fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    save(fig, "fig_padding")


def fig_teaser():
    """Figure 1 (matplotlib, same style as the other figures; replaces the Excalidraw teaser). (a) all twelve video
    LLMs of one published ActivityNet Captions val_2 table (fig1_panels.ANET) against predicting the whole video;
    (b, c) five models, open and frontier, with the frames in order and shuffled in time, on the 300-question sets
    (results/exploratory_blind_control.json, results/exploratory_frontier.json), against the floor on those questions."""
    sys.path.insert(0, os.path.join(ROOT, "paper"))
    from fig1_panels import ANET, FLOOR as FL
    show = [("twelvelabs.pegasus-1-5-v1_0", "Pegasus 1.5 (video)*", "f"),
            ("moonshotai.kimi-k3.1", "Kimi K3.1*", "f"), ("qwen3-vl-235b-a22b", "Qwen3-VL-235B*", "f"),
            ("Time-R1-7B", "Time-R1-7B", "o"), ("Qwen3-VL-8B-Instruct", "Qwen3-VL-8B", "o"),
            ("Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B", "o")]
    bc = json.load(open(os.path.join(ROOT, "results/exploratory_blind_control.json")))
    fr = json.load(open(os.path.join(ROOT, "results/exploratory_frontier.json")))
    fig = plt.figure(figsize=(FULL_W, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1, 1], wspace=0.52, left=0.155, right=0.99, top=0.9, bottom=0.25)
    a = fig.add_subplot(gs[0, 0])
    rows = sorted(ANET + [FL], key=lambda q: q[1])
    for y, (name, v, kind) in enumerate(rows):
        if kind == "floor":
            a.barh(y, v, height=0.66, color=FLOOR, zorder=3)
        elif kind == "ft":
            a.barh(y, v, height=0.66, color="white", edgecolor=MUTED, lw=0.7, zorder=3)
        else:
            a.barh(y, v, height=0.66, color=GREY, zorder=3)
    fy = [i for i, r in enumerate(rows) if r[2] == "floor"][0]
    a.plot([FL[1], FL[1]], [-0.6, fy], color=FLOOR, lw=1.1, ls=(0, (3, 2)), zorder=2)
    a.set_yticks(range(len(rows)))
    a.set_yticklabels(["predict the whole video" if r[2] == "floor" else r[0] for r in rows], fontsize=6.3)
    for t, r in zip(a.get_yticklabels(), rows):
        t.set_color(FLOOR if r[2] == "floor" else INK)
        if r[2] == "floor":
            t.set_fontweight("bold")
    a.set_ylim(-0.6, len(rows) - 0.4)
    a.set_xlim(0, 42); a.set_xticks([0, 10, 20, 30, 40])
    a.set_xlabel("mIoU, ActivityNet Captions val_2", fontsize=7)
    ptitle(a, "a", "published video LLMs")
    clean(a)
    for k, (b, title) in enumerate((("charades", "Charades-STA"), ("activitynet", "ActivityNet Captions"))):
        ax = fig.add_subplot(gs[0, k + 1])
        floor = bc[b]["whole_video_floor_mIoU"]
        vals = []
        for key, name, kind in show:
            r = fr[b]["models"][key] if kind == "f" else bc[b]["models"][key]
            vals.append((name, (r["normal"] if kind == "f" else r["real"])["mIoU"], r.get("shuffled", {}).get("mIoU")))
        ys = [5, 4, 3, 1.7, 0.7, -0.3]  # a gap between the frontier models and the open ones
        for y, (name, real, shuf) in zip(ys, vals):
            if shuf is not None:  # video-native models: frames in order only
                ax.plot([shuf, real], [y, y], color=GREY, lw=1.6, solid_capstyle="round", zorder=1)
                ax.scatter([shuf], [y], s=30, facecolor="white", edgecolor=MUTED, lw=1.1, zorder=3)
            ax.scatter([real], [y], s=30, color=MUTED, edgecolor="white", lw=0.6, zorder=3)
        ax.axvline(floor, color=FLOOR, lw=1.3, ls=(0, (4, 2)), zorder=2)
        ax.set_yticks(ys)
        ax.set_yticklabels([v[0] for v in vals] if k == 0 else [], fontsize=6.3, color=INK)
        ax.set_ylim(-0.9, 5.9)
        ax.set_xlim(0, 70); ax.set_xticks([0, 20, 40, 60])
        ax.set_xlabel("mIoU, 300 questions (original labels)", fontsize=7)
        ptitle(ax, "bc"[k], title)
        clean(ax)
    from matplotlib.patches import Patch
    h = [Patch(facecolor=GREY, label="published video LLM"),
         Patch(facecolor="white", edgecolor=MUTED, lw=0.7, label="fine-tuned on ActivityNet"),
         Line2D([], [], color=FLOOR, lw=1.3, ls=(0, (4, 2)), label="predict the whole video (no video)"),
         Line2D([], [], marker="o", ls="", ms=5, color=MUTED, label="frames in order"),
         Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=MUTED, label="frames shuffled in time")]
    fig.legend(handles=h, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.55, -0.01), fontsize=6.5,
               handlelength=1.6, columnspacing=1.2)
    save(fig, "fig1_teaser")


def floor_wins_data():
    """Per question, on the original labels of each benchmark (the pool that passes the pre-registered rule): the
    labelled moment's share of the video, the IoU of predicting the whole video, and each model's IoU (pre-registered
    loader). Writes results/exploratory_floor_wins.json."""
    from headline_full import labels
    from exploratory_labels import files_for
    from prereg_v2_analysis import load
    def iou(p, g):
        i = max(0.0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
        return i / u if u > 0 else 0.0
    out = {}
    for b in ("charades", "activitynet", "qvhighlights"):
        L = labels(os.path.join(ROOT, f"gpu_kit/data/{b}-original.json"))
        keys = sorted(L, key=lambda k: (L[k]["wins"][0][1] - L[k]["wins"][0][0]) / L[k]["d"])
        share = [(L[k]["wins"][0][1] - L[k]["wins"][0][0]) / L[k]["d"] for k in keys]
        whole = [max(iou((0.0, L[k]["d"]), w) for w in L[k]["wins"]) for k in keys]
        F = files_for(b, os.path.join(ROOT, "results/aws"))
        models = {}
        for (m, lab), f in sorted(F.items()):
            if lab == "original":
                r = load(f, L)
                models[m] = [r.get(k, (0.0, 0.0, 0.0))[0] for k in keys]
        beats_all = float(np.mean([all(w > models[m][i] + 1e-9 for m in models) for i, w in enumerate(whole)]))
        out[b] = {"share": share, "whole": whole, "models": models, "blind_beats_all": beats_all,
                  "blind_beats_each": {m: float(np.mean(np.array(whole) > np.array(v) + 1e-9)) for m, v in models.items()}}
    json.dump({b: {k: v for k, v in d.items() if k in ("blind_beats_all", "blind_beats_each")} for b, d in out.items()},
              open(os.path.join(ROOT, "results/exploratory_floor_wins.json"), "w"), indent=1)
    return out


def fig_floor_wins():
    """Where the no-video guess wins (exploratory): the flagship design (figs_floor_wins_variants.v5), copied to
    paper/figs/fig_floor_wins.{pdf,png}. (a) ActivityNet, binned barcode; (b) crossover on all three benchmarks."""
    import shutil
    import figs_floor_wins_variants as V
    D = floor_wins_data()
    V.v5(D)
    for ext in ("pdf", "png"):
        shutil.copy(os.path.join(OUT, "variants", f"floor_wins_v5.{ext}"), os.path.join(OUT, f"fig_floor_wins.{ext}"))
    return {b: round(100 * D[b]["blind_beats_all"], 1) for b in D}


if __name__ == "__main__":
    print("relabel floor"); fig_relabel_floor()
    print("gebd clip (pick, hits, total):", fig_gebd_clip())
    print("length (median pred s, median label s, n):", fig_length())
    print("gebd runs (below, tied):", fig_gebd_runs())
    print("gebd tolerance"); fig_gebd_tolerance()
    print("shuffle (exploratory)"); fig_shuffle()
    print("padding (exploratory)"); fig_padding()
    print("where the floor wins (exploratory):", fig_floor_wins())
    print("teaser"); fig_teaser()
