"""Design variants of the 'where the no-video guess wins' figure (exploratory), for the author to choose from.
Same data as figs_main.fig_floor_wins (results/exploratory_floor_wins.json is written there). Writes
paper/figs/variants/floor_wins_v{1,2,3,4}.{pdf,png} and a contact sheet paper/figs/variants/floor_wins_sheet.png.
  v1  the two-row figure, refined: bold panel letters, tighter margins, labelled guides in the barcode
  v2  one column: ActivityNet only, the region where the guess beats every model shaded
  v3  stacked bars: how many of the eight models lose to the guess, by moment length (ActivityNet)
  v4  one model (Time-R1, the best): its IoU against the guess's, one dot per question
"""

import os, sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import figs_main as F  # noqa: E402

OUT = os.path.join(F.OUT, "variants")
NAMES = {"InternVL3_5-8B-HF": "InternVL3.5-8B", "MiMo-VL-7B-RL": "MiMo-VL-7B", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B",
         "Qwen3-VL-8B-Instruct": "Qwen3-VL-8B", "Time-R1-7B": "Time-R1-7B", "TimeLens-7B": "TimeLens-7B",
         "TimeLens-8B": "TimeLens-8B", "VideoChat-Flash-Qwen2-7B_res448": "VideoChat-Flash-7B",
         "VideoChat-R1_7B": "VideoChat-R1-7B", "llava-onevision-qwen2-7b-ov-hf": "LLaVA-OV-7B"}


def letter(fig, ax, s, dx=-0.055, dy=0.02):
    """Bold panel letter at the axes' top-left corner, outside the plot, separate from any title."""
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, s, fontsize=10, fontweight="bold", color=F.INK, ha="left", va="bottom")


def save(fig, name):
    F.align_panel_letters(fig)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=250, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def bins_of(d, edges=np.linspace(0, 1, 11), min_n=10):
    """10-point bins of moment share; a moment covering the whole video (share 1.0) belongs to the last bin. Bins with
    fewer than min_n questions are not plotted (the count bars show how many each bin holds)."""
    sh = np.array(d["share"])
    idx = np.minimum(np.digitize(sh, edges) - 1, len(edges) - 2)
    ok = [i for i in range(len(edges) - 1) if np.sum(idx == i) >= min_n]
    return idx, ok, [(edges[i] + edges[i + 1]) / 2 for i in ok], edges


def v1(D):
    fig = plt.figure(figsize=(F.FULL_W, 3.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.55, wspace=0.32,
                          left=0.14, right=0.985, top=0.93, bottom=0.15)
    a = fig.add_subplot(gs[0, :])
    d = D["activitynet"]
    order = sorted(d["models"], key=lambda m: np.mean(d["models"][m]))
    M = np.array([[1.0 if w > v + 1e-9 else 0.0 for w, v in zip(d["whole"], d["models"][m])] for m in order])
    a.imshow(M, aspect="auto", interpolation="nearest", cmap=ListedColormap(["#ecece7", F.INK]), vmin=0, vmax=1)
    a.set_yticks(range(len(order)))
    a.set_yticklabels([NAMES[m] for m in order], fontsize=6.5, color=F.INK)
    sh = np.array(d["share"])
    for q in (0.25, 0.5, 0.75):
        x = int(np.searchsorted(sh, q))
        a.axvline(x - 0.5, color="#c9a227", lw=0.9, ls=(0, (2, 1.5)))
        a.text(x, -0.75, f"≥ {int(q * 100)}%", fontsize=6.2, color="#9a7a12", ha="center", va="bottom")
    a.set_xticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_xlabel(f"5,196 ActivityNet Captions questions, sorted by how much of the video the moment covers (gold: "
                 f"moment covers at least 25, 50, 75% of the video). The guess beats all eight models on "
                 f"{100 * d['blind_beats_all']:.0f}%.", fontsize=6.6, color=F.INK)
    a.set_title("Black: predicting the whole video scores higher than the model's own answer", loc="left",
                fontsize=7.5, color=F.INK, pad=11)
    letter(fig, a, "a", dx=-0.13)
    for j, (b, title) in enumerate((("charades", "Charades-STA"), ("activitynet", "ActivityNet Captions"),
                                     ("qvhighlights", "QVHighlights"))):
        ax = fig.add_subplot(gs[1, j])
        d = D[b]
        idx, ok, x, edges = bins_of(d)
        wh = np.array(d["whole"])
        top = max(ok)
        if edges[top + 1] < 1:
            ax.axvspan(edges[top + 1], 1, color="#f2f2ee", lw=0, zorder=0)
            ax.text((edges[top + 1] + 1) / 2, 50, "no moments\nthis long", fontsize=6, color=F.MUTED, ha="center", va="center")
        for v in d["models"].values():
            v = np.array(v)
            ax.plot(x, [100 * v[idx == i].mean() for i in ok], color=F.GREY, lw=1.0, zorder=2)
        ax.plot(x, [100 * wh[idx == i].mean() for i in ok], color=F.INK, lw=1.8, ls=(0, (4, 2)), zorder=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 100)
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50%", "100%"])
        ax.set_title(title, loc="left", fontsize=7.5, color=F.INK)
        ax.set_xlabel("moment's share of the video", fontsize=6.8)
        if j == 0:
            ax.set_ylabel("mIoU", fontsize=7)
            letter(fig, ax, "b", dx=-0.075)
        F.clean(ax)
    h = [Line2D([], [], color=F.GREY, lw=1.0, label="each model"),
         Line2D([], [], color=F.INK, lw=1.8, ls=(0, (4, 2)), label="predict the whole video (no video)")]
    fig.legend(handles=h, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.56, 0.0), fontsize=7)
    save(fig, "floor_wins_v1")


def v2(D):
    d = D["activitynet"]
    idx, ok, x, edges = bins_of(d)
    wh = np.array(d["whole"])
    curves = np.array([[100 * np.array(v)[idx == i].mean() for i in ok] for v in d["models"].values()])
    blind = np.array([100 * wh[idx == i].mean() for i in ok])
    fig, ax = plt.subplots(figsize=(F.COL_W, 2.45))
    best = curves.max(0)
    xs = np.linspace(min(x), max(x), 400)
    bi, be = np.interp(xs, x, blind), np.interp(xs, x, best)
    ax.fill_between(xs, be, bi, where=bi > be, color=F.INK, alpha=0.12, lw=0, zorder=1)
    for c in curves:
        ax.plot(x, c, color=F.GREY, lw=1.0, zorder=2)
    ax.plot(x, blind, color=F.INK, lw=1.8, ls=(0, (4, 2)), zorder=3)
    cross = xs[np.argmax(bi > be)]
    ax.annotate("shaded: the no-video guess beats every model", (0.8, 66), xytext=(0.06, 94), fontsize=6.6,
                color=F.INK, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=F.INK, lw=0.6))
    ax.annotate(f"crossover: moments\n≥ {cross * 100:.0f}% of the video", (cross, np.interp(cross, xs, bi)), xytext=(0.06, 76),
                fontsize=6.5, color=F.MUTED, arrowprops=dict(arrowstyle="-", color=F.MUTED, lw=0.6))
    ax.text(0.97, 12, "eight open\nvideo LLMs", fontsize=6.5, color=F.MUTED, ha="right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 100)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("share of the video the labelled moment covers")
    ax.set_ylabel("mIoU (ActivityNet Captions)")
    F.clean(ax)
    save(fig, "floor_wins_v2")


def v3(D):
    d = D["activitynet"]
    idx, ok, x, edges = bins_of(d)
    wh = np.array(d["whole"])
    V = np.array(list(d["models"].values()))  # models x questions
    k = (wh[None, :] > V + 1e-9).sum(0)  # how many models lose, per question
    cats = [("no model", lambda k: k == 0, "#efedee"), ("1 to 3", lambda k: (k >= 1) & (k <= 3), "#e6bcd4"),
            ("4 to 7", lambda k: (k >= 4) & (k <= 7), "#cc6fa3"), ("all 8", lambda k: k == 8, F.FLOOR)]
    fig, ax = plt.subplots(figsize=(F.COL_W, 2.3))
    bottom = np.zeros(len(ok))
    for name, f, col in cats:
        vals = np.array([100 * np.mean(f(k[idx == i])) for i in ok])
        ax.bar(x, vals, width=0.085, bottom=bottom, color=col, edgecolor="white", lw=0.6, label=name)
        bottom += vals
    print("v3 questions per bin:", [int(np.sum(idx == i)) for i in ok])
    ax.set_xlim(0, 1); ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50%", "100%"])
    ax.set_xlabel("moment's share of the video")
    ax.set_ylabel("share of questions")
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, lab, title="models the guess beats:", title_fontsize=6.5, fontsize=6.5, frameon=False, ncol=4,
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.1, columnspacing=1.0, alignment="left")
    F.clean(ax)
    save(fig, "floor_wins_v3")


def v4(D):
    d = D["activitynet"]
    m = "Time-R1-7B"
    y, x = np.array(d["models"][m]), np.array(d["whole"])
    win = x > y + 1e-9
    fig, ax = plt.subplots(figsize=(F.COL_W, 0.95 * F.COL_W))
    ax.scatter(x[~win], y[~win], s=2.2, color=F.GREY, alpha=0.55, lw=0, zorder=2, rasterized=True)
    ax.scatter(x[win], y[win], s=2.2, color=F.FLOOR, alpha=0.65, lw=0, zorder=3, rasterized=True)
    ax.plot([0, 1], [0, 1], color=F.MUTED, lw=0.8, zorder=1)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=4, color=F.FLOOR, label=f"the guess scores higher ({100 * win.mean():.0f}%)"),
                       Line2D([], [], marker="o", ls="", ms=4, color=F.GREY, label="Time-R1 scores higher or ties")],
              frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.03, 1.0), fontsize=6.5, handletextpad=0.2,
              columnspacing=1.2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("IoU of predicting the whole video (no video)")
    ax.set_ylabel("IoU of Time-R1-7B's answer")
    F.clean(ax)
    save(fig, "floor_wins_v4")

def v5(D):
    """Flagship: (a) binned barcode, printable at paper width; (b) the three crossover panels, wide, with question-count
    bars and, on ActivityNet, the wedge where the guess averages above every model. Floor colour throughout."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(F.FULL_W, 4.0))
    a = fig.add_gridspec(1, 1, left=0.135, right=0.995, top=0.93, bottom=0.66).subplots()
    d = D["activitynet"]
    order = sorted(d["models"], key=lambda m: np.mean(d["models"][m]))
    wh = np.array(d["whole"]); sh = np.array(d["share"])
    groups = np.array_split(np.arange(len(wh)), 260)  # about 20 questions each, in moment-share order
    M = np.array([[np.mean(wh[g] > np.array(d["models"][m])[g] + 1e-9) for g in groups] for m in order])
    cmap = LinearSegmentedColormap.from_list("floor", ["#f5f3f4", "#dea6c6", F.FLOOR])
    a.imshow(M, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=1)
    a.set_yticks(range(len(order)))
    a.set_yticklabels([NAMES[m] for m in order], fontsize=6.5, color=F.INK)
    starts = np.array([sh[g].min() for g in groups])
    gx = [int(np.searchsorted(starts, q)) - 0.5 for q in (0.25, 0.5, 0.75)]
    for x in gx:
        a.axvline(x, color=F.MUTED, lw=0.7, ls=(0, (1, 1.5)))
    a.set_xticks(gx)
    a.set_xticklabels(["moment ≥ 25%", "≥ 50%", "≥ 75%"], fontsize=6.3)
    a.tick_params(axis="x", length=0, pad=2)
    for sp in a.spines.values():
        sp.set_visible(False)
    F.ptitle(a, "a", "ActivityNet Captions: how often predicting the whole video beats each model")
    axs = fig.add_gridspec(1, 3, left=0.06, right=0.995, top=0.5, bottom=0.17, wspace=0.2).subplots()
    for j, (ax, (b, title)) in enumerate(zip(axs, (("charades", "Charades-STA"), ("activitynet", "ActivityNet Captions"),
                                                    ("qvhighlights", "QVHighlights")))):
        d = D[b]
        idx, ok, x, edges = bins_of(d)
        wh = np.array(d["whole"])
        for i in range(len(edges) - 1):  # hatch only bins that hold no question at all
            if not np.any(idx == i):
                ax.axvspan(edges[i], edges[i + 1], facecolor="none", edgecolor="#d8d8d2", hatch="//", lw=0, zorder=0)
        counts = np.array([np.sum(idx == i) for i in range(10)])
        ax.bar((edges[:-1] + edges[1:]) / 2, 18 * counts / counts.max(), width=0.085, color="#ebebe6", lw=0, zorder=1)
        curves = np.array([[100 * np.array(v)[idx == i].mean() for i in ok] for v in d["models"].values()])
        blind = np.array([100 * wh[idx == i].mean() for i in ok])
        xs = np.linspace(min(x), max(x), 400)  # wherever the guess averages above every model
        bi, be = np.interp(xs, x, blind), np.interp(xs, x, curves.max(0))
        ax.fill_between(xs, be, bi, where=bi > be, color=F.FLOOR, alpha=0.14, lw=0, zorder=1)
        for c in curves:
            ax.plot(x, c, color=F.GREY, lw=1.0, zorder=2)
        ax.plot(x, blind, color=F.FLOOR, lw=1.8, ls=(0, (4, 2)), zorder=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 100)
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50%", "100%"])
        ax.set_xlabel("moment's share of the video", fontsize=6.8)
        if j == 0:
            ax.set_ylabel("mIoU", fontsize=7)
            F.ptitle(ax, "b", title)
        else:
            ax.set_title(title, loc="left", fontsize=8, color=F.INK)
        F.clean(ax)
    h = [Line2D([], [], color=F.GREY, lw=1.0, label="each model"),
         Line2D([], [], color=F.FLOOR, lw=1.8, ls=(0, (4, 2)), label="predict the whole video (no video)"),
         Patch(facecolor=F.FLOOR, alpha=0.14, label="guess above every model"),
         Patch(facecolor="#ebebe6", label="questions per bin"),
         Patch(facecolor="none", edgecolor="#d8d8d2", hatch="//", label="no questions this long")]
    fig.legend(handles=h, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.53, -0.005), fontsize=6.5,
               handlelength=1.6, columnspacing=1.1)
    save(fig, "floor_wins_v5")

def main():
    D = F.floor_wins_data()
    v1(D); v2(D); v3(D); v4(D); v5(D)
    from PIL import Image
    ims = [Image.open(os.path.join(OUT, f"floor_wins_v{i}.png")).convert("RGB") for i in (1, 2, 3, 4)]
    scale = lambda im, w: im.resize((w, int(im.height * w / im.width)))
    top = scale(ims[0], 2400)
    row = [scale(im, 780) for im in ims[1:]]
    h = top.height + max(r.height for r in row) + 60
    sheet = Image.new("RGB", (2400, h), "white")
    sheet.paste(top, (0, 0))
    for i, r in enumerate(row):
        sheet.paste(r, (i * 810, top.height + 40))
    sheet.save(os.path.join(OUT, "floor_wins_sheet.png"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
