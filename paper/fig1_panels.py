"""Data panels of the Figure 1 teaser, as standalone vector images that the Excalidraw canvas embeds
(paper/excalidraw/README.md). Panel titles, the worked example (b) and the layout live in
Excalidraw; these two panels stay generated from the result files so their numbers are exact.
  teaser_a: ActivityNet Captions val_2, published zero-shot video LLMs (one source table, Number it Tab. 1) and the
            whole-video floor (34.6; VTG_FINDINGS.md / NUMBERS_LEDGER.md)
  teaser_c: ranks of our 10 models under original vs TimeLens labels on Charades, by mIoU and after one length factor
            per model (results/length_analysis.json)
Fixed layout (no tight bounding box): both panels are H inches tall with the plot area between BOTTOM and TOP, so they
line up with each other and with panel (b) on the canvas. Style and colours as paper/figs_main.py; text as paths.
Usage: .venv/bin/python paper/fig1_panels.py  -> paper/figs/teaser/teaser_{a,c}.{svg,pdf,png}
"""

import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper"))
from figs_main import GREY, INK, MUTED, GROUP, SHORT, clean  # noqa: E402

plt.rcParams.update({"svg.fonttype": "path", "font.size": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
OUT = os.path.join(ROOT, "paper/figs/teaser")
H, BOTTOM, TOP = 1.78, 0.36, 1.72  # inches; the canvas aligns panel (b)'s time axis with BOTTOM
WIDTH = {"a": 2.0, "c": 1.85}
ANET = [("NumPro-FT (fine-tuned)", 38.8, "ft"), ("GPT-4o + NumPro", 33.6, "zs"), ("HawkEye", 32.7, "zs"),
        ("Qwen2-VL + NumPro", 31.3, "zs"), ("VTimeLLM", 30.4, "zs"), ("Momentor", 28.5, "zs"), ("GPT-4o", 23.7, "zs"),
        ("TimeChat", 21.8, "zs"), ("Qwen2-VL-7B", 12.5, "zs"), ("LongVA", 8.2, "zs"),
        ("LITA", 28.6, "zs"), ("LongVA + NumPro", 15.2, "zs")]  # all 12 ActivityNet mIoU rows of Number it Table 1
FLOOR = ("No video: whole clip", 34.6, "floor")


def axes(name, left, width):
    fig = plt.figure(figsize=(WIDTH[name], H))
    return fig, fig.add_axes([left / WIDTH[name], BOTTOM / H, width / WIDTH[name], (TOP - BOTTOM) / H])


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, transparent=True)
    plt.close(fig)


def panel_a():
    rows = sorted(ANET + [FLOOR], key=lambda r: -r[1])
    fig, ax = axes("a", 1.16, 0.84)
    for y, (name, v, kind) in zip(range(len(rows))[::-1], rows):
        if kind == "floor":
            ax.barh(y, v, height=0.72, color=INK, zorder=3)
            ax.plot([v, v], [y, -0.6], color=INK, lw=0.8, ls=(0, (2, 2)), zorder=2)
        else:
            ax.barh(y, v, height=0.6, color="white" if kind == "ft" else GREY, edgecolor=MUTED if kind == "ft" else
                    "none", lw=0.8, zorder=3)
        ax.text(56, y, f"{v:.1f}", va="center", ha="right", fontsize=7, color=INK,
                fontweight="bold" if kind == "floor" else "normal")
    ax.set_yticks(range(len(rows))[::-1])
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_fontweight("bold" if r[2] == "floor" else "normal")
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 56)
    ax.set_xticks([0, 20, 40])
    ax.spines["bottom"].set_bounds(0, 40)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    clean(ax, keep=("bottom",))
    save(fig, "teaser_a")


def panel_c():
    L = json.load(open(os.path.join(ROOT, "results/length_analysis.json")))["charades"]
    pm = L["per_model"]
    fig, ax = axes("c", 0.3, 0.92)
    for x0, key, head, tau in ((0.0, "mIoU", "mIoU", L["tau_O_C_mIoU"]),
                               (2.15, "mIoU_recal_clip", "one length\nfactor per model", L["tau_O_C_recal_clip"])):
        rO = {m: r for r, m in enumerate(sorted(pm, key=lambda m: -pm[m]["O"][key]), 1)}
        rC = {m: r for r, m in enumerate(sorted(pm, key=lambda m: -pm[m]["C"][key]), 1)}
        for m in sorted(pm, key=lambda m: m in GROUP):
            col = GROUP.get(m, GREY)
            ax.plot([x0, x0 + 1], [rO[m], rC[m]], "-", color=col, lw=1.9 if m in GROUP else 1.0,
                    zorder=3 if m in GROUP else 2, solid_capstyle="round")
            ax.plot([x0, x0 + 1], [rO[m], rC[m]], "o", ms=3.6, color=col, mec="white", mew=0.6, zorder=4)
            if m in GROUP and x0 > 0:
                ax.text(x0 + 1.12, rC[m], SHORT[m], va="center", fontsize=6.5, color=INK)
        ax.text(x0 + 0.5, -0.75, head, ha="center", va="bottom", fontsize=7, color=INK, linespacing=1.0)
        for xx, t in ((x0, "orig."), (x0 + 1, "TimeLens")):
            ax.text(xx, 0.25, t, ha="center", va="bottom", fontsize=6.3, color=MUTED)
        ax.text(x0 + 0.5, 11.9, f"τ = {tau:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                color=INK)
    ax.set_xlim(-0.25, 3.25)
    ax.set_ylim(11.9, -3.3)
    ax.set_yticks([1, 5, 10])
    ax.set_yticklabels(["#1", "#5", "#10"], color=MUTED)
    ax.tick_params(axis="y", length=2)
    ax.set_xticks([])
    ax.spines["left"].set_bounds(1, 10)
    clean(ax, keep=("left",))
    save(fig, "teaser_c")


if __name__ == "__main__":
    panel_a()
    panel_c()
    print("saved to", OUT)
