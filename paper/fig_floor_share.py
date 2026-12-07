"""Answers the title per benchmark: the content-free floor as a share of the best published score in the same source
table (Table 2; every model in Appendix Table tab:vtg-floors-full, paper/NUMBERS_LEDGER.md). TVGBench at R@0.5.
Event boundaries: nine evenly spaced boundaries vs the best released Kinetics-GEBD model, both under the official code.
Usage: .venv/bin/python paper/fig_floor_share.py  -> paper/figs/fig_floor_share.{pdf,png}
"""

import matplotlib.pyplot as plt
from figs_main import INK, GREY, MUTED, FLOOR, COL_W, clean, save

# (benchmark, floor, best published in the same table)
GROUPS = [
    ("temporal grounding", FLOOR, [("YouCook2 loc.", 25.5, 22.4), ("ReXTime", 37.3, 36.3), ("NExT-GQA", 21.3, 21.7),
                                 ("ActivityNet", 34.6, 38.8), ("V-STaR", 19.3, 24.5), ("Charades-STA", 30.5, 41.4),
                                 ("E.T. Bench TVG", 30.7, 43.9), ("TVGBench", 13.9, 29.4), ("VUE-TR", 17.2, 39.6)]),
    ("event boundaries", FLOOR, [("Kinetics-GEBD", 0.737, 0.821)]),
    ("controls (low floors)", GREY, [("Charades-CD", 15.2, 64.3), ("QVHighlights", 11.1, 70.7), ("Ego4D-NLQ", 1.1, 10.2),
                                     ("VUE-TR-V2", 10.5, 49.6), ("MomentSeeker", 2.6, 29.6), ("ExtremeWhen", 0.27, 11.5)]),
]


def main():
    fig, ax = plt.subplots(figsize=(COL_W, 2.85))
    y = 0.0
    for gi, (gname, col, rows) in enumerate(GROUPS):
        if gi:
            y -= 0.7
        ax.text(-3, y + 0.05, gname, fontsize=6, color=MUTED, ha="right", va="center", style="italic")
        y -= 0.85
        for name, f, b in rows:
            v = 100 * f / b
            ax.barh(y, v, height=0.62, color=col, zorder=3)
            ax.text(v + 2, y, f"{v:.0f}%", va="center", fontsize=6.5, color=INK if col == FLOOR else MUTED, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
            ax.text(-3, y, name, va="center", ha="right", fontsize=6.5, color=INK if col == FLOOR else MUTED)
            y -= 1
    ax.axvline(100, color=MUTED, lw=0.8, ls=(0, (2, 2)), zorder=2)
    ax.text(101.5, 0.05, "= best published", fontsize=6, color=MUTED, va="center")
    ax.set_xlim(0, 128)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_xticks([0, 50, 100])
    ax.set_xticklabels(["0%", "50%", "100%"])
    ax.set_yticks([])
    ax.set_xlabel("no-video floor as a share of the best published score", fontsize=7)
    clean(ax, keep=("bottom",))
    fig.subplots_adjust(left=0.29, right=0.98, top=0.98, bottom=0.15)
    save(fig, "fig_floor_share")
    g = sorted(100 * f / b for _, f, b in GROUPS[0][2])
    print("grounding: median", f"{g[len(g) // 2]:.0f}%", "| range", f"{g[0]:.0f}-{g[-1]:.0f}%")


if __name__ == "__main__":
    main()
