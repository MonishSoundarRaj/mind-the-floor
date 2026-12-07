"""Redraw the floor-rule figure: grounding predictions from floor_rule.py
(results/floor_rule.json) and boundary predictions from the v3 rater model."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
rows = [r for r in json.load(open(os.path.join(ROOT, "results/floor_rule.json"))) if r[0] == "grounding"]
rows += [("boundaries", "Kinetics-GEBD", 76.6, 73.7), ("boundaries", "HMDB-GEBD", 56.3, 53.9), ("boundaries", "TAPOS", 36.2, 33.9)]
json.dump(rows, open(os.path.join(ROOT, "results/floor_rule_v3.json"), "w"), indent=1)
offsets = {"QVHighlights": (6, 8), "NExT-GQA": (6, -1), "QVHighlights-TimeLens": (-118, 6), "Charades-TimeLens": (8, -12),
           "TVGBench": (-50, -1), "ActivityNet-TimeLens": (-40, -15)}
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3))
for ax, kind, label, title in [(axes[0], "grounding", "mIoU", "Moment grounding (10 benchmarks)"),
                               (axes[1], "boundaries", "F1@0.05", "Event boundaries (3 benchmarks)")]:
    pts = [r for r in rows if r[0] == kind]
    p, m = np.array([r[2] for r in pts]), np.array([r[3] for r in pts])
    lo, hi = min(p.min(), m.min()) - 5, max(p.max(), m.max()) + 5
    ax.plot([lo, hi], [lo, hi], color="#9a9a9a", lw=1, ls="--", zorder=1)
    ax.scatter(p, m, s=30, color="#2f6db5", zorder=3)
    for _, n, x, y in pts:
        ax.annotate(n, (x, y), fontsize=7, xytext=offsets.get(n, (6, 3)), textcoords="offset points", color="#222222")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Predicted from annotation statistics ({label})")
    ax.set_ylabel(f"Measured blind floor ({label})")
    ax.set_title(f"{title}\nr = {np.corrcoef(p, m)[0, 1]:.3f}, mean abs. error = {np.abs(p - m).mean():.1f}", fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "results/floor_rule.png"), dpi=200)
print("saved")
