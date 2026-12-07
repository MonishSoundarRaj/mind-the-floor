"""Blind baselines on the re-annotated / balanced grounding benchmarks.

TimeLens-Bench (CVPR'26): manually refined Charades-STA, ActivityNet Captions and
  QVHighlights. Fixed windows and text kNN are tuned on each source dataset's
  official train split (the refined sets are evaluation-only).
TVGBench (Time-R1, NeurIPS'25): 800 queries balanced over 5 sources (TACoS,
  ActivityNet, Ego4D-NLQ, HiREST, Charades-STA). Tuned on the union of the
  Charades-STA, ActivityNet and QVHighlights train splits (no other train
  annotations are local), plus the untuned whole video.
Metrics: R1@0.3/0.5/0.7 and mIoU, best-matching GT window.
"""

import json, os
import numpy as np
from blind_vtg import charades, anet, qvh, text_knn, best_window, score, D


def timelens(name):
    out = []
    for v in json.load(open(os.path.join(D, f"timelens/{name}-timelens.json"))).values():
        for (s, e), q in zip(v["spans"], v["queries"]):
            out.append((q.strip(), float(v["duration"]), [[float(s), float(e)]]))
    return out


def tvgbench():
    out = []
    for r in json.load(open(os.path.join(D, "tvgbench/tvgbench.json"))):
        s, e = (float(x) for x in r["answer"].split("-"))
        out.append((r["question"], float(r["duration"]), [[s, e]], os.path.basename(r["source"]).split("_")[0].split(".")[0]))
    return out


def run(name, train, test):
    a, b = best_window(train)
    rows = {"whole video": [(0.0, x[1]) for x in test],
            f"best fixed window [{a:.2f},{b:.2f}]": [(a * x[1], b * x[1]) for x in test],
            "text kNN (query + length)": text_knn(train, test)}
    for m, p in rows.items():
        s = score(p, test)
        print(f"  {name:22s} {m:30s} R@0.3 {s['R@0.3']:5.1f}  R@0.5 {s['R@0.5']:5.1f}  R@0.7 {s['R@0.7']:5.1f}  mIoU {s['mIoU']:5.1f}  (n={len(test)})")
    return rows


if __name__ == "__main__":
    print("== TimeLens-Bench")
    for name, loader in [("charades", charades), ("activitynet", anet), ("qvhighlights", qvh)]:
        train, _ = loader()
        run(f"{name}-TimeLens", [x[:3] for x in train], timelens(name))
    print("\n== TVGBench")
    union = [x[:3] for f in (charades, anet, qvh) for x in f()[0]]
    tb = tvgbench()
    rows = run("TVGBench (all 800)", union, [x[:3] for x in tb])
    share = lambda x: (min(x[2][0][1], x[1]) - max(x[2][0][0], 0.0)) / x[1]  # whole-video IoU = moment share
    print("  per source, whole-video mIoU:",
          {src: round(100 * np.mean([share(x) for x in tb if x[3] == src]), 1) for src in sorted({x[3] for x in tb})})
