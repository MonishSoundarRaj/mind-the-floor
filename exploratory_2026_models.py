"""EXPLORATORY: models released in 2026 (Qwen3.5-9B, Gemma-4-12B), run through eval_new.py's vLLM path on the six
label sets after the pre-registered pool was frozen. Scored with the pre-registered loader. Per model, benchmark and
label set: usable-answer rate, mIoU, cIoU, mean and median predicted share of the video; with the labels' mean and
median moment share and the whole-video floor. Also the extended-pool test (prereg_v2_analysis.py --extended) is run
separately by make_results.py -> results/exploratory_prereg_v2_extended.json.
Usage: python exploratory_2026_models.py [root]   -> results/exploratory_2026_models.json
"""

import glob, json, os, sys
import numpy as np
from headline_full import ROOT, labels
from prereg_v2_analysis import load

MODELS = {"Qwen3.5-9B": "Qwen3.5-9B", "gemma-4-12B-it": "Gemma-4-12B"}


def iou(p, g):
    i = max(0.0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/aws")
    out = {"note": "EXPLORATORY: 2026 models, outside the pre-registered pool", "benchmarks": {}}
    for b in ("charades", "activitynet", "qvhighlights"):
        for lab in ("original", "timelens"):
            lp = os.path.join(ROOT, f"gpu_kit/data/{b}-original.json" if lab == "original" else f"data/vtg/timelens/{b}-timelens.json")
            L = labels(lp)
            keys = list(L)
            gt = np.array([max(w[1] - w[0] for w in L[k]["wins"]) / L[k]["d"] for k in keys])
            floor = np.mean([max(iou((0.0, L[k]["d"]), w) for w in L[k]["wins"]) for k in keys])
            row = {"n": len(keys), "whole_video_floor": 100 * floor, "label_share_mean": float(gt.mean()),
                   "label_share_median": float(np.median(gt)), "models": {}}
            for m, name in MODELS.items():
                fs = glob.glob(os.path.join(root, "*", m, f"{b}-{lab}.jsonl"))
                if not fs:
                    continue
                r = load(max(fs, key=os.path.getsize), L)
                a = np.array([r.get(k, (0.0, 0.0, np.nan)) for k in keys])
                sh = a[:, 2][~np.isnan(a[:, 2])]
                row["models"][name] = {"answered": int(sum(k in r for k in keys)),
                                       "usable_pct": 100 * float(np.mean(~np.isnan(a[:, 2]))),
                                       "mIoU": 100 * float(a[:, 0].mean()), "cIoU": 100 * float(a[:, 1].mean()),
                                       "pred_share_mean": float(sh.mean()), "pred_share_median": float(np.median(sh))}
            out["benchmarks"][f"{b}-{lab}"] = row
    json.dump(out, open(os.path.join(ROOT, "results/exploratory_2026_models.json"), "w"), indent=1)
    for k, row in out["benchmarks"].items():
        print(f"{k:22s} floor {row['whole_video_floor']:5.1f} labels {row['label_share_mean']:.2f}/{row['label_share_median']:.2f} | " +
              " | ".join(f"{m}: {v['mIoU']:5.1f} / {v['cIoU']:5.1f}, usable {v['usable_pct']:.1f}%, share {v['pred_share_mean']:.2f}/{v['pred_share_median']:.2f}"
                         for m, v in row["models"].items()))


if __name__ == "__main__":
    main()
