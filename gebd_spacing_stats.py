"""Spacing statistics of human GEBD boundaries quoted in the paper (no model, annotations only):
  Kinetics-GEBD val: share of ground-truth boundaries within Rel.Dis 0.05 of a 1 s grid point, the median gap between
  consecutive boundaries of one rater, and the median clip length; HMDB-GEBD: median clip length.
Same annotation files as audit_baselines.py and generality.py. Writes results/gebd_spacing_stats.json.
Usage: .venv/bin/python gebd_spacing_stats.py
"""

import json, os
import numpy as np
from audit_baselines import ROOT, load_gt


def spacing(gt, rel=0.05, k=1.0):
    near, gaps, durs = [], [], []
    for g in gt.values():
        d = float(g["video_duration"])
        durs.append(d)
        grid = np.arange(k, d, k)
        for rater in g["substages_timestamps"]:
            b = np.sort(np.asarray(rater, dtype=float))
            if len(b) > 1:
                gaps.extend(np.diff(b))
            if len(grid):
                near.extend(np.min(np.abs(b[:, None] - grid[None, :]), axis=1) <= rel * d)
    return {"share_within_reldis_of_grid_pct": round(100 * float(np.mean(near)), 1),
            "median_gap_s": round(float(np.median(gaps)), 2), "median_clip_s": round(float(np.median(durs)), 1),
            "n_clips": len(gt)}


def main():
    res = {"Kinetics-GEBD val": spacing(load_gt("k400_mr345_val_min_change_duration0.3.pkl")),
           "HMDB-GEBD": spacing(load_gt("hmdb_mr345_min_change_duration0.3.pkl"))}
    for k, v in res.items():
        print(k, v)
    json.dump(res, open(os.path.join(ROOT, "results/gebd_spacing_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
