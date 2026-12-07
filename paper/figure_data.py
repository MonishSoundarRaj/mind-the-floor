"""Data for the GEBD tolerance figure: F1 against Rel.Dis tolerance for a held-out
human rater, DDM-Net, Temporal Perceiver, our 1M head (3-seed ensemble), and the
best no-video baseline at each tolerance (chosen on train). All methods are
scored against the same held-in raters (one rater per clip held out, seed 0).
Writes results/gebd_tolerance_curve.json."""

import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from audit_baselines import load_gt, grid, even_n
import pickle
from rescore import per_video_counts, f1_from, ddm_predictions, loo

TOLS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5]
va = load_gt("k400_mr345_val_min_change_duration0.3.pkl")
tp_cand = pickle.load(open(os.path.join(ROOT, "data/published/tp/code/multif-pred_outputs/candidates.pkl"), "rb"))
val_vids = pickle.load(open(os.path.join(ROOT, "data/published/tp/packed_val_vids.pkl"), "rb"))
head_sc = np.mean([np.load(os.path.join(ROOT, f"results/heads2/sim+diff+tf2_s{s}_val.npy")) for s in range(3)], 0)


def tp_at(thr):
    return {v: [b / float(va[v]["fps"]) for b, s in c if s >= thr] for v, c in tp_cand.items() if v in va}


def head_at(thr, scope=4):
    out = {}
    for i, v in enumerate(val_vids):
        s = head_sc[i]
        out[v] = [3 * k / float(va[v]["fps"]) for k in range(len(s))
                  if s[k] >= thr and s[k] == s[max(0, k - scope):k + scope + 1].max()]
    return out


tr = load_gt("k400_mr345_train_min_change_duration0.3.pkl")
held_va, human_va = loo(va)
held_tr, _ = loo(tr)
cands = {f"even{n}": (even_n, n) for n in range(1, 13)}
cands.update({f"grid{k}": (grid, k) for k in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]})
methods = {"Human (held-out rater)": human_va, "DDM-Net": ddm_predictions(va),
           "Our 1M head": head_at(0.1), "Temporal Perceiver": tp_at(0.9)}
out = {"tolerances": TOLS, "curves": {m: [] for m in methods}, "no_video": [], "no_video_config": []}
for t in TOLS:
    best = max(cands, key=lambda c: f1_from(per_video_counts(held_tr, cands[c][0](held_tr, cands[c][1]), t)))
    out["no_video_config"].append(best)
    out["no_video"].append(100 * f1_from(per_video_counts(held_va, cands[best][0](held_va, cands[best][1]), t)))
    for m, p in methods.items():
        out["curves"][m].append(100 * f1_from(per_video_counts(held_va, p, t)))
    print(t, best, {m: round(v[-1], 1) for m, v in out["curves"].items()}, round(out["no_video"][-1], 1), flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "gebd_tolerance_curve.json"), "w"), indent=1)
