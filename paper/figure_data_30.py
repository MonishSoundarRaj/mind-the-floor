"""DDM-Net and Temporal Perceiver scored with floorcheck.boundaries.report, the same call as
rescore_effgebd.py uses for the 28 BasicGEBD/EfficientGEBD runs, for fig6.
TP is scored on the val clips its released features cover (its own predictions)."""

import json, os, pickle, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scorer"))
from floorcheck import boundaries as M  # noqa: E402
from rescore import ddm_predictions  # noqa: E402

gt = M.load_gt(os.path.join(ROOT, "data/gebd_official/export/k400_mr345_val_min_change_duration0.3.pkl"))
tp = pickle.load(open(os.path.join(ROOT, "data/published/tp/code/multif-pred_outputs/submission.pkl"), "rb"))
sub = {v: gt[v] for v in tp if v in gt}
out = {"DDM-Net": {"videos": len(gt), **M.report(gt, ddm_predictions(gt))},
       "Temporal Perceiver": {"videos": len(sub), **M.report(sub, {v: tp[v] for v in sub})}}
for k, r in out.items():
    print(k, r["videos"], round(r["official_F1@0.05"], 4), round(r["avg_F1@0.05:0.5"], 4), round(r["normalized_strict"]["mean"], 3))
json.dump(out, open(os.path.join(ROOT, "results/gebd_ddm_tp_report.json"), "w"), indent=1, default=float)
