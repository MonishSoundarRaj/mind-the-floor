"""Temporal Perceiver (TPAMI 2023) released checkpoint, re-scored on the val
videos whose features we have, next to DDM-Net and the no-video baseline on the
same videos. TP's own decoding keeps candidates with score >= 0.9."""
import os, pickle, numpy as np
from audit_baselines import load_gt, grid, even_n
from rescore import per_video_counts, f1_from, ddm_predictions, loo

gt = load_gt("k400_mr345_val_min_change_duration0.3.pkl")
tp = pickle.load(open("data/published/tp/code/multif-pred_outputs/submission.pkl", "rb"))
cand = pickle.load(open("data/published/tp/code/multif-pred_outputs/candidates.pkl", "rb"))
sub = {v: gt[v] for v in tp if v in gt}
ddm = ddm_predictions(gt)
def tp_at(th):
    return {v: [b / float(gt[v]["fps"]) for b, s in cand[v] if s >= th] for v in sub}
preds = {"Temporal Perceiver (TPAMI'23)": tp, "DDM-Net (CVPR'22)": {v: ddm.get(v, []) for v in sub},
         "grid every 1 s (no video)": grid(sub, 1.0), "9 evenly spaced (no video)": even_n(sub, 9)}
print(f"{len(sub)} val videos (eligible: {sum(float(g['f1_consis_avg']) >= 0.3 for g in sub.values())})")
th = np.round(np.arange(0.05, 0.51, 0.05), 2)
print(f"{'method':32s} {'F1@0.05':>8s} {'rater-mean':>10s} {'F1@0.02':>8s} {'Avg F1':>7s}")
for k, p in preds.items():
    a = f1_from(per_video_counts(sub, p, 0.05)); b = f1_from(per_video_counts(sub, p, 0.05, "mean"))
    c = f1_from(per_video_counts(sub, p, 0.02)); d = np.mean([f1_from(per_video_counts(sub, p, t)) for t in th])
    print(f"{k:32s} {a:8.3f} {b:10.3f} {c:8.3f} {d:7.3f}")
best = {}
for name, (t, agg) in {"F1@0.05": (0.05, "max"), "rater-mean": (0.05, "mean"), "F1@0.02": (0.02, "max")}.items():
    s = {x: f1_from(per_video_counts(sub, tp_at(x), t, agg)) for x in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]}
    best[name] = max(s.items(), key=lambda kv: kv[1])
print("TP with its score threshold re-tuned per metric (oracle on these videos):", {k: (v[0], round(v[1], 3)) for k, v in best.items()})
held, human = loo(sub)
s = {k: f1_from(per_video_counts(held, p, 0.05)) for k, p in {**preds, "human": human}.items()}
g0, h0 = s["grid every 1 s (no video)"], s["human"]
print("share of grid-to-human gap closed @0.05: " + "  ".join(f"{k.split(' (')[0]} {(v - g0) / (h0 - g0):+.2f}" for k, v in s.items()))
s = {k: f1_from(per_video_counts(held, p, 0.02)) for k, p in {**preds, "human": human}.items()}
g0, h0 = s["grid every 1 s (no video)"], s["human"]
print("share of grid-to-human gap closed @0.02: " + "  ".join(f"{k.split(' (')[0]} {(v - g0) / (h0 - g0):+.2f}" for k, v in s.items()))
