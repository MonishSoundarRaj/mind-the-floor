"""Validate the normalized GEBD protocol (reviewer items 2 and 3).

Normalized score at tolerance t:  (F1_m - F1_floor) / (F1_human - F1_floor)
  human  one rater per clip held out (seed 0); every method is scored against
         the remaining raters
  floor  the best no-video baseline for that tolerance, chosen on the train
         split (held-out rater there too) from evenly spaced N and grids
Reported over Rel.Dis 0.01/0.02/0.03/0.05/0.10 and their mean.

Sections:
  A  normalized scores with bootstrap 95% CIs over videos
  B  ranking stability: official metrics vs. normalized, and with fewer raters
  C  attack test: no-video strategies tuned on train to maximise the
     normalized mean, scored on val
  D  equal tuning rules: one fixed output per method vs. per-metric tuning for
     everyone (methods tuned 2-fold on val, no-video baselines on train)
"""

import os, pickle, itertools
import numpy as np
from audit_baselines import load_gt, grid, even_n, random_n
from rescore import per_video_counts, f1_from, ROOT

TOLS = [0.01, 0.02, 0.03, 0.05, 0.10]
EVEN_N = list(range(1, 13))
GRID_K = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
rng0 = np.random.default_rng(0)


def loo(gt, seed=0):
    rng = np.random.default_rng(seed)
    held, human = {}, {}
    for v, g in gt.items():
        r = g["substages_timestamps"]
        if float(g["f1_consis_avg"]) < 0.3 or len(r) < 2:
            continue
        k = int(rng.integers(len(r)))
        g2 = dict(g)
        g2["substages_timestamps"] = [x for i, x in enumerate(r) if i != k]
        held[v], human[v] = g2, list(r[k])
    return held, human


def subset_raters(held, k, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for v, g in held.items():
        r = g["substages_timestamps"]
        g2 = dict(g)
        g2["substages_timestamps"] = [r[i] for i in sorted(rng.choice(len(r), min(k, len(r)), replace=False))]
        out[v] = g2
    return out


def counts(gt, pred, t, agg="max"):
    return per_video_counts(gt, pred, t, agg)


# ---------------------------------------------------------------- predictions
va = load_gt("k400_mr345_val_min_change_duration0.3.pkl")
tr = load_gt("k400_mr345_train_min_change_duration0.3.pkl")
held_va, human_va = loo(va)
held_tr, human_tr = loo(tr)

ddm_res = pickle.load(open(os.path.join(ROOT, "data/published/ddm/result.pkl"), "rb"), encoding="latin1")
tp_cand = pickle.load(open(os.path.join(ROOT, "data/published/tp/code/multif-pred_outputs/candidates.pkl"), "rb"))
val_vids = pickle.load(open(os.path.join(ROOT, "data/published/tp/packed_val_vids.pkl"), "rb"))
head_sc = np.mean([np.load(os.path.join(ROOT, f"results/heads2/sim+diff+tf2_s{s}_val.npy")) for s in range(3)], 0)


def ddm_at(thr, vids=None):
    out = {}
    for v, r in ddm_res.items():
        if v not in va or (vids is not None and v not in vids):
            continue
        s, idx = np.asarray(r["scores"]), np.asarray(r["frame_idx"])
        keep = [idx[i] for i in range(2, len(s) - 3)
                if s[i] >= thr and s[i] == s[max(0, i - 5):i + 6].max() and (s[max(0, i - 5):i + 6] == s[i]).sum() == 1]
        out[v] = list(np.asarray(keep) / float(va[v]["fps"]))
    return out


def tp_at(thr, vids=None):
    return {v: [b / float(va[v]["fps"]) for b, s in c if s >= thr]
            for v, c in tp_cand.items() if v in va and (vids is None or v in vids)}


def head_at(thr, scope=4, vids=None):
    out = {}
    for i, v in enumerate(val_vids):
        if vids is not None and v not in vids:
            continue
        s = head_sc[i]
        out[v] = [3 * k / float(va[v]["fps"]) for k in range(len(s))
                  if s[k] >= thr and s[k] == s[max(0, k - scope):k + scope + 1].max()]
    return out


METHODS = {  # one fixed output each, as published / as decoded for F1@0.05
    "DDM-Net": ddm_at(0.53),
    "Temporal Perceiver": tp_at(0.9),
    "our head (3-seed)": head_at(0.1),
}

# ---------------------------------------------------------------- floors
print("choosing the no-video floor per tolerance on train ...", flush=True)
cands = {f"even{n}": (even_n, n) for n in EVEN_N}
cands.update({f"grid{k}": (grid, k) for k in GRID_K})
floor_cfg = {}
for t in TOLS:
    best = max(cands, key=lambda c: f1_from(counts(held_tr, cands[c][0](held_tr, cands[c][1]), t)))
    floor_cfg[t] = best
print("  floors:", floor_cfg, flush=True)
floor_pred = {t: cands[c][0](held_va, cands[c][1]) for t, c in floor_cfg.items()}


def normalized(gt_held, preds, human, floors, idx=None):
    """preds: name -> prediction dict. Returns name -> list of normalized scores per tolerance."""
    out = {m: [] for m in preds}
    for t in TOLS:
        def F(p):
            c = counts(gt_held, p, t)
            return f1_from(c if idx is None else c[idx])
        fl, hu = F(floors[t]), F(human)
        for m, p in preds.items():
            out[m].append((F(p) - fl) / (hu - fl))
    return out


# ---------------------------------------------------------------- A: CIs
print("\n== A. Normalized score, bootstrap 95% CI over videos (500 resamples) ==", flush=True)
allp = dict(METHODS)
allp["9 evenly spaced (no video)"] = even_n(held_va, 9)
allp["grid 1 s (no video)"] = grid(held_va, 1.0)
C = {}
for t in TOLS:
    C[t] = {m: counts(held_va, p, t) for m, p in allp.items()}
    C[t]["_floor"] = counts(held_va, floor_pred[t], t)
    C[t]["_human"] = counts(held_va, human_va, t)
nvid = len(C[TOLS[0]]["_human"])
boot = rng0.integers(0, nvid, size=(500, nvid))
point = {m: [] for m in allp}
dist = {m: np.zeros((500, len(TOLS))) for m in allp}
for j, t in enumerate(TOLS):
    fl, hu = f1_from(C[t]["_floor"]), f1_from(C[t]["_human"])
    flb = np.array([f1_from(C[t]["_floor"][b]) for b in boot])
    hub = np.array([f1_from(C[t]["_human"][b]) for b in boot])
    for m in allp:
        point[m].append((f1_from(C[t][m]) - fl) / (hu - fl))
        mb = np.array([f1_from(C[t][m][b]) for b in boot])
        dist[m][:, j] = (mb - flb) / (hub - flb)
print("  method                        " + "  ".join(f"{t:>14}" for t in TOLS) + "            mean")
for m in allp:
    cells = [f"{point[m][j]:+.2f}[{np.percentile(dist[m][:, j], 2.5):+.2f},{np.percentile(dist[m][:, j], 97.5):+.2f}]"
             for j in range(len(TOLS))]
    mean_d = dist[m].mean(1)
    print(f"  {m:28s}  " + "  ".join(cells) +
          f"   {np.mean(point[m]):+.2f}[{np.percentile(mean_d, 2.5):+.2f},{np.percentile(mean_d, 97.5):+.2f}]")

# ---------------------------------------------------------------- B: rankings
print("\n== B. Ranking stability ==", flush=True)
REL = np.round(np.arange(0.05, 0.51, 0.05), 2)
metrics = {
    "official F1@0.05": lambda p: f1_from(counts(va, p, 0.05)),
    "Avg F1": lambda p: float(np.mean([f1_from(counts(va, p, t)) for t in REL])),
    "rater-mean @0.05": lambda p: f1_from(counts(va, p, 0.05, "mean")),
    "F1@0.02": lambda p: f1_from(counts(va, p, 0.02)),
}
rank_preds = {"DDM-Net": METHODS["DDM-Net"], "Temporal Perceiver": METHODS["Temporal Perceiver"],
              "our head (3-seed)": METHODS["our head (3-seed)"], "9 evenly spaced (no video)": even_n(va, 9),
              "grid 1.5 s (no video)": grid(va, 1.5)}
for name, fn in metrics.items():
    s = {m: fn(p) for m, p in rank_preds.items()}
    print(f"  {name:18s}: " + " > ".join(f"{m} {v:.3f}" for m, v in sorted(s.items(), key=lambda kv: -kv[1])))
norm_full = {m: np.mean(v) for m, v in point.items() if m in rank_preds or m == "grid 1 s (no video)"}
print("  normalized mean   : " + " > ".join(f"{m} {v:+.2f}" for m, v in sorted(norm_full.items(), key=lambda kv: -kv[1])))
for k in (1, 2, 3):
    for seed in (0, 1):
        sub = subset_raters(held_va, k, seed)
        sub_floor = {t: cands[floor_cfg[t]][0](sub, cands[floor_cfg[t]][1]) for t in TOLS}
        n = normalized(sub, {**METHODS, "9 evenly spaced (no video)": even_n(sub, 9)}, human_va, sub_floor)
        print(f"  normalized, {k} held-in rater(s), seed {seed}: " +
              " > ".join(f"{m} {np.mean(v):+.2f}" for m, v in sorted(n.items(), key=lambda kv: -np.mean(kv[1]))), flush=True)

# ---------------------------------------------------------------- C: attack
print("\n== C. Attack: no-video strategies tuned on train for the normalized mean ==", flush=True)
floor_tr = {t: cands[floor_cfg[t]][0](held_tr, cands[floor_cfg[t]][1]) for t in TOLS}
rel_tr = np.concatenate([np.asarray(x) / float(g["video_duration"])
                         for g in tr.values() for x in g["substages_timestamps"] if len(x)])


def prior_pos(gt, n):
    h, e = np.histogram(rel_tr, bins=100, range=(0, 1))
    h = np.convolve(h, np.ones(3) / 3, mode="same")
    c = (e[:-1] + e[1:]) / 2
    picks = []
    for i in np.argsort(-h):
        if all(abs(c[i] - p) >= 0.05 for p in picks):
            picks.append(c[i])
        if len(picks) == n:
            break
    return {v: [p * float(g["video_duration"]) for p in sorted(picks)] for v, g in gt.items()}


def phased_grid(gt, kp):
    k, ph = kp
    return {v: list(np.arange(k * ph, float(g["video_duration"]), k)) for v, g in gt.items()}


def jitter_even(gt, n, seed=0):
    r = np.random.default_rng(seed)
    out = {}
    for v, g in gt.items():
        d = float(g["video_duration"])
        out[v] = sorted(np.clip(np.arange(1, n + 1) * d / (n + 1) + r.normal(0, 0.1, n), 0, d))
    return out


families = {
    "phased grid": (phased_grid, [(k, ph) for k in GRID_K for ph in (0.25, 0.5, 0.75)]),
    "learned prior positions": (prior_pos, list(range(1, 13))),
    "random positions": (random_n, list(range(1, 13))),
    "evenly spaced + jitter": (jitter_even, list(range(3, 13))),
}
for fam, (fn, params) in families.items():
    best = max(params, key=lambda q: np.mean(normalized(held_tr, {"x": fn(held_tr, q)}, human_tr, floor_tr)["x"]))
    val_score = np.mean(normalized(held_va, {"x": fn(held_va, best)}, human_va, floor_pred)["x"])
    print(f"  {fam:26s} best on train {best}: val normalized mean {val_score:+.3f}", flush=True)

# ---------------------------------------------------------------- D: equal tuning
print("\n== D. Equal tuning rules ==", flush=True)
vids = sorted(v for v in va if float(va[v]["f1_consis_avg"]) >= 0.3)
perm = rng0.permutation(len(vids))
folds = [set(vids[i] for i in perm[::2]), set(vids[i] for i in perm[1::2])]
tunable = {"DDM-Net": (ddm_at, [0.3, 0.4, 0.5, 0.53, 0.6, 0.7, 0.8]),
           "Temporal Perceiver": (tp_at, [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]),
           "our head (3-seed)": (head_at, [0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3])}
mdefs = {"official F1@0.05": (0.05, "max"), "rater-mean @0.05": (0.05, "mean"), "F1@0.02": (0.02, "max")}
print("  per-metric tuned (methods: threshold chosen 2-fold on val; no-video: chosen on train)")
for name, (t, agg) in mdefs.items():
    row = {}
    for m, (fn, ths) in tunable.items():
        sc = []
        for a in (0, 1):
            tune_g = {v: va[v] for v in folds[a]}
            test_g = {v: va[v] for v in folds[1 - a]}
            bt = max(ths, key=lambda x: f1_from(counts(tune_g, fn(x, vids=folds[a]), t, agg)))
            sc.append(f1_from(counts(test_g, fn(bt, vids=folds[1 - a]), t, agg)))
        row[m] = np.mean(sc)
    bn = max(cands, key=lambda c: f1_from(counts(tr, cands[c][0](tr, cands[c][1]), t, agg)))
    row[f"no video ({bn})"] = f1_from(counts(va, cands[bn][0](va, cands[bn][1]), t, agg))
    print(f"  {name:18s}: " + "  ".join(f"{m} {v:.3f}" for m, v in row.items()), flush=True)
print("  fixed outputs (one output per method; no video = 9 evenly spaced, chosen for F1@0.05 on train)")
fixed = {**METHODS, "9 evenly spaced (no video)": even_n(va, 9)}
for name, (t, agg) in mdefs.items():
    print(f"  {name:18s}: " + "  ".join(f"{m} {f1_from(counts(va, p, t, agg)):.3f}" for m, p in fixed.items()))
print(f"  {'Avg F1':18s}: " + "  ".join(f"{m} {metrics['Avg F1'](p):.3f}" for m, p in fixed.items()))
