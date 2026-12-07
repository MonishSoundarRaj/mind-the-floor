"""Content-free floors for more temporal-grounding benchmarks. No video frame is read.

Reuses iou / score / best_window / text_knn from blind_vtg.py (loaded by path), so the
floors are the same three as in blind_vtg*.py:
  whole video         [0, D]; no tuning
  best fixed window   one relative window [a, b] (0.02 grid), tuned for mean IoU on the train
                      split; on a benchmark without a train split it is chosen on the test set
                      itself and labelled "hindsight (upper bound)"
  text kNN            TF-IDF over train queries, median relative window of the 50 nearest
                      (query words + D only); only where a train split exists

Benchmarks (annotations in data/vtg_extra/<name>/, treated as untrusted data; run with
python3 -I; nothing inside the downloads is executed):
  Charades-CD, ActivityNet-CD  (Yuan et al. 2021) test_ood / test_iid, tuned on their train.
      Metrics: R@1 IoU 0.3/0.5/0.7, mIoU, and the paper's dR@1,IoU@m (IoU hit times
      (1-|ps-gs|/D)(1-|pe-ge|/D)).
  TACoS  2D-TAN split (train/val/test json), test; tuned on train. R@1 IoU 0.3/0.5/0.7, mIoU.
  DiDeMo  official 5-s segment convention (LocalizingMoments utils/eval.py): R@1, R@5 and mIoU
      over the top 3 of 4 annotators; 21 candidate moments. The fixed floor is the paper's
      moment-frequency prior (train); text kNN ranks the 21 moments by their frequency among
      the 50 nearest train queries. Also an approximate seconds view (R@1 IoU, mIoU) because
      video-LLM papers report DiDeMo in seconds: GT = most common annotator moment,
      D = 5 x num_segments.
  YouCook2  (a) step grounding: each step sentence -> its span, val, tuned on train;
      (b) dense-captioning localisation F1 as video-LLM papers report it (TimeChat /
      Vid2Seq eval_dvc.py: per video, P and R averaged over IoU > 0.3/0.5/0.7/0.9,
      F1 = 2PR/(P+R), averaged over videos): K equal segments tiling [a D, b D], K/a/b
      tuned on train.
  HiREST  (a) moment retrieval (official task 2: prompt -> one moment in a relevant video),
      R@IoU 0.5/0.7 (+0.3, mIoU), on val (the released test file has placeholder bounds
      [0, 1]) and on a derived test set (507 of 776 pairs; moment = span of its annotated
      steps, an identity that holds on all 550 train moments with steps); tuned on train.
      (b) step grounding (step caption -> its span in the full
      video, as TVGBench uses HiREST), val and test (test steps from
      formatted_moment_evaluation_gt.json); tuned on train steps.
  VUE-TR, VUE-TR-V2  (Vidi / Vidi2) official qa_eval.py metrics, reimplemented: AUC over
      thresholds 0..1 of IoU (vs. the union of GT spans), precision and recall; predictions
      floored/ceiled to whole seconds. No train split, so the fixed window is hindsight.
      The reimplementation is checked against the released model predictions.
  V-STaR  temporal grounding ("when" chain-1 question), R1@IoU 0.3/0.5/0.7 and m_tIoU,
      D = round(frame_count / fps, 2) as in its eval.py. No train split.
  MomentSeeker  annotations give no video durations, so no floor can be computed; we
      report only an upper bound on the whole-video floor using D >= last annotated end.

Usage: python3 -I blind_vtg4.py   (writes results/floors_extra.json)
"""

import importlib.util, json, math, os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("blind_vtg", os.path.join(ROOT, "blind_vtg.py"))
bv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bv)
iou, score, best_window, text_knn = bv.iou, bv.score, bv.best_window, bv.text_knn
X = os.path.join(ROOT, "data/vtg_extra")
OUT = os.path.join(ROOT, "results/floors_extra.json")

UNTUNED, TRAIN, HINDSIGHT = "none (untuned)", "train-tuned", "hindsight (upper bound)"


def load(*p):
    with open(os.path.join(X, *p)) as f:
        return json.load(f)


def r1(v, nd=2):
    return None if v is None else round(float(v), nd)


def share(x):
    """Share of the video covered by the GT (union of GT spans, clipped to [0, D])."""
    D = x[1]
    spans = sorted([max(0.0, s), min(D, e)] for s, e in x[2] if min(D, e) > max(0.0, s))
    tot, cur = 0.0, None
    for s, e in spans:
        if cur is None or s > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    if cur:
        tot += cur[1] - cur[0]
    return tot / D


# ---------------------------------------------------------------- loaders

def charades_cd(split):
    out = []
    for v in load("charades_cd", f"charades_{split}.json").values():
        D = float(v["video_duration"])
        for (s, e), q in zip(v["timestamps"], v["sentences"]):
            out.append((q.strip(), D, [[float(s), min(float(e), D)]]))
    return out


def anet_cd(split):
    out = []
    for v in load("anet_cd", f"anet_{split}.json").values():
        D = float(v["duration"])
        for (s, e), q in zip(v["timestamps"], v["sentences"]):
            out.append((q.strip(), D, [[float(s), float(e)]]))
    return out


def tacos(split):
    """2D-TAN loader convention: D = num_frames / fps, frames -> s, drop s >= e, clip to D."""
    out = []
    for v in load("tacos", f"{split}.json").values():
        fps = float(v["fps"])
        D = v["num_frames"] / fps
        for (s, e), q in zip(v["timestamps"], v["sentences"]):
            if s < e:
                out.append((q.strip(), D, [[max(s / fps, 0.0), min(e / fps, D)]]))
    return out


def youcook2(subset):
    db = load("youcook2", "youcookii_annotations_trainval.json")["database"]
    vids = {k: v for k, v in db.items() if v["subset"] == subset}
    steps = [(a["sentence"].strip(), float(v["duration"]), [[float(a["segment"][0]), float(a["segment"][1])]])
             for v in vids.values() for a in v["annotations"]]
    videos = [(float(v["duration"]), np.array([a["segment"] for a in v["annotations"]], float)) for v in vids.values()]
    return steps, videos


def hirest_mr(split):
    out = []
    for prompt, vids in load("hirest", f"all_data_{split}.json").items():
        for e in vids.values():
            if e["clip"]:
                out.append((prompt.strip(), float(e["v_duration"]), [[float(e["bounds"][0]), float(e["bounds"][1])]]))
    return out


def hirest_mr_test_derived():
    """Test moment GT is not in all_data_test.json (bounds are [0, 1]); rebuild it as the span of
    the annotated steps in formatted_moment_evaluation_gt.json (moment = [first step start,
    last step end] holds for every train moment with steps)."""
    g = load("hirest", "formatted_moment_evaluation_gt.json")
    out = []
    for prompt, vids in load("hirest", "all_data_test.json").items():
        for vid, e in vids.items():
            if e["clip"] and vid in g:
                b = g[vid]["bounds"]
                out.append((prompt.strip(), float(e["v_duration"]), [[float(b[0][0]), float(b[-1][1])]]))
    return out


def hirest_moment_equals_steps(split="train"):
    n = m = 0
    for vids in load("hirest", f"all_data_{split}.json").values():
        for e in vids.values():
            if e["clip"] and e["steps"]:
                n += 1
                m += e["steps"][0]["absolute_bounds"][0] == e["bounds"][0] and e["steps"][-1]["absolute_bounds"][1] == e["bounds"][1]
    return m, n


def didemo_seconds(data):
    """Seconds view of DiDeMo used by some video-LLM papers. Approximation: GT = the most common
    annotator moment (ties -> first listed), segment i..j -> [5i, 5(j+1)] s, D = 5 * num_segments."""
    out = []
    for d in data:
        ts = [tuple(t) for t in d["times"]]
        i, j = max(ts, key=lambda t: (ts.count(t), -ts.index(t)))
        D = 5.0 * d["num_segments"]
        out.append((d["description"].strip(), D, [[5.0 * i, min(5.0 * (j + 1), D)]]))
    return out


def hirest_steps(split):
    seen, out = set(), []
    if split == "test":
        dur = {k: float(e["v_duration"]) for p in load("hirest", "all_data_test.json").values() for k, e in p.items()}
        for vid, g in load("hirest", "formatted_moment_evaluation_gt.json").items():
            for c in g["captions"]:
                key = (vid, c["sentence"], c["start"], c["end"])
                if key not in seen:
                    seen.add(key)
                    out.append((c["sentence"].strip(), dur[vid], [[float(c["start"]), float(c["end"])]]))
        return out
    for vids in load("hirest", f"all_data_{split}.json").values():
        for vid, e in vids.items():
            if e["clip"]:
                for s in e["steps"]:
                    a, b = s["absolute_bounds"]
                    key = (vid, s["heading"], a, b)
                    if key not in seen:
                        seen.add(key)
                        out.append((s["heading"].strip(), float(e["v_duration"]), [[float(a), float(b)]]))
    return out


def vue(name):
    path = {"VUE-TR": ("vue_tr", "VUE-TR_ground_truth.json"), "VUE-TR-V2": ("vue_tr_v2", "VUE-TRv2_ground_truth.json")}[name]
    return [(r["query"], float(r["duration"]), [[float(a), float(b)] for a, b in r["gt"]], r) for r in load(*path)]


def vstar():
    return [(r["temporal_question"], round(r["frame_count"] / r["fps"], 2), [[float(r["timestamps"][0]), float(r["timestamps"][1])]])
            for r in load("vstar", "V_STaR_test.json")]


# ---------------------------------------------------------------- metrics

def ious_best(preds, data):
    return np.array([max(iou(p, g) for g in x[2]) for p, x in zip(preds, data)])


def std_metrics(preds, data):
    return {k: r1(v) for k, v in score(preds, data).items()}


def dr_metrics(preds, data, ms=(0.1, 0.3, 0.5, 0.7, 0.9)):
    """Yuan et al. 2021 eq. 2: dR@1,IoU@m = mean(1[IoU>=m] * (1-|ps-gs|/D) * (1-|pe-ge|/D))."""
    I = ious_best(preds, data)
    a = np.array([(1 - abs(p[0] - x[2][0][0]) / x[1]) * (1 - abs(p[1] - x[2][0][1]) / x[1]) for p, x in zip(preds, data)])
    return {f"dR@{m}": r1(100 * np.mean((I >= m) * a)) for m in ms}


def floor_rows(train, test, tuning_split="train"):
    """Whole video, best fixed window and text kNN as {name: (preds, tuning, extra)}."""
    rows = {"whole video": ([(0.0, x[1]) for x in test], UNTUNED, {})}
    src = train if train else test
    a, b = best_window([x[:3] for x in src])
    tag = TRAIN if train else HINDSIGHT
    rows["best fixed window"] = ([(a * x[1], b * x[1]) for x in test], tag, {"window": [r1(a), r1(b)], "tuned_on": tuning_split if train else "test (hindsight)"})
    if train:
        rows["text kNN (query + length)"] = (text_knn([x[:3] for x in train], [x[:3] for x in test]), TRAIN, {"k": 50, "tuned_on": tuning_split})
    return rows


def split_block(test, rows, metric_fns):
    blk = {"n_queries": len(test), "mean_moment_share_pct": r1(100 * np.mean([share(x) for x in test])), "floors": {}}
    for name, (preds, tag, extra) in rows.items():
        m = {}
        for fn in metric_fns:
            m.update(fn(preds, test))
        blk["floors"][name] = {"tuning": tag, **extra, "metrics": m}
    return blk


# DiDeMo -------------------------------------------------------------------

MOMENTS = [(i, j) for i in range(6) for j in range(i, 6)]


def didemo_iou(p, g):
    inter = max(0, min(p[1], g[1]) + 1 - max(p[0], g[0]))
    union = max(p[1], g[1]) + 1 - min(p[0], g[0])
    return inter / union


def didemo_eval(ranked, data, with_r5=True):
    """utils/eval.py of LocalizingMoments: mean of the best 3 IoUs / ranks over annotators."""
    avg_iou, avg_rank = [], []
    for s, d in zip(ranked, data):
        ious = [didemo_iou(s[0], t) for t in d["times"]]
        avg_iou.append(np.mean(np.sort(ious)[-3:]))
        ranks = [s.index(tuple(t)) + 1 if tuple(t) in s else 99 for t in d["times"]]
        avg_rank.append(np.mean(np.sort(ranks)[:3]))
    avg_rank = np.array(avg_rank)
    out = {"R@1": r1(100 * np.mean(avg_rank <= 1)), "R@5": r1(100 * np.mean(avg_rank <= 5)) if with_r5 else None,
           "mIoU": r1(100 * np.mean(avg_iou))}
    return out


def didemo_prior(train):
    freq = {}
    for d in train:
        for t in d["times"]:
            freq[tuple(t)] = freq.get(tuple(t), 0) + 1
    prior = sorted(freq, key=freq.get, reverse=True)  # same tie order as eval.py
    return prior + [m for m in MOMENTS if m not in prior], freq


def didemo_knn(train, test, prior, k=50):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    A = vec.fit_transform([d["description"] for d in train])
    B = vec.transform([d["description"] for d in test])
    pos = {m: i for i, m in enumerate(prior)}
    out = []
    for i in range(B.shape[0]):
        sims = (A @ B[i].T).toarray().ravel()
        nn = np.argpartition(-sims, k)[:k]
        cnt = {}
        for j in nn:
            for t in train[j]["times"]:
                cnt[tuple(t)] = cnt.get(tuple(t), 0) + 1
        out.append(sorted(prior, key=lambda m: (-cnt.get(m, 0), pos[m])))
    return out


# YouCook2 dense-captioning localisation F1 --------------------------------

def dvc_f1(pred_by_video, videos, ths=(0.3, 0.5, 0.7, 0.9)):
    """TimeChat metrics/dvc/eval_dvc.py: per video P/R with IoU > t, averaged over t; F1 per
    video, then averaged over videos (also returns the video-averaged P and R)."""
    Ps, Rs, Fs = [], [], []
    for P_, (D, G) in zip(pred_by_video, videos):
        P_ = np.asarray(P_, float)
        inter = np.clip(np.minimum(P_[:, None, 1], G[None, :, 1]) - np.maximum(P_[:, None, 0], G[None, :, 0]), 0, None)
        union = np.minimum(np.maximum(P_[:, None, 1], G[None, :, 1]) - np.minimum(P_[:, None, 0], G[None, :, 0]),
                           (P_[:, None, 1] - P_[:, None, 0]) + (G[None, :, 1] - G[None, :, 0]))
        M = inter / (union + 1e-8)
        p = np.mean([np.mean((M > t).any(axis=1)) for t in ths])
        r = np.mean([np.mean((M > t).any(axis=0)) for t in ths])
        Ps.append(p); Rs.append(r); Fs.append(2 * p * r / (p + r) if p + r > 0 else 0.0)
    mp, mr = np.mean(Ps), np.mean(Rs)
    return {"F1": r1(100 * np.mean(Fs)), "Precision": r1(100 * mp), "Recall": r1(100 * mr),
            "F1_of_mean_P_R": r1(200 * mp * mr / (mp + mr)) if mp + mr > 0 else 0.0}


def tiling(D, K, a, b):
    edges = np.linspace(a * D, b * D, K + 1)
    return np.stack([edges[:-1], edges[1:]], 1)


def tune_tiling(videos):
    best, bv_ = None, -1
    for K in range(1, 21):
        for a in np.arange(0.0, 0.301, 0.05):
            for b in np.arange(0.70, 1.0001, 0.05):
                f = dvc_f1([tiling(D, K, a, b) for D, _ in videos], videos)["F1"]
                if f > bv_:
                    best, bv_ = (K, round(a, 2), round(b, 2)), f
    K, a0, b0 = best
    for a in np.arange(max(0, a0 - 0.04), a0 + 0.041, 0.01):          # local refinement
        for b in np.arange(b0 - 0.04, min(1.0, b0 + 0.04) + 1e-9, 0.01):
            f = dvc_f1([tiling(D, K, a, b) for D, _ in videos], videos)["F1"]
            if f > bv_:
                best, bv_ = (K, round(a, 2), round(b, 2)), f
    return best


# VUE-TR official metrics (qa_eval.py, reimplemented) ------------------------

THR = np.linspace(0, 1, 101)
_trap = getattr(np, "trapezoid", None) or np.trapz


def _prep(ans):
    if len(ans) == 0 or (len(ans) == 1 and len(ans[0]) == 0):
        return np.zeros((0, 2))
    a = np.array(ans, float)
    a[:, 0], a[:, 1] = np.floor(a[:, 0]), np.ceil(a[:, 1])
    return a


def _merge(iv):
    if len(iv) == 0:
        return np.zeros((0, 2))
    iv = iv[np.argsort(iv[:, 0])]
    m = [iv[0].copy()]
    for s, e in iv[1:]:
        if s <= m[-1][1]:
            m[-1][1] = max(m[-1][1], e)
        else:
            m.append(np.array([s, e]))
    return np.array(m)


def vue_iou(pred, gt):
    if len(pred) == 0:
        return 0.0
    pred = _merge(pred)
    pred = pred[pred[:, 0] <= pred[:, 1]]
    lg = np.sum(gt[:, 1] - gt[:, 0])
    inter = sum(max(0.0, min(p[1], g[1]) - max(p[0], g[0])) for p in pred for g in gt)
    u = np.sum(pred[:, 1] - pred[:, 0]) + lg - inter
    return float(np.clip(inter / (u + 1e-16), 0, 1))


def _inter_len(i1, i2):
    i = j = 0
    tot = 0.0
    while i < len(i1) and j < len(i2):
        a0, a1 = i1[i]
        b0, b1 = i2[j]
        if a0 <= b1 and b0 <= a1:
            tot += min(a1, b1) - max(a0, b0)
        if a1 < b1:
            i += 1
        else:
            j += 1
    return tot


def vue_metrics(answers, items, v2=False):
    """answers: list of span lists (raw, before floor/ceil); items: GT records."""
    n = len(items)
    P, R, I = [], [], np.zeros(n)
    for k, (ans, it) in enumerate(zip(answers, items)):
        pred = _prep(ans)
        gt = np.array(it["gt"], float)
        I[k] = vue_iou(pred, gt)
        g = [[min(x), max(x)] for x in it["gt"] if len(x) == 2]
        p = [[min(x), max(x)] for x in pred.tolist() if len(x) == 2]
        inter = _inter_len(g, p)
        lg, lp = sum(b - a for a, b in g), sum(b - a for a, b in p)
        if lg != 0:
            R.append(inter / lg)
        if v2 and lg == 0 and lp == 0:
            P.append(1.0)
        elif lp != 0:
            P.append(inter / lp)
    P, R = np.array(P), np.array(R)
    iou_auc = _trap([np.sum(I > t) / (n + 1e-16) for t in THR], THR)
    p_auc = _trap([np.mean(P >= t) for t in THR], THR)
    r_auc = _trap([np.mean(R >= t) for t in THR], THR)
    return {"IoU_AUC": r1(100 * iou_auc), "Precision_AUC": r1(100 * p_auc), "Recall_AUC": r1(100 * r_auc),
            "mIoU": r1(100 * I.mean()), "R@0.3": r1(100 * np.mean(I >= 0.3)), "R@0.5": r1(100 * np.mean(I >= 0.5)),
            "R@0.7": r1(100 * np.mean(I >= 0.7))}


def vue_hindsight_window(data):
    """Fixed relative window maximising the official IoU AUC on the test set itself."""
    Dv = np.array([x[1] for x in data])
    m = max(len(x[2]) for x in data)
    G = np.zeros((len(data), m, 2))
    for i, x in enumerate(data):
        G[i, :len(x[2])] = x[2]
    lg = (G[:, :, 1] - G[:, :, 0]).sum(1)
    best, bv_ = (0.0, 1.0), -1
    for a in np.arange(0, 0.96, 0.02):
        for b in np.arange(a + 0.04, 1.0001, 0.02):
            ps, pe = np.floor(a * Dv), np.ceil(b * Dv)
            inter = np.clip(np.minimum(pe[:, None], G[:, :, 1]) - np.maximum(ps[:, None], G[:, :, 0]), 0, None).sum(1)
            I = np.clip(inter / ((pe - ps) + lg - inter + 1e-16), 0, 1)
            auc = _trap([np.mean(I > t) for t in THR], THR)
            if auc > bv_:
                best, bv_ = (a, b), auc
    return best


# ---------------------------------------------------------------- main

def main():
    res = {"script": "blind_vtg4.py", "note": "All numbers in percent. 'tuning' says how each floor was set: "
           "untuned, train-tuned (train split only), or hindsight (chosen on the evaluated split; an upper bound).",
           "reproduction_check": {}, "validation": {}, "benchmarks": {}, "skipped": {}}

    # 0. reproduce Charades-STA (VTG_FINDINGS.md: whole video mIoU 27.1, best fixed window 30.5)
    tr, te = bv.charades()
    te = te["test"]
    a, b = best_window(tr)
    w = score([(0.0, x[1]) for x in te], te)["mIoU"]
    f = score([(a * x[1], b * x[1]) for x in te], te)["mIoU"]
    res["reproduction_check"]["Charades-STA test"] = {"n": len(te), "whole_video_mIoU": r1(w, 1), "best_fixed_window_mIoU": r1(f, 1),
                                                      "window": [r1(a), r1(b)], "expected": [27.1, 30.5]}
    assert (round(w, 1), round(f, 1)) == (27.1, 30.5), "Charades-STA reproduction failed"
    print(f"Charades-STA reproduction: whole {w:.1f}, fixed {f:.1f} [{a:.2f},{b:.2f}]  OK")

    # 1. Charades-CD / ActivityNet-CD
    yuan_predictall = {  # Yuan et al. 2021 (arXiv 2101.09028) Table 2, PredictAll, dR@1,IoU@{0.1,0.3,0.5,0.7,0.9}
        ("Charades-CD", "test_iid"): [31.04, 10.93, 0.00, 0.00, 0.00], ("Charades-CD", "test_ood"): [37.43, 27.13, 0.06, 0.00, 0.00],
        ("ActivityNet-CD", "test_iid"): [36.43, 29.62, 20.05, 12.45, 7.83], ("ActivityNet-CD", "test_ood"): [21.87, 9.01, 0.00, 0.00, 0.00]}
    yuan_sizes = {("Charades-CD", "train"): 11071, ("Charades-CD", "test_iid"): 823, ("Charades-CD", "test_ood"): 3375,
                  ("ActivityNet-CD", "train"): 51415, ("ActivityNet-CD", "test_iid"): 3443, ("ActivityNet-CD", "test_ood"): 13578}
    for name, loader, src in [("Charades-CD", charades_cd, "https://github.com/yytzsy/grounding_changing_distribution/tree/main/Charades-CD"),
                              ("ActivityNet-CD", anet_cd, "https://github.com/yytzsy/grounding_changing_distribution/tree/main/ActivityNet-CD")]:
        train = loader("train")
        blk = {"source": src, "licence": "no licence file in repo; derived from Charades-STA / ActivityNet Captions",
               "metric": "R@1 IoU 0.3/0.5/0.7, mIoU (best-matching GT); dR@1,IoU@m of Yuan et al. 2021 eq. 2",
               "n_train": len(train), "splits": {}}
        for split in ["test_ood", "test_iid"]:
            test = loader(split)
            rows = floor_rows(train, test)
            blk["splits"][split] = split_block(test, rows, [std_metrics, dr_metrics])
            got = list(dr_metrics(rows["whole video"][0], test).values())
            res["validation"][f"{name} {split} whole video vs Yuan Table 2 PredictAll (dR@1, m=0.1..0.9)"] = {
                "ours": got, "published": yuan_predictall[(name, split)], "n_ours": len(test), "n_published": yuan_sizes[(name, split)]}
        res["validation"][f"{name} train size"] = {"ours": len(train), "published": yuan_sizes[(name, "train")]}
        res["benchmarks"][name] = blk
        print(name, "done")

    # 2. TACoS
    train, test = tacos("train"), tacos("test")
    res["benchmarks"]["TACoS"] = {"source": "https://github.com/microsoft/2D-TAN/tree/master/2D-TAN/data/TACoS",
                                  "licence": "TACoS (MPII) annotations as redistributed in the 2D-TAN repo (repo licence: 'Other')",
                                  "metric": "R@1 IoU 0.3/0.5/0.7, mIoU", "n_train": len(train),
                                  "note": "2D-TAN json has 9,790 / 4,436 / 4,001 queries (train/val/test); some papers cite 4,083 test queries from an older release",
                                  "splits": {"test": split_block(test, floor_rows(train, test), [std_metrics])}}
    print("TACoS done")

    # 3. DiDeMo
    tr, va, te = (load("didemo", f"{s}_data.json") for s in ("train", "val", "test"))
    prior, _ = didemo_prior(tr)
    res["validation"]["DiDeMo val moment-frequency prior vs utils/eval.py docstring (R@1, R@5, mIoU)"] = {
        "ours": list(didemo_eval([prior] * len(va), va).values()), "published": [18.6842, 68.6842, 25.2216]}
    blk = {"source": "https://github.com/LisaAnne/LocalizingMoments/tree/master/data", "licence": "BSD 2-Clause (repo README); videos CC (YFCC100M)",
           "metric": "official: R@1, R@5, mIoU over 5-s segments, best 3 of 4 annotators (utils/eval.py)", "n_train": len(tr), "splits": {}}
    knn_rank = None
    for split, data in [("test", te), ("val", va)]:
        whole = [[(0, d["num_segments"] - 1)] for d in data]
        knn_rank = didemo_knn(tr, data, prior)
        shares = [np.mean([(t[1] - t[0] + 1) / d["num_segments"] for t in d["times"]]) for d in data]
        blk["splits"][split] = {"n_queries": len(data), "mean_moment_share_pct": r1(100 * np.mean(shares)),
                                "mean_moment_share_note": "segments / num_segments, averaged over annotators",
                                "floors": {
                                    "whole video": {"tuning": UNTUNED, "metrics": didemo_eval(whole, data, with_r5=False)},
                                    "best fixed window (moment-frequency prior)": {"tuning": TRAIN, "window_segments": list(prior[0]), "metrics": didemo_eval([prior] * len(data), data)},
                                    "text kNN (query)": {"tuning": TRAIN, "k": 50, "metrics": didemo_eval(knn_rank, data)}}}
    s_tr, s_te = didemo_seconds(tr), didemo_seconds(te)
    blk["splits"]["test (seconds view, approximate)"] = {
        "metric": "R@1 IoU 0.3/0.5/0.7, mIoU in seconds; GT = most common annotator moment, D = 5 x num_segments (approximation; true D <= 30 s)",
        **split_block(s_te, floor_rows(s_tr, s_te), [std_metrics])}
    res["benchmarks"]["DiDeMo"] = blk
    print("DiDeMo done")

    # 4. YouCook2
    tr_steps, tr_videos = youcook2("training")
    va_steps, va_videos = youcook2("validation")
    blk = {"source": "http://youcook2.eecs.umich.edu/static/YouCookII/youcookii_annotations_trainval.tar.gz",
           "licence": "YouCook2 annotations, research use (see licence note in report)", "n_train_steps": len(tr_steps),
           "n_train_videos": len(tr_videos), "splits": {}}
    blk["splits"]["val (step grounding)"] = {"metric": "R@1 IoU 0.3/0.5/0.7, mIoU",
                                             **split_block(va_steps, floor_rows(tr_steps, va_steps), [std_metrics])}
    K, a, b = tune_tiling(tr_videos)
    blk["splits"]["val (dense-captioning localisation)"] = {
        "metric": "TimeChat/Vid2Seq eval_dvc.py localisation: per-video P, R over IoU > 0.3/0.5/0.7/0.9; F1 per video, averaged",
        "n_videos": len(va_videos), "n_segments": int(sum(len(G) for _, G in va_videos)),
        "mean_moment_share_pct": r1(100 * np.mean([np.mean((G[:, 1] - G[:, 0]) / D) for D, G in va_videos])),
        "floors": {"whole video (1 segment)": {"tuning": UNTUNED, "metrics": dvc_f1([tiling(D, 1, 0, 1) for D, _ in va_videos], va_videos)},
                   f"fixed tiling (K={K} equal segments over [{a:.2f},{b:.2f}] D)": {
                       "tuning": TRAIN, "K": K, "window": [a, b], "train_F1": dvc_f1([tiling(D, K, a, b) for D, _ in tr_videos], tr_videos)["F1"],
                       "metrics": dvc_f1([tiling(D, K, a, b) for D, _ in va_videos], va_videos)}}}
    res["benchmarks"]["YouCook2"] = blk
    print("YouCook2 done")

    # 5. HiREST
    mr_tr, mr_va = hirest_mr("train"), hirest_mr("val")
    st_tr, st_va, st_te = hirest_steps("train"), hirest_steps("val"), hirest_steps("test")
    blk = {"source": "https://github.com/j-min/HiREST/tree/main/data (splits/, evaluation/formatted_moment_evaluation_gt.json)",
           "licence": "MIT (repo LICENSE)", "splits": {}}
    blk["splits"]["val (moment retrieval)"] = {"metric": "official task 2: R@IoU 0.5/0.7 over (prompt, relevant video) pairs; R@0.3 and mIoU added",
                                               "n_train": len(mr_tr), **split_block(mr_va, floor_rows(mr_tr, mr_va), [std_metrics])}
    mr_te = hirest_mr_test_derived()
    m, n = hirest_moment_equals_steps("train")
    res["validation"]["HiREST train: moment == [first step start, last step end] (count, of moments with steps)"] = {"ours": [m, n]}
    blk["splits"]["test (moment retrieval, derived GT)"] = {
        "metric": "as val; GT rebuilt from the step annotations of formatted_moment_evaluation_gt.json (covers 507 of 776 test pairs)",
        "n_train": len(mr_tr), **split_block(mr_te, floor_rows(mr_tr, mr_te), [std_metrics])}
    for split, data in [("val (step grounding)", st_va), ("test (step grounding)", st_te)]:
        blk["splits"][split] = {"metric": "R@1 IoU 0.3/0.5/0.7, mIoU (step caption -> span in full video, as in TVGBench)",
                                "n_train": len(st_tr), **split_block(data, floor_rows(st_tr, data), [std_metrics])}
    res["benchmarks"]["HiREST"] = blk
    print("HiREST done")

    # 6. VUE-TR and VUE-TR-V2 (no train split)
    for name, folder, v2, checks in [
            ("VUE-TR", "vue_tr", False, {"GPT-4o": "results_GPT-4o.json", "Gemini-2.5-Pro": "results_Gemini-2.5-Pro.json", "Vidi": "results_Vidi.json"}),
            ("VUE-TR-V2", "vue_tr_v2", True, {"GPT-5": "results_GPT-5.json", "Gemini-3-Pro-Prev": "results_Gemini-3-Pro-Prev.json"})]:
        data = vue(name)
        items = [x[3] for x in data]
        byid = {it["query_id"]: it for it in items}
        table = {}
        with open(os.path.join(X, folder, "results_table.csv")) as f:
            for line in f.read().splitlines()[1:]:
                attr, meth, p, r, i = line.split(",")
                if attr == "overall":
                    table[meth] = [float(p.rstrip("%")), float(r.rstrip("%")), float(i.rstrip("%"))]
        for meth, fn in checks.items():
            preds = load(folder, fn)
            its = [byid[p.get("query_id", p.get("id"))] for p in preds]
            m = vue_metrics([p["answer"] for p in preds], its, v2=v2)
            res["validation"][f"{name} {meth} reimplemented metric vs released results_table.csv (P, R, IoU AUC)"] = {
                "ours": [m["Precision_AUC"], m["Recall_AUC"], m["IoU_AUC"]], "published": table.get(meth)}
        a, b = vue_hindsight_window(data)
        floors = {"whole video": {"tuning": UNTUNED, "metrics": vue_metrics([[[0.0, x[1]]] for x in data], items, v2)},
                  "best fixed window": {"tuning": HINDSIGHT, "window": [r1(a), r1(b)], "tuned_on": "test (hindsight), for IoU AUC",
                                        "metrics": vue_metrics([[[a * x[1], b * x[1]]] for x in data], items, v2)}}
        res["benchmarks"][name] = {
            "source": f"https://github.com/bytedance/vidi/tree/main/{'VUE_TR' if not v2 else 'VUE_TR_V2'}", "licence": "CC BY-NC 4.0 (repo LICENSE.txt)",
            "metric": "official qa_eval.py: AUC of IoU / precision / recall over thresholds 0..1 (IoU vs union of GT spans; predictions floored/ceiled to seconds); mIoU and R@ added",
            "splits": {"test": {"n_queries": len(data), "mean_moment_share_pct": r1(100 * np.mean([share(x) for x in data])), "floors": floors}}}
        print(name, "done")

    # 7. V-STaR temporal grounding (no train split)
    data = vstar()
    res["benchmarks"]["V-STaR (temporal grounding)"] = {
        "source": "https://huggingface.co/datasets/V-STaR-Bench/V-STaR (V_STaR_test.json)", "licence": "CC BY-NC-SA 4.0 (dataset card)",
        "metric": "R1@IoU 0.3/0.5/0.7 and m_tIoU (eval.py), chain-1 temporal question; D = round(frame_count/fps, 2)",
        "splits": {"test": split_block(data, floor_rows(None, data), [std_metrics])}}
    print("V-STaR done")

    # 8. MomentSeeker: not used. Its dataset card declares agreement fields (the repo was not gated when checked), so
    # the annotations were deleted unused; they also carry no video durations, so no floor could be computed anyway.
    res["skipped"]["MomentSeeker"] = {"reason": "dataset card declares agreement fields; not used (and no video durations)",
                                      "source": "https://huggingface.co/datasets/avery00/MomentSeeker"}
    res["skipped"]["CG-Bench"] = {"reason": "Hugging Face dataset CG-Bench/CG-Bench is gated (login + agreement); third-party mirrors not used"}
    res["skipped"]["Ego4D-NLQ, MAD"] = {"reason": "licence agreement required"}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
