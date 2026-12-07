"""floorcheck score: the official grounding numbers, next to the content-free floor and scores that separate where
the model looked from how long it said the moment lasts.

Definitions (those of the Mind the Floor paper; scores are in %, except where noted):
  unparsed      no predicted span, zero or negative length, or a start at or after the video end (the TimeLens
                harness writes [D+10, D+20] when it finds no answer). Scores 0 on every metric.
  mIoU, R@t     IoU of the first predicted span with the best-matching ground-truth window; the prediction is not
                clipped to the video (the official score).
  cIoU          a window of the ground-truth length centred at the predicted centre, clipped to [0, D], IoU with
                the ground truth (best window). Length-free; a diagnostic, since it needs the true length.
  centre score  1 - |predicted centre - centre of the IoU-matched window| / D.
  length error  mean |log(predicted length / ground-truth length)| over parsed predictions (the longest window when
                there are several); predicted share = predicted length / D.
  floors        whole video [0, D]; one fixed relative window [aD, bD] (fitted on --train, else on the test set in
                hindsight); text kNN (--train only); for cIoU, the best constant relative centre (hindsight).
  floor-normalised mIoU   (mIoU - floor) / (100 - floor), a fraction: 0 = the floor, 1 = perfect. The floor is the
                best floor fitted without test labels (whole video, plus the --train-fitted window and text kNN).
  length-calibrated mIoU  each predicted centre kept, its length multiplied by one factor fitted to maximise mIoU on
                half of the videos and scored on the other half (2 folds by md5 of the video id), clipped to the
                video. Needs no ground-truth length at test time.
  convention-matched mIoU  each predicted centre kept; the model's predicted lengths mapped onto the annotated length
                distribution of the other half of the videos (its k-th shortest answer gets the k-th shortest annotated
                length), clipped to the video. Needs no labelled split, only the benchmark's length distribution.
  bootstrap     videos resampled with replacement (their queries kept together); 95% percentile intervals.
"""

import hashlib
import numpy as np
from . import __version__
from . import grounding
from .grounding import iou
from .formats import read_preds, read_gt, read_records

ALPHAS = np.exp(np.linspace(np.log(0.125), np.log(8.0), 121))  # length factors; includes exactly 1.0 (index 60)
CENTRES = np.arange(0.02, 0.99, 0.01)  # relative centres for the cIoU floor
THRESHOLDS = (0.3, 0.5, 0.7)
CITE = '% floorcheck: cite "Mind the Floor" (arXiv, 2026)'


def first_span(spans, d):
    """The scored prediction: the first span, or None when unparsed."""
    if not spans or spans[0] is None:
        return None
    s, e = spans[0]
    return (s, e) if s < e and s < d else None


def ciou(p, g, d):
    c, L = (p[0] + p[1]) / 2, g[1] - g[0]
    return iou((max(0.0, c - L / 2), min(d, c + L / 2)), g)


def per_query(gt, preds, keys):
    """Per-query arrays (0 / NaN when unparsed): iou, ciou, centre, logerr, share, predicted centre c and length l."""
    n = len(keys)
    r = {f: np.zeros(n) for f in ("iou", "ciou", "centre")}
    r.update({f: np.full(n, np.nan) for f in ("logerr", "share", "c", "l")})
    for i, k in enumerate(keys):
        d, W = gt[k]["d"], gt[k]["wins"]
        p = first_span(preds[k]["spans"], d) if k in preds else None
        if p is None:
            continue
        c, l = (p[0] + p[1]) / 2, p[1] - p[0]
        r["iou"][i] = max(iou(p, w) for w in W)
        r["ciou"][i] = max(ciou(p, w, d) for w in W)
        g = max(W, key=lambda w: iou(p, w))
        r["centre"][i] = 1 - abs(c - (g[0] + g[1]) / 2) / d
        r["logerr"][i] = abs(np.log(l / max(1e-6, max(w[1] - w[0] for w in W))))
        r["share"][i] = l / d
        r["c"][i], r["l"][i] = c, l
    r["parsed"] = ~np.isnan(r["c"])
    return r


def calibration_grid(gt, keys, c, l):
    """[query, factor] IoU of the predicted centre with its length scaled by each factor, clipped to the video."""
    G = np.zeros((len(keys), len(ALPHAS)))
    for i, k in enumerate(keys):
        if c[i] != c[i]:
            continue
        d = gt[k]["d"]
        s, e = np.maximum(0.0, c[i] - ALPHAS * l[i] / 2), np.minimum(d, c[i] + ALPHAS * l[i] / 2)
        best = np.zeros(len(ALPHAS))
        for w in gt[k]["wins"]:
            inter = np.maximum(0.0, np.minimum(e, w[1]) - np.maximum(s, w[0]))
            union = np.maximum(e, w[1]) - np.minimum(s, w[0])
            best = np.maximum(best, np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0))
        G[i] = np.where(e > s, best, 0.0)
    return G


def convention_matched(gt, keys, c, l, half):
    """Per-query IoU after quantile-matching each predicted length onto the other fold's annotated lengths."""
    out = np.zeros(len(keys))
    ok = np.isfinite(c) & np.isfinite(l)
    if not ok.any():
        return out
    pl = np.sort(l[ok])
    gl = np.array([max(w[1] - w[0] for w in gt[k]["wins"]) for k in keys])
    for side in (0, 1):
        this, other = half == side, half != side
        if not other.any():
            other = np.ones(len(keys), bool)
        ref = np.sort(gl[other])
        for i in np.where(this & ok)[0]:
            rank = (np.searchsorted(pl, l[i], side="left") + np.searchsorted(pl, l[i], side="right")) / 2  # ties: mid-block
            L = float(np.quantile(ref, min(1.0, rank / len(pl))))
            d = gt[keys[i]]["d"]
            s, e = max(0.0, c[i] - L / 2), min(d, c[i] + L / 2)
            out[i] = max(iou((s, e), w) for w in gt[keys[i]]["wins"]) if e > s else 0.0
    return out


def video_half(v):
    return int(hashlib.md5(v.encode()).hexdigest(), 16) % 2


def crossfit(G, half):
    """2-fold cross-fitting: each half is scored at the factor that maximises mIoU on the other half."""
    out, fits, notes = np.zeros(len(G)), {}, []
    for side in (0, 1):
        this, other = half == side, half != side
        if not this.any():
            continue
        if not other.any():
            other = np.ones(len(G), bool)
            notes.append("all videos fall in one fold, so the length factor was fitted in-sample")
        j = int(G[other].mean(0).argmax())
        out[this] = G[this, j]
        fits[side] = j
    return out, fits, notes


def floor_arrays(rows, spans):
    I = np.array([max(iou(p, w) for w in x[3]) for p, x in zip(spans, rows)])
    C = np.array([max(ciou(p, w, x[2]) for w in x[3]) for p, x in zip(spans, rows)])
    return I, C


def best_constant_centre(rows):
    """cIoU of a ground-truth-length window at one relative centre c for every query; best c in hindsight."""
    M = np.zeros((len(rows), len(CENTRES)))
    for i, x in enumerate(rows):
        d, cc = x[2], CENTRES * x[2]
        for w in x[3]:
            L = w[1] - w[0]
            s, e = np.maximum(0.0, cc - L / 2), np.minimum(d, cc + L / 2)
            inter = np.maximum(0.0, np.minimum(e, w[1]) - np.maximum(s, w[0]))
            union = np.maximum(e, w[1]) - np.minimum(s, w[0])
            M[i] = np.maximum(M[i], np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0))
    best = (-1.0, -1.0, 0)  # ties go to the larger centre, as max() over (value, centre) pairs
    for j, c in enumerate(CENTRES):
        v = 100 * np.mean(np.ascontiguousarray(M[:, j]))
        if (v, round(float(c), 2)) > best[:2]:
            best = (v, round(float(c), 2), j)
    return best[1], M[:, best[2]]


def read_rows(path):
    """All records of a label file as grounding rows (video, query, duration, windows), duplicates kept: the
    training set for the fitted floors, read as `floorcheck grounding` reads it."""
    recs = read_records(path)
    if isinstance(recs, dict) and recs and all(isinstance(v, dict) and "queries" in v for v in recs.values()):
        return grounding.items(recs)
    gt, _, _ = read_gt(path)
    return [(k[0], k[1], x["d"], [list(w) for w in x["wins"]]) for k, x in gt.items()]


def _summary(cols, nq, npar):
    pct = lambda a: 100 * a / nq
    m = {"parse_rate": pct(cols["parsed"]), "mIoU": pct(cols["iou"])}
    for t in THRESHOLDS:
        m[f"R@{t}"] = pct(cols[f"r{t}"])
    m.update({"cIoU": pct(cols["ciou"]), "centre_score": pct(cols["centre"]),
              "length_error": cols["logerr"] / npar if npar else float("nan"),
              "pred_share": cols["share"] / npar if npar else float("nan")})
    return m


def score(pred_paths, gt_path, train_path=None, bootstrap=0, seed=0, pred_format="auto"):
    """Score one model's predictions. Returns a JSON-serialisable dict (see the module docstring)."""
    preds, pfmt, notes = read_preds(pred_paths, pred_format)
    gt, gfmt, dup = read_gt(gt_path)
    if dup:
        notes.append(f"{dup} repeated (video, query) pairs in the ground truth: the last one is kept, as in the paper")
    keys = list(gt)
    vids = [k[0] for k in keys]
    matched = sum(k in preds for k in keys)
    extra = len(set(preds) - set(gt))
    if matched < 0.9 * len(keys):
        notes.append(f"WARNING: only {matched} of {len(keys)} ground-truth queries have a prediction; the others count "
                     f"as unparsed (0). Check that --gt is the label set the predictions were made on (for example "
                     f"charades-original vs charades-timelens) and that video ids and queries match.")
    if extra:
        notes.append(f"{extra} predictions match no ground-truth query and are ignored")
    lab = [(k, preds[k]["label_span"]) for k in keys if k in preds and preds[k].get("label_span")]
    off = sum(not any(abs(w[0] - s[0]) <= 0.051 and abs(w[1] - s[1]) <= 0.051 for w in gt[k]["wins"]) for k, s in lab)
    if lab and off > 0.05 * len(lab):
        notes.append(f"WARNING: for {off} of {len(lab)} queries the span stored with the prediction differs from "
                     f"--gt: the predictions may have been run against another label version")

    r = per_query(gt, preds, keys)
    rows = [(k[0], k[1], gt[k]["d"], [list(w) for w in gt[k]["wins"]]) for k in keys]

    # length calibration (2-fold by video)
    G = calibration_grid(gt, keys, r["c"], r["l"])
    half = np.array([video_half(v) for v in vids])
    cal, fits, cnotes = crossfit(G, half)
    notes += cnotes
    if any(j in (0, len(ALPHAS) - 1) for j in fits.values()):
        notes.append("a fitted length factor sits at the edge of the grid (1/8 or 8): IoU would reward far shorter or "
                     "longer spans than the model predicts (with uninformative centres, the whole video)")

    # floors
    tr = read_rows(train_path) if train_path else None
    floors, fsp = {}, {}
    fsp["whole video [0, D]"] = ([(0.0, x[2]) for x in rows], "no fitting")
    a, b = grounding.best_window(tr if tr else rows)
    fsp[f"fixed window [{a:.2f}, {b:.2f}]"] = ([(a * x[2], b * x[2]) for x in rows],
                                               "train" if tr else "test (hindsight, upper bound)")
    knn_backend = None
    if tr:
        try:
            kp, knn_backend = grounding.text_knn(tr, rows, return_backend=True)
            fsp["text kNN"] = (kp, "train")
        except ValueError as e:  # e.g. scikit-learn's "empty vocabulary" on a tiny training split
            notes.append(f"text kNN floor skipped: {e}")
    fcols = {}
    for name, (sp, fit) in fsp.items():
        I, C = floor_arrays(rows, sp)
        fcols[name] = {"iou": I, "ciou": C}
        floors[name] = {"mIoU": 100 * I.mean(), **{f"R@{t}": 100 * np.mean(I >= t) for t in THRESHOLDS},
                        "cIoU": 100 * C.mean(), "fitted_on": fit}
    c_best, Cc = best_constant_centre(rows)
    cname = f"constant centre {c_best:.2f}, cIoU only"
    fcols[cname] = {"ciou": Cc}
    floors[cname] = {"cIoU": 100 * Cc.mean(), "fitted_on": "test (hindsight, upper bound)"}
    eligible = [n for n, f in floors.items() if f["fitted_on"] in ("no fitting", "train")]
    fname = max(eligible, key=lambda n: floors[n]["mIoU"])
    fval = floors[fname]["mIoU"]

    nq, npar = len(keys), int(r["parsed"].sum())
    cols = {"parsed": r["parsed"].astype(float), "iou": r["iou"], "ciou": r["ciou"], "centre": r["centre"],
            "logerr": np.nan_to_num(r["logerr"]), "share": np.nan_to_num(r["share"]), "cal": cal,
            "cm": convention_matched(gt, keys, r["c"], r["l"], half)}
    for t in THRESHOLDS:
        cols[f"r{t}"] = (r["iou"] >= t).astype(float)
    for name, fc in fcols.items():
        for m, arr in fc.items():
            cols[f"floor|{name}|{m}"] = arr
            if m == "iou":
                for t in THRESHOLDS:
                    cols[f"floor|{name}|r{t}"] = (arr >= t).astype(float)
    metrics = _summary({c: float(v.sum()) for c, v in cols.items()}, nq, npar)
    metrics["floor_normalised_mIoU"] = (metrics["mIoU"] - fval) / (100.0 - fval) if fval < 100 else float("nan")
    metrics["length_calibrated_mIoU"] = 100 * cal.mean()
    metrics["convention_matched_mIoU"] = 100 * cols["cm"].mean()
    gt_len = np.array([max(w[1] - w[0] for w in gt[k]["wins"]) / gt[k]["d"] for k in keys])

    res = {
        "floorcheck_version": __version__,
        "inputs": {"pred": list(pred_paths), "pred_format": pfmt, "gt": gt_path, "gt_format": gfmt,
                   "train": train_path},
        "n_queries": nq, "n_videos": len(set(vids)), "n_predicted": matched, "n_missing": nq - matched,
        "n_unmatched_predictions": extra, "n_parsed": npar,
        "metrics": metrics,
        "gt_share": float(gt_len.mean()),
        "floor_used": {"name": fname, "mIoU": fval},
        "floors": floors,
        "length_calibration": {
            "factors": {f"fold {s} (fitted on fold {1 - s})": float(ALPHAS[j]) for s, j in sorted(fits.items())},
            "grid": "121 log-spaced factors from 1/8 to 8", "folds": "md5(video id) % 2",
            "videos_per_fold": [int(len(set(v for v, h in zip(vids, half) if h == s))) for s in (0, 1)]},
        "text_knn_backend": knn_backend,
        "notes": notes,
    }

    if bootstrap:
        res["bootstrap"] = {"n": int(bootstrap), "seed": int(seed), "unit": "video"}
        res["ci95"] = _bootstrap(cols, vids, half, G, fname, int(bootstrap), seed, list(floors))
    return res


def _bootstrap(cols, vids, half, G, fname, B, seed, floor_names):
    uv = sorted(set(vids))
    vi = {v: i for i, v in enumerate(uv)}
    idx = np.array([vi[v] for v in vids])
    names = list(cols)
    M = np.stack([cols[c] for c in names], 1)
    V = np.zeros((len(uv), M.shape[1]))
    np.add.at(V, idx, M)
    nv = np.bincount(idx, minlength=len(uv)).astype(float)
    pv = V[:, names.index("parsed")]
    Gv = np.zeros((len(uv), G.shape[1]))
    np.add.at(Gv, idx, G)
    hv = np.zeros(len(uv), int)
    hv[idx] = half
    rng = np.random.default_rng(seed)
    draws = {}

    def put(k, v):
        draws.setdefault(k, []).append(v)
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(uv), len(uv)), minlength=len(uv)).astype(float)
        tot = dict(zip(names, w @ V))
        nq, npar = w @ nv, w @ pv
        m = _summary(tot, nq, npar)
        f = 100 * tot[f"floor|{fname}|iou"] / nq
        m["floor_normalised_mIoU"] = (m["mIoU"] - f) / (100.0 - f) if f < 100 else float("nan")
        cal = 0.0
        for side in (0, 1):
            this, other = hv == side, hv != side
            if not this.any():
                continue
            if not other.any():
                other = np.ones(len(uv), bool)
            j = int(np.argmax(w[other] @ Gv[other]))
            cal += w[this] @ Gv[this, j]
        m["length_calibrated_mIoU"] = 100 * cal / nq
        m["convention_matched_mIoU"] = 100 * tot["cm"] / nq  # length distribution held fixed
        for k, v in m.items():
            put(k, v)
        for name in floor_names:
            for c, out in (("iou", "mIoU"), ("ciou", "cIoU")) + tuple((f"r{t}", f"R@{t}") for t in THRESHOLDS):
                if f"floor|{name}|{c}" in tot:
                    put(f"floor|{name}|{out}", 100 * tot[f"floor|{name}|{c}"] / nq)
    ci = {}
    for k, v in draws.items():
        lo, hi = np.nanpercentile(np.array(v, dtype=float), [2.5, 97.5])
        ci[k] = [float(lo), float(hi)]
    out = {k: v for k, v in ci.items() if not k.startswith("floor|")}
    out["floors"] = {}
    for k, v in ci.items():
        if k.startswith("floor|"):
            _, name, m = k.split("|")
            out["floors"].setdefault(name, {})[m] = v
    return out


# ------------------------------------------------------------------------------------------------------ output

def _ci(res, key, fmt, floor=None):
    ci = res.get("ci95")
    if not ci:
        return ""
    v = ci["floors"].get(floor, {}).get(key) if floor else ci.get(key)
    return f"  [{fmt.format(v[0])}, {fmt.format(v[1])}]" if v else ""


def format_table(res):
    m, L = res["metrics"], []
    i = res["inputs"]
    L.append(f"floorcheck {res['floorcheck_version']}  pred: {', '.join(i['pred'])} ({i['pred_format']})")
    L.append(f"{'':12s}gt: {i['gt']} ({i['gt_format']})" + (f"  train: {i['train']}" if i["train"] else ""))
    L.append(f"{res['n_queries']} queries in {res['n_videos']} videos; {res['n_predicted']} predicted, "
             f"{res['n_missing']} missing; parsed {m['parse_rate']:.1f}%{_ci(res, 'parse_rate', '{:.1f}')}")
    if res.get("bootstrap"):
        L.append(f"95% intervals: {res['bootstrap']['n']} bootstrap resamples of videos")

    def row(name, key, digits=1, extra=""):
        L.append(f"  {name:30s}{m[key]:5.{digits}f}{_ci(res, key, '{:.%df}' % digits)}{extra}")
    L.append("")
    L.append("Official score (first predicted span, best ground-truth window, unparsed = 0)")
    row("mIoU", "mIoU")
    for t in THRESHOLDS:
        row(f"R@{t}", f"R@{t}")
    L.append("Where the model looked vs how long it said the moment lasts")
    row("cIoU (length-free diagnostic)", "cIoU")
    row("centre score", "centre_score")
    row("length error |log ratio|", "length_error", 2,
        f"   predicted share {m['pred_share']:.3f} vs ground truth {res['gt_share']:.3f}")
    fac = " / ".join(f"x{v:.2f}" for v in res["length_calibration"]["factors"].values())
    row("length-calibrated mIoU", "length_calibrated_mIoU", extra=f"   factors {fac} (2 folds by video)")
    row("convention-matched mIoU", "convention_matched_mIoU", extra="   lengths matched to the annotated distribution, no labels")
    L.append("Content-free floor (annotations only, no video)")
    fu = res["floor_used"]
    row("floor-normalised mIoU", "floor_normalised_mIoU", 3,
        f"   floor: {fu['name']} {fu['mIoU']:.1f}" + ("" if res["inputs"]["train"] else " (no --train given)"))
    L.append(f"  {'floor':48s} {'mIoU':>5s} {'R@0.3':>6s} {'R@0.5':>6s} {'R@0.7':>6s} {'cIoU':>6s}")
    for name, f in res["floors"].items():
        tag = {"no fitting": "", "train": " (train)"}.get(f["fitted_on"], " (hindsight)")
        cells = [f"{f[k]:{w}.1f}" if k in f else f"{'-':>{w}s}" for k, w in
                 (("mIoU", 5), ("R@0.3", 6), ("R@0.5", 6), ("R@0.7", 6), ("cIoU", 6))]
        L.append(f"  {name + tag:48s} " + " ".join(cells))
    if res.get("text_knn_backend") == "numpy":
        L.append("  (text kNN: NumPy TF-IDF, as scikit-learn is not installed)")
    for n in res["notes"]:
        L.append("note: " + n)
    return "\n".join(L)


def _tex(s):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def format_latex(res, name):
    m, fu = res["metrics"], res["floor_used"]
    return "\n".join([
        CITE,
        f"% model & mIoU & R@0.5 & floor-normalised mIoU (floor: {fu['name']} {fu['mIoU']:.1f}) & cIoU & "
        f"length-calibrated mIoU & convention-matched mIoU   [floorcheck {res['floorcheck_version']}, {res['n_queries']} queries, "
        f"parsed {m['parse_rate']:.1f}%]",
        f"{_tex(name)} & {m['mIoU']:.1f} & {m['R@0.5']:.1f} & {m['floor_normalised_mIoU']:.3f} & {m['cIoU']:.1f} & "
        f"{m['length_calibrated_mIoU']:.1f} & {m['convention_matched_mIoU']:.1f} \\\\"])
