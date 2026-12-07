"""Blind floors for temporal grounding benchmarks.

Input format (as in TimeLens-Bench): {video_id: {"duration": s, "spans": [[s, e], ...],
"queries": [...], optional "all_windows": [[[s, e], ...], ...]}}.

floors(test, train=None) -> blind baselines that never read a video frame:
    whole video                 predict [0, duration]
    fixed window                one relative window; tuned on `train` when given,
                                otherwise the best window in hindsight (an upper bound)
    text kNN (needs train)      median relative window of the 50 nearest train queries
                                (TF-IDF over the query words), scaled by the duration
predicted_floor(test)        -> the floor from four annotation statistics only
blind_solvable(test, train)  -> per-query flag: some blind predictor reaches IoU >= thr
headroom(model_miou, floor)  -> (mIoU - floor) / (100 - floor)
"""

import re
import numpy as np

GRID = [(a, b) for a in np.arange(0, 0.96, 0.02) for b in np.arange(a + 0.04, 1.0001, 0.02)]


def items(d):
    out = []
    for vid, v in d.items():
        dur = float(v["duration"])
        wins = v.get("all_windows") or [[s] for s in v["spans"]]
        for q, w in zip(v["queries"], wins):
            out.append((vid, re.sub(r"\s+", " ", q).strip(), dur, [[float(a), float(b)] for a, b in w]))
    return out


def iou(p, g):
    inter = max(0.0, min(p[1], g[1]) - max(p[0], g[0]))
    union = max(p[1], g[1]) - min(p[0], g[0])
    return inter / union if union > 0 else 0.0


def _rel(x):
    s, e = x[3][0]
    return max(0.0, s) / x[2], min(x[2], e) / x[2]


def best_window(rows):
    R = np.array([_rel(x) for x in rows])
    def m(ab):
        a, b = ab
        inter = np.clip(np.minimum(b, R[:, 1]) - np.maximum(a, R[:, 0]), 0, None)
        return float(np.mean(inter / (np.maximum(b, R[:, 1]) - np.minimum(a, R[:, 0]))))
    return max(GRID, key=m)


def _tfidf_sims_numpy(train_texts, test_texts):
    """Yield, per test text, its cosine similarity to every train text under the same TF-IDF as scikit-learn's
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True) with its defaults (lowercase, tokens
    r"(?u)\\b\\w\\w+\\b", smooth idf ln((1 + n) / (1 + df)) + 1, l2-normalised rows). NumPy only, via an inverted index."""
    tok = re.compile(r"(?u)\b\w\w+\b")

    def grams(t):
        w = tok.findall(t.lower())
        return w + [" ".join(w[i:i + 2]) for i in range(len(w) - 1)]

    def counts(t):
        c = {}
        for g in grams(t):
            c[g] = c.get(g, 0) + 1
        return c

    train = [counts(t) for t in train_texts]
    df = {}
    for c in train:
        for g in c:
            df[g] = df.get(g, 0) + 1
    vocab = {g: i for i, g in enumerate(sorted(g for g, n in df.items() if n >= 2))}
    idf = np.log((len(train) + 1) / (np.array([df[g] for g in sorted(vocab)], dtype=np.float64) + 1)) + 1.0

    def weights(c):
        pairs = sorted((vocab[g], n) for g, n in c.items() if g in vocab)
        if not pairs:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        ids = np.array([i for i, _ in pairs], dtype=np.int64)
        w = (np.log(np.array([n for _, n in pairs], dtype=np.float64)) + 1.0) * idf[ids]
        s = 0.0
        for x in w:  # sequential sum of squares, as scikit-learn's row normaliser
            s += x * x
        return ids, w / np.sqrt(s)

    post_docs, post_w = [[] for _ in vocab], [[] for _ in vocab]
    for j, c in enumerate(train):
        ids, w = weights(c)
        for i, x in zip(ids.tolist(), w.tolist()):
            post_docs[i].append(j); post_w[i].append(x)
    post_docs = [np.array(p, dtype=np.int64) for p in post_docs]
    post_w = [np.array(p, dtype=np.float64) for p in post_w]
    for t in test_texts:
        ids, w = weights(counts(t))
        sims = np.zeros(len(train))
        for i, x in zip(ids.tolist(), w.tolist()):
            sims[post_docs[i]] += post_w[i] * x
        yield sims


def _tfidf_sims(train_texts, test_texts):
    """scikit-learn's TfidfVectorizer when installed (the implementation behind the paper's numbers), else the
    NumPy re-implementation above. Returns (iterator of similarity vectors, backend name)."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        return _tfidf_sims_numpy(train_texts, test_texts), "numpy"
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    A = vec.fit_transform(train_texts)
    B = vec.transform(test_texts)
    return ((A @ B[i].T).toarray().ravel() for i in range(B.shape[0])), "scikit-learn"


def text_knn(train_rows, test_rows, k=50, return_backend=False):
    sims_iter, backend = _tfidf_sims([x[1] for x in train_rows], [x[1] for x in test_rows])
    R = np.array([_rel(x) for x in train_rows])
    preds = []
    for i, sims in enumerate(sims_iter):
        nn = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        s, e = np.median(R[nn, 0]), np.median(R[nn, 1])
        preds.append((s * test_rows[i][2], max(e, s + 0.05) * test_rows[i][2]))
    return (preds, backend) if return_backend else preds


def _metrics(preds, rows):
    I = np.array([max(iou(p, g) for g in x[3]) for p, x in zip(preds, rows)])
    return {"mIoU": 100 * I.mean(), "R@0.3": 100 * np.mean(I >= 0.3), "R@0.5": 100 * np.mean(I >= 0.5),
            "R@0.7": 100 * np.mean(I >= 0.7)}, I


def floors(test, train=None):
    rows = items(test)
    tr = items(train) if train else None
    a, b = best_window(tr if tr else rows)
    preds = {"whole video": [(0.0, x[2]) for x in rows],
             f"fixed window [{a:.2f},{b:.2f}]" + ("" if tr else " (hindsight)"): [(a * x[2], b * x[2]) for x in rows]}
    if tr:
        preds["text kNN"] = text_knn(tr, rows)
    return {m: _metrics(p, rows)[0] for m, p in preds.items()}


def predicted_floor(test, n=20000, seed=0):
    """Floor predicted from mean/variance of the moment's relative centre and length."""
    rng = np.random.default_rng(seed)
    R = np.array([_rel(x) for x in items(test)])
    c, L = (R[:, 0] + R[:, 1]) / 2, R[:, 1] - R[:, 0]

    def beta(mu, var):
        mu = np.clip(mu, 1e-3, 1 - 1e-3)
        var = min(var, mu * (1 - mu) * 0.999)
        k = mu * (1 - mu) / var - 1
        return rng.beta(mu * k, (1 - mu) * k, n)
    cs, ls = beta(c.mean(), c.var()), beta(L.mean(), L.var())
    s, e = np.clip(cs - ls / 2, 0, 1), np.clip(cs + ls / 2, 0, 1)
    S = np.stack([s, e], 1)[e > s]
    best = 0.0
    for a, b in GRID:
        inter = np.clip(np.minimum(b, S[:, 1]) - np.maximum(a, S[:, 0]), 0, None)
        best = max(best, float(np.mean(inter / (np.maximum(b, S[:, 1]) - np.minimum(a, S[:, 0])))))
    return {"predicted_floor_mIoU": 100 * best, "mean_moment_share": 100 * float(L.mean())}


def blind_solvable(test, train, thr=0.3):
    rows, tr = items(test), items(train)
    a, b = best_window(tr)
    I = np.stack([_metrics(p, rows)[1] for p in
                  ([(0.0, x[2]) for x in rows], [(a * x[2], b * x[2]) for x in rows], text_knn(tr, rows))])
    flags = I.max(0) >= thr
    return [(x[0], x[1]) for x, f in zip(rows, flags) if f], [(x[0], x[1]) for x, f in zip(rows, flags) if not f]


def headroom(model_miou, floor_miou):
    return (model_miou - floor_miou) / (100.0 - floor_miou)
