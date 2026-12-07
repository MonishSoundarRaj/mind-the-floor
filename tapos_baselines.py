"""Content-free baselines on TAPOS (official eval_GEBD_TAPOS rule: val instances
with >=1 internal boundary, one annotation, greedy GT->nearest matching,
tolerance d x instance length). Everything is fitted on the TAPOS train subset."""
import json, os, re
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
ann = json.load(open(os.path.join(ROOT, "data/tapos/tapos_annotation.json")))


def instances(subset):
    out = []
    for v in ann.values():
        for sid, s in v.items():
            st = s["substages"]
            if s["subset"] != subset or len(st) <= 2:
                continue
            m = re.match(r"s\d+_(\d+)_(\d+)_(\d+)_(\d+)", sid)
            secs = (int(m.group(3)) + int(m.group(4)) / 1000) - (int(m.group(1)) + int(m.group(2)) / 1000) if m else None
            out.append({"a": st[0], "b": st[-1], "gt": st[1:-1], "secs": secs})
    return out


def score(insts, preds, d=0.05):
    tp_all = pos_all = det_all = 0
    for x, det in zip(insts, preds):
        L = x["b"] - x["a"] + 1
        pos_all += len(x["gt"])
        det = [p for p in det if x["a"] <= p <= x["b"]]
        if not det:
            continue
        det_all += len(det)
        off = np.abs(np.subtract.outer(np.asarray(x["gt"], float), np.asarray(det, float)))
        tp = 0
        for i in range(len(x["gt"])):
            if off.shape[1] == 0:
                break
            j = int(np.argmin(off[i]))
            if off[i, j] <= d * L:
                tp += 1
                off = np.delete(off, j, 1)
        tp_all += tp
    p, r = tp_all / max(det_all, 1), tp_all / pos_all
    return 0 if p + r == 0 else 2 * p * r / (p + r)


def even(insts, n):
    return [[x["a"] + j * (x["b"] - x["a"] + 1) / (n + 1) for j in range(1, n + 1)] for x in insts]


def every_k_sec(insts, k):
    out = []
    for x in insts:
        L = x["b"] - x["a"] + 1
        fps = L / x["secs"] if x["secs"] else 25.0
        out.append([x["a"] + t * fps for t in np.arange(k, L / fps, k)])
    return out


def random_n(insts, n, seed=0):
    rng = np.random.default_rng(seed)
    return [sorted(rng.uniform(x["a"], x["b"], n)) for x in insts]


def prior_peaks(train, insts, n, bins=100):
    """Learned positional prior: the n most common relative boundary positions on train."""
    rel = np.concatenate([(np.asarray(x["gt"]) - x["a"]) / (x["b"] - x["a"] + 1) for x in train])
    h, edges = np.histogram(rel, bins=bins, range=(0, 1))
    h = np.convolve(h, np.ones(3) / 3, mode="same")
    centers = (edges[:-1] + edges[1:]) / 2
    picks = []
    for i in np.argsort(-h):
        if all(abs(centers[i] - c) >= 0.05 for c in picks):
            picks.append(centers[i])
        if len(picks) == n:
            break
    return [[x["a"] + c * (x["b"] - x["a"] + 1) for c in sorted(picks)] for x in insts]


tr, va = instances("train"), instances("val")
th = np.round(np.arange(0.05, 0.51, 0.05), 2)
print(f"TAPOS train {len(tr)} / val {len(va)} instances; val mean internal boundaries {np.mean([len(x['gt']) for x in va]):.2f}, "
      f"median length {np.median([x['secs'] for x in va if x['secs']]):.1f}s")
rows = []
n_even = max(range(1, 21), key=lambda n: score(tr, even(tr, n)))
rows.append((f"{n_even} evenly spaced per instance", even(va, n_even)))
k_sec = max([0.25, 0.5, 0.75, 1.0, 1.5, 2.0], key=lambda k: score(tr, every_k_sec(tr, k)))
rows.append((f"every {k_sec}s", every_k_sec(va, k_sec)))
n_rand = max(range(1, 21), key=lambda n: score(tr, random_n(tr, n)))
rows.append((f"{n_rand} at random positions", random_n(va, n_rand)))
n_prior = max(range(1, 16), key=lambda n: score(tr, prior_peaks(tr, tr, n)))
rows.append((f"{n_prior} at learned prior positions", prior_peaks(tr, va, n_prior)))
rows.append(("evenly spaced, true count (oracle N)", [even([x], len(x["gt"]))[0] for x in va]))
for name, p in rows:
    f = [score(va, p, d) for d in th]
    print(f"  {name:40s} F1@0.05 {f[0]:.3f}   Avg F1 {np.mean(f):.3f}")
