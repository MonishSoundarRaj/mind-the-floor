"""95% bootstrap intervals for the 30 Kinetics-GEBD methods and the no-video baselines.

Paired bootstrap over videos: every method is scored on the same 1,000 resamples, so differences between
methods (and against the no-video baselines) get intervals too. Metrics as in floorcheck.boundaries (metrics.py
is an identical copy next to this file, for running the job elsewhere; without it, floorcheck is used): official F1@0.05, Avg F1 (0.05:0.5), rater-mean F1@0.05, F1@0.02, and the
floor-normalized score over tolerances 0.01 to 0.03 (held-out human, seed 0).
Input: gebd_ci_inputs.json ({"gt": ..., "preds": {method: {video: [seconds]}}}).
Output: gebd_ci.json.
"""

import itertools, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "scorer"))
try:
    import metrics as M  # noqa: E402
except ImportError:  # the public repository ships floorcheck, not the copy
    from floorcheck import boundaries as M  # noqa: E402

B, SEED = int(os.environ.get("BOOT", 1000)), 0
D = json.load(open(os.path.join(HERE, "gebd_ci_inputs.json")))
GT = D["gt"]
HELD, HUMAN = M.held_out_human(GT, SEED)


def counts_for(item):
    name, pred = item
    c = {f"rel{r}": M.video_counts(GT, pred, r) for r in M.REL_DIS}
    c["rater_mean"] = M.video_counts(GT, pred, 0.05, "mean")
    c["rel0.02"] = M.video_counts(GT, pred, 0.02)
    for t in M.STRICT:
        c[f"held{t}"] = M.video_counts(HELD, pred, t)
    return name, c


def f1_rows(S):
    """F1 for each row of summed counts S (B x 3)."""
    tp, nd, npos = S[:, 0], S[:, 1], S[:, 2]
    p = np.divide(tp, nd, out=np.zeros_like(tp), where=nd > 0)
    r = np.divide(tp, npos, out=np.ones_like(tp), where=npos > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)


def weights(n, rng):
    idx = rng.integers(0, n, size=(B, n))
    W = np.zeros((B, n), np.float32)
    for b in range(B):
        W[b] = np.bincount(idx[b], minlength=n)
    return np.vstack([np.ones((1, n), np.float32), W])  # row 0 = the point estimate


def main():
    methods = dict(D["preds"])
    methods["no video: 9 evenly spaced"] = M.evenly_spaced(GT, 9)
    methods["no video: grid 1.5 s"] = M.grid(GT, 1.5)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 6))) as ex:
        C = dict(ex.map(counts_for, methods.items()))
    fl = {t: M.video_counts(HELD, M._floor_pred(HELD, M.DEFAULT_FLOORS[t]), t) for t in M.STRICT}
    hu = {t: M.video_counts(HELD, HUMAN, t) for t in M.STRICT}
    rng = np.random.default_rng(SEED)
    n_gt, n_held = len(next(iter(C.values()))["rel0.05"]), len(fl[M.STRICT[0]])
    Wg, Wh = weights(n_gt, rng), weights(n_held, rng)
    f = lambda W, X: f1_rows(W @ X.astype(np.float32))
    flb = {t: f(Wh, fl[t]) for t in M.STRICT}
    hub = {t: f(Wh, hu[t]) for t in M.STRICT}
    draws = {}
    for name, c in C.items():
        draws[name] = {
            "official_F1@0.05": f(Wg, c["rel0.05"]),
            "avg_F1@0.05:0.5": np.mean([f(Wg, c[f"rel{r}"]) for r in M.REL_DIS], axis=0),
            "rater_mean_F1@0.05": f(Wg, c["rater_mean"]),
            "F1@0.02": f(Wg, c["rel0.02"]),
            "normalized_strict": np.mean([(f(Wh, c[f"held{t}"]) - flb[t]) / (hub[t] - flb[t]) for t in M.STRICT], axis=0),
        }
    ci = lambda x: [float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))]
    out = {"bootstrap": B, "videos": n_gt, "held_videos": n_held,
           "methods": {n: {k: ci(v) for k, v in d.items()} for n, d in draws.items()}, "pairs": {}}
    trained = [n for n in draws if not n.startswith("no video")]
    for metric in draws[trained[0]]:
        sig = total = 0
        for a, b in itertools.combinations(trained, 2):
            d = draws[a][metric][1:] - draws[b][metric][1:]
            total += 1
            sig += bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)
        vs_grid = {n: float(np.mean(draws[n][metric][1:] > draws["no video: grid 1.5 s"][metric][1:])) for n in trained}
        out["pairs"][metric] = {"pairs": total, "significant_95": sig, "share_of_draws_above_grid_1.5s": vs_grid}
        print(f"{metric:20s} pairs separated at 95%: {sig}/{total}", flush=True)
    json.dump(out, open(os.path.join(HERE, f"gebd_ci_{B}.json"), "w"), indent=1)
    for n, d in out["methods"].items():
        print(f"{n:26s} " + "  ".join(f"{k.split('_')[0]} {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for k, v in d.items()), flush=True)


if __name__ == "__main__":
    main()
