"""Definitive headline analysis (paper/PREREGISTRATION_v2_DRAFT.md) on the AWS run: logs/v2/<model>/<dataset>.jsonl.

Per benchmark (charades, activitynet, qvhighlights) and model, mean IoU on:
  O (all original-label queries), C (all TimeLens-label queries), S (blind-proof subset of O), S' (also LLM-proof),
  SHORT (the |S| shortest original moments), MATCH (blind-solvable queries reweighted to S's length x position bins),
  dR (Yuan et al. 2021 dR@1,IoU@0.5 on O: hit x (1-|ds|/D) x (1-|de|/D)).
Statistics: tau_b(X, C) for each X; dTau = tau_b(S,C) - tau_b(O,C); video bootstrap (O, S, C resampled by video);
random-subset null for tau_b(S,C); leave-one-model-out dTau; primary pool excludes TimeLens-trained models.
Usage: headline_full.py <logs/v2 dir> [--boot 2000]. Writes <dir>/headline_full.json.
"""

import argparse, glob, json, os, re
import numpy as np
from scipy.stats import kendalltau

ROOT = os.path.dirname(os.path.abspath(__file__))
TIMELENS_TRAINED = {"TimeLens-7B", "TimeLens-8B"}
nq = lambda q: re.sub(r"\s+", " ", q).strip().strip(".").strip()


def iou(p, g):
    i = max(0.0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def labels(path):
    out = {}
    for v, x in json.load(open(path)).items():
        wins = x.get("all_windows") or [[s] for s in x["spans"]]
        for q, w in zip(x["queries"], wins):
            out[(v, nq(q))] = {"wins": [tuple(map(float, s)) for s in w], "d": float(x["duration"])}
    return out


def per_query(pred_path, L):
    """{key: (iou, dR@0.5)} with the harness's fallback counted as a miss."""
    out = {}
    for line in open(pred_path):
        for key, v in json.loads(line).items():
            vid, q, _ = key.split(">>>")
            k = (os.path.splitext(vid)[0], nq(q))
            if k not in L:
                continue
            ts = v.get("timestamps") or []
            p = ts[0] if ts and ts[0][0] < ts[0][1] else None
            g = max(L[k]["wins"], key=lambda w: iou(p, w) if p else 0)
            i = iou(p, g) if p else 0.0
            dr = (i >= 0.5) * (1 - abs(p[0] - g[0]) / L[k]["d"]) * (1 - abs(p[1] - g[1]) / L[k]["d"]) if p else 0.0
            out[k] = (i, dr)
    return out


def tau(a, b):
    t = kendalltau(a, b).statistic
    return 0.0 if t != t else float(t)


def analyse(name, logdir, boot, rng):
    O_L = labels(os.path.join(ROOT, f"gpu_kit/data/{name}-original.json"))
    C_L = labels(os.path.join(ROOT, f"data/vtg/timelens/{name}-timelens.json"))
    S = {(v, nq(q)) for v, q in json.load(open(os.path.join(ROOT, "gpu_kit/data/hard_keys.json")))[f"{name}-original"]} & set(O_L)
    Sl = {(v, nq(q)) for v, q in json.load(open(os.path.join(ROOT, "gpu_kit/data/hard_keys_llm.json")))[f"{name}-original"]} & set(O_L)
    share = {k: (x["wins"][0][1] - x["wins"][0][0]) / x["d"] for k, x in O_L.items()}
    centre = {k: (x["wins"][0][0] + x["wins"][0][1]) / 2 / x["d"] for k, x in O_L.items()}
    SHORT = set(sorted(O_L, key=lambda k: share[k])[:len(S)])
    cell = lambda k: (min(int(share[k] / 0.1), 6), min(int(centre[k] / 0.2), 4))
    s_cells = {}
    for k in S:
        s_cells[cell(k)] = s_cells.get(cell(k), 0) + 1
    rest = [k for k in O_L if k not in S]
    models, R = [], {}
    for d in sorted(glob.glob(os.path.join(logdir, "*"))):
        m = os.path.basename(d)
        po, pc = os.path.join(d, f"{name}-original.jsonl"), os.path.join(d, f"{name}-timelens.jsonl")
        if os.path.exists(po) and os.path.exists(pc):
            o, c = per_query(po, O_L), per_query(pc, C_L)
            if len(o) >= 0.95 * len(O_L) and len(c) >= 0.95 * len(C_L):  # pre-registered exclusion: failed runs only
                models.append(m); R[m] = (o, c)
    if len(models) < 3:
        return {"models": models, "note": "fewer than 3 complete models"}

    def scores(keysO, keysC, ms):
        res = {}
        for m in ms:
            o, c = R[m]
            mean = lambda ks, j=0, src=o: float(np.mean([src.get(k, (0.0, 0.0))[j] for k in ks])) if len(ks) else float("nan")
            byc = {}
            for k in rest:
                byc.setdefault(cell(k), []).append(o.get(k, (0.0, 0.0))[0])
            match = sum(n * np.mean(byc[cl]) for cl, n in s_cells.items() if cl in byc) / max(sum(n for cl, n in s_cells.items() if cl in byc), 1)
            res[m] = {"O": mean(keysO), "C": mean(keysC, src=c), "S": mean([k for k in keysO if k in S]),
                      "S_llm": mean([k for k in keysO if k in Sl]), "SHORT": mean([k for k in keysO if k in SHORT]),
                      "MATCH": float(match), "dR_O": mean(keysO, j=1)}
        return res

    def taus(sc, ms):
        C = [sc[m]["C"] for m in ms]
        return {x: tau([sc[m][x] for m in ms], C) for x in ("O", "S", "S_llm", "SHORT", "MATCH", "dR_O")}

    out = {"models": models, "n_O": len(O_L), "n_C": len(C_L), "n_S": len(S), "n_S_llm": len(Sl)}
    for pool, ms in (("primary (no TimeLens-trained)", [m for m in models if m not in TIMELENS_TRAINED]), ("all", models)):
        if len(ms) < 3:
            continue
        sc = scores(list(O_L), list(C_L), ms); t = taus(sc, ms)
        vids_o = sorted({k[0] for k in O_L}); vids_c = sorted({k[0] for k in C_L})
        by_o = {}; by_c = {}
        for k in O_L: by_o.setdefault(k[0], []).append(k)
        for k in C_L: by_c.setdefault(k[0], []).append(k)
        draws = []
        for _ in range(boot):  # video bootstrap: resample videos, keep their queries
            ko = [k for v in rng.choice(vids_o, len(vids_o)) for k in by_o[v]]
            kc = [k for v in rng.choice(vids_c, len(vids_c)) for k in by_c[v]]
            sb = scores(ko, kc, ms); tb = taus(sb, ms)
            draws.append(tb["S"] - tb["O"])
        null = []
        keys = list(O_L)
        for _ in range(1000):  # random subsets of O with |S| queries
            sub = set(rng.choice(len(keys), len(S), replace=False))
            ks = [keys[i] for i in sub]
            null.append(tau([float(np.mean([R[m][0].get(k, (0.0, 0.0))[0] for k in ks])) for m in ms], [sc[m]["C"] for m in ms]))
        loo = {m: taus(sc, [x for x in ms if x != m])["S"] - taus(sc, [x for x in ms if x != m])["O"] for m in ms} if len(ms) > 3 else {}
        out[pool] = {"scores": sc, "taus": t, "dTau": t["S"] - t["O"],
                     "dTau_boot_lb_one_sided95": float(np.percentile(draws, 5)) if draws else None,
                     "tau_S_vs_null_p95": float(np.percentile(null, 95)), "S_beats_null": t["S"] > np.percentile(null, 95),
                     "S_beats_SHORT": t["S"] > t["SHORT"], "S_beats_MATCH": t["S"] > t["MATCH"],
                     "loo_dTau": loo, "loo_all_positive": bool(loo) and all(v > 0 for v in loo.values())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logdir"); ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {b: analyse(b, a.logdir, a.boot, rng) for b in ("charades", "activitynet", "qvhighlights")}
    for b, r in res.items():
        print(f"== {b}: models {r.get('models')}")
        for pool in ("primary (no TimeLens-trained)", "all"):
            if pool in r:
                p = r[pool]
                print(f"  {pool}: " + " ".join(f"{k} {v:+.2f}" for k, v in p["taus"].items()) +
                      f" | dTau {p['dTau']:+.2f} (boot LB {p['dTau_boot_lb_one_sided95']:+.2f}) | S>null {p['S_beats_null']} "
                      f"S>SHORT {p['S_beats_SHORT']} S>MATCH {p['S_beats_MATCH']} LOO+ {p['loo_all_positive']}")
    json.dump(res, open(os.path.join(a.logdir, "headline_full.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
