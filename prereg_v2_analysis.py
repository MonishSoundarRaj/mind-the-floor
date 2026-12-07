"""Pre-registered analysis of the AWS run (paper/PREREGISTRATION_v2.md).

H1: original (O) and TimeLens (C) labels reorder models (robust flips: both differences' 95% video-bootstrap CIs exclude 0).
H2: a model's predicted moment share on O predicts its standing gap z_C - z_O (z: standardised across models; rho < 0).
H3: a length-free score, cIoU (a ground-truth-length window at the predicted centre), restores O-C agreement.
Dose-response: QVHighlights (little length change) should agree under mIoU and show dTau_len near 0.
Video bootstrap (O and C share videos, so they are resampled together) plus leave-one-model-out (v2.1); the two-stage
bootstrap (models, then videos) is reported as secondary.
Usage: prereg_v2_analysis.py [results/aws] [--boot 2000]. Writes results/prereg_v2.json.
"""

import argparse, glob, itertools, json, os
import numpy as np
from scipy.stats import spearmanr
from headline_full import ROOT, TIMELENS_TRAINED, labels, nq, iou, tau


def ciou(p, g, d):
    c, L = (p[0] + p[1]) / 2, g[1] - g[0]
    return iou((max(0.0, c - L / 2), min(d, c + L / 2)), g)


def load(path, L):
    """{key: (iou, ciou, predicted share or nan)}; unparsed predictions score 0, best ground-truth window per metric."""
    out = {}
    for line in open(path):
        for key, v in json.loads(line).items():
            vid, q, _ = key.split(">>>")
            k = (os.path.splitext(vid)[0], nq(q))
            if k not in L:
                continue
            ts, d, W = v.get("timestamps") or [], L[k]["d"], L[k]["wins"]
            # Unparsed: no span, a zero-length span, or one starting at/after the video end (the harness writes
            # [D+10, D+20] when it finds no answer). Fix of 2026-12-04, before any ActivityNet/QVHighlights scoring.
            p = tuple(ts[0]) if ts and ts[0][0] < ts[0][1] and ts[0][0] < d else None
            out[k] = (max(iou(p, w) for w in W), max(ciou(p, w, d) for w in W), (p[1] - p[0]) / d) if p \
                else (0.0, 0.0, np.nan)
    return out


def per_video(R, keys, vids):
    """Arrays [model, video] of metric sums and [video] query counts, so a video bootstrap is a weighted sum."""
    vi = {v: i for i, v in enumerate(vids)}
    n = np.zeros(len(vids)); S = {f: np.zeros((len(R), len(vids))) for f in ("iou", "ciou", "share", "nshare")}
    for k in keys:
        n[vi[k[0]]] += 1
    for mi, r in enumerate(R):
        for k in keys:
            a, b, s = r.get(k, (0.0, 0.0, np.nan))
            j = vi[k[0]]; S["iou"][mi, j] += a; S["ciou"][mi, j] += b
            if s == s:
                S["share"][mi, j] += s; S["nshare"][mi, j] += 1
    return S, n


def stats(SO, nO, SC, nC, w, mi):
    """Per-model means under video weights w (counts of each video in the draw) for models mi."""
    mean = lambda S, n, f: (S[f][mi] @ w) / (n @ w) * 100
    return {"O": mean(SO, nO, "iou"), "C": mean(SC, nC, "iou"), "cO": mean(SO, nO, "ciou"), "cC": mean(SC, nC, "ciou"),
            "share": (SO["share"][mi] @ w) / np.maximum(SO["nshare"][mi] @ w, 1)}


def discordant(a, b):
    return sum((a[i] - a[j]) * (b[i] - b[j]) < 0 for i, j in itertools.combinations(range(len(a)), 2))


# The frozen pool (PREREGISTRATION_v2.md, "Models (frozen; 10 models)"). Output folders of the exploratory extension
# (2026 models, protocol swaps "<model>@<style>", smoke tests "<set>@N") are ignored unless --extended is given.
PREREG_MODELS = {"Qwen2.5-VL-7B-Instruct", "Time-R1-7B", "VideoChat-R1_7B", "MiMo-VL-7B-RL", "TimeLens-7B",
                 "Qwen3-VL-8B-Instruct", "TimeLens-8B", "VideoChat-Flash-Qwen2-7B_res448", "InternVL3_5-8B-HF",
                 "llava-onevision-qwen2-7b-ov-hf"}


def analyse(name, dirs, boot, rng, extended=False, drop=()):
    O_L = labels(os.path.join(ROOT, f"gpu_kit/data/{name}-original.json"))
    C_L = labels(os.path.join(ROOT, f"data/vtg/timelens/{name}-timelens.json"))
    found = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "*", f"{name}-*.jsonl")):
            m, lab = os.path.basename(os.path.dirname(f)), os.path.basename(f)[:-6].split("-")[-1]
            if (m not in PREREG_MODELS and not extended) or "@" in m or lab not in ("original", "timelens") or m in drop:
                continue
            if os.path.getsize(f) > os.path.getsize(found.get(m, {}).get(lab, f)) or lab not in found.get(m, {}):
                found.setdefault(m, {})[lab] = f  # a failed attempt on another instance leaves an empty file
    models, R, excluded = [], [], {}
    for m in sorted(found):
        if set(found[m]) >= {"original", "timelens"}:
            o, c = load(found[m]["original"], O_L), load(found[m]["timelens"], C_L)
            parsed = min(sum(x[2] == x[2] for x in o.values()) / len(O_L), sum(x[2] == x[2] for x in c.values()) / len(C_L))
            if parsed >= 0.95:  # pre-registered exclusion: failed runs only
                models.append(m); R.append((o, c))
            else:
                excluded[m] = f"parsed {parsed:.1%}"
    if len(models) < 3:
        return {"models": models, "excluded": excluded, "note": "fewer than 3 complete models"}
    vids = sorted({k[0] for k in O_L} | {k[0] for k in C_L})
    SO, nO = per_video([r[0] for r in R], list(O_L), vids)
    SC, nC = per_video([r[1] for r in R], list(C_L), vids)
    ones, allm = np.ones(len(vids)), np.arange(len(models))

    z = lambda x: (x - x.mean()) / (x.std() or 1)

    def tests(mi, w):
        s = stats(SO, nO, SC, nC, w, mi)
        return {"tau_miou": tau(s["O"], s["C"]), "tau_ciou": tau(s["cO"], s["cC"]),
                "rho": float(spearmanr(s["share"], z(s["C"]) - z(s["O"])).statistic), **s}

    def block(mi):
        mi = np.asarray(mi); names = [models[i] for i in mi]; pt = tests(mi, ones)
        # H1 robust flips, and the H2/H3 bounds: video bootstrap, models fixed
        dO, dC, vrho, vdlen, vtc = [], [], [], [], []
        for _ in range(boot):
            w = np.bincount(rng.integers(0, len(vids), len(vids)), minlength=len(vids)).astype(float)
            t = tests(mi, w); dO.append(t["O"]); dC.append(t["C"])
            vrho.append(t["rho"]); vdlen.append(t["tau_ciou"] - t["tau_miou"]); vtc.append(t["tau_ciou"])
        dO, dC = np.array(dO), np.array(dC); flips = []
        for i, j in itertools.combinations(range(len(mi)), 2):
            a, b = dO[:, i] - dO[:, j], dC[:, i] - dC[:, j]
            ciO, ciC = np.percentile(a, [2.5, 97.5]), np.percentile(b, [2.5, 97.5])
            if (ciO[0] > 0 and ciC[1] < 0) or (ciO[1] < 0 and ciC[0] > 0):
                flips.append([names[i], names[j]])
        clean = [f for f in flips if not set(f) & TIMELENS_TRAINED]
        # secondary: two-stage bootstrap (models, then videos)
        rho, dlen, tc = [], [], []
        for _ in range(boot):
            ms = rng.choice(mi, len(mi))
            if len(set(ms)) < 3:
                continue
            w = np.bincount(rng.integers(0, len(vids), len(vids)), minlength=len(vids)).astype(float)
            t = tests(ms, w)
            rho.append(t["rho"]); dlen.append(t["tau_ciou"] - t["tau_miou"]); tc.append(t["tau_ciou"])
        # H3.4: split-half reliability of the cIoU ranking
        rel = {"O": [], "C": []}
        for _ in range(200):
            h = rng.permutation(len(vids)) < len(vids) // 2
            a, b = stats(SO, nO, SC, nC, h.astype(float), mi), stats(SO, nO, SC, nC, (~h).astype(float), mi)
            rel["O"].append(tau(a["cO"], b["cO"])); rel["C"].append(tau(a["cC"], b["cC"]))
        dpairs = discordant(pt["O"], pt["C"]) - discordant(pt["cO"], pt["cC"])
        d = pt["tau_ciou"] - pt["tau_miou"]
        out = {
            "models": names,
            "mIoU_O": dict(zip(names, np.round(pt["O"], 2).tolist())), "mIoU_C": dict(zip(names, np.round(pt["C"], 2).tolist())),
            "cIoU_O": dict(zip(names, np.round(pt["cO"], 2).tolist())), "cIoU_C": dict(zip(names, np.round(pt["cC"], 2).tolist())),
            "pred_share_O": dict(zip(names, np.round(pt["share"], 3).tolist())),
            "H1_robust_flips": flips, "H1_flips_without_timelens_models": clean,
            "H1_pass": len(flips) >= 3 and len(clean) >= 1,
            "H2_rho": pt["rho"], "H2_minus_rho_lb95": float(np.nanpercentile(-np.array(vrho), 5)),
            "H2_minus_rho_lb95_two_stage": float(np.nanpercentile(-np.array(rho), 5)),
            "tau_O_C_miou": pt["tau_miou"], "tau_O_C_ciou": pt["tau_ciou"], "dTau_len": d,
            "fewer_discordant_pairs": int(dpairs),
            "dTau_len_lb95": float(np.percentile(vdlen, 5)), "tau_ciou_lb95": float(np.percentile(vtc, 5)),
            "dTau_len_lb95_two_stage": float(np.percentile(dlen, 5)), "tau_ciou_lb95_two_stage": float(np.percentile(tc, 5)),
            "ciou_split_half_tau": {k: float(np.median(v)) for k, v in rel.items()},
        }
        gap = z(pt["C"]) - z(pt["O"])  # one-sided permutation test over models (v2.1)
        perm = [spearmanr(pt["share"], rng.permutation(gap)).statistic for _ in range(100000)]
        out["H2_perm_p"] = float(np.mean(np.array(perm) <= pt["rho"]))
        out["H2_pass_without_loo"] = bool(pt["rho"] < 0 and out["H2_perm_p"] < 0.05 and out["H2_minus_rho_lb95"] > 0)
        out["H3_pass_without_loo"] = bool(d >= 0.15 and dpairs >= 3 and out["dTau_len_lb95"] > 0 and pt["tau_ciou"] >= 0.5
                                          and out["tau_ciou_lb95"] > 0 and min(out["ciou_split_half_tau"].values()) >= 0.6)
        return out

    res = {"excluded": excluded, "primary": block(allm)}
    keep = [i for i, m in enumerate(models) if m not in TIMELENS_TRAINED]
    if len(keep) >= 3:
        res["without_timelens_models"] = block(keep)
    res["leave_one_out"] = {models[i]: {k: v for k, v in block([j for j in allm if j != i]).items()
                                         if k in ("H1_pass", "H2_rho", "dTau_len", "tau_O_C_ciou")}
                            for i in allm} if len(models) >= 4 else {}
    loo, p = res["leave_one_out"].values(), res["primary"]  # v2.1: H2 and H3 must also hold in every leave-one-out set
    p["H2_pass"] = p["H2_pass_without_loo"] and bool(loo) and all(x["H2_rho"] < 0 for x in loo)
    p["H3_pass"] = p["H3_pass_without_loo"] and bool(loo) and all(x["dTau_len"] > 0 for x in loo)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=os.path.join(ROOT, "results/aws")); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/prereg_v2.json"))
    ap.add_argument("--extended", action="store_true", help="EXPLORATORY: add the 2026 models to the pool")
    ap.add_argument("--drop", nargs="*", default=[], help="pre-registered sensitivity: rerun without these models "
                    "(any model whose C mIoU is more than 2.0 from its published TimeLens Table 1 value)")
    a = ap.parse_args(); rng = np.random.default_rng(0)
    dirs = [d for d in glob.glob(os.path.join(a.root, "*")) if os.path.isdir(d)]
    res = {b: analyse(b, dirs, a.boot, rng, a.extended, set(a.drop)) for b in ("charades", "activitynet", "qvhighlights")}
    res["pool"] = ("EXPLORATORY extended pool" if a.extended else "pre-registered 10 models") + \
        (f" without {sorted(a.drop)} (sensitivity)" if a.drop else "")
    a_ = res["activitynet"].get("primary", {}); q_ = res["qvhighlights"].get("primary", {})
    if a_ and q_:
        # Addendum 2026-12-04, section 3: all three must hold. Until 2026-12-06 the code checked only the first; fixed
        # before any QVHighlights output was scored (found by review round 2).
        diff, flips = q_["tau_O_C_miou"] - a_["tau_O_C_miou"], len(q_["H1_robust_flips"])
        res["dose_response"] = {"tau_miou_qvh_minus_anet": diff, "dTau_len_qvh": q_["dTau_len"], "robust_flips_qvh": flips,
                                "conditions": {"tau_diff_ge_0.3": diff >= 0.3, "abs_dTau_len_le_0.15": abs(q_["dTau_len"]) <= 0.15,
                                               "robust_flips_lt_3": flips < 3},
                                "pass": diff >= 0.3 and abs(q_["dTau_len"]) <= 0.15 and flips < 3}
    json.dump(res, open(a.out, "w"), indent=1)
    print(res["pool"])
    for b, r in res.items():
        if b == "pool":
            continue
        p = r.get("primary") if isinstance(r, dict) else None
        if not p:
            print(b, r if b == "dose_response" else r.get("note", "")); continue
        print(f"{b}: {len(p['models'])} models | H1 {p['H1_pass']} ({len(p['H1_robust_flips'])} flips, "
              f"{len(p['H1_flips_without_timelens_models'])} without TimeLens) | H2 rho {p['H2_rho']:+.2f} pass {p['H2_pass']} | "
              f"tau mIoU {p['tau_O_C_miou']:+.2f} cIoU {p['tau_O_C_ciou']:+.2f} dTau_len {p['dTau_len']:+.2f} "
              f"(LB {p['dTau_len_lb95']:+.2f}) H3 {p['H3_pass']}")


if __name__ == "__main__":
    main()
