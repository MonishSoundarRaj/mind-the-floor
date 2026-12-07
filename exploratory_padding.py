"""EXPLORATORY distractor-padding control (user request 2026-12-06; written before any padded run; HANDOFF 16h).

Same 300 original-label questions per benchmark as the blind control. Conditions (gpu_kit/make_padded_sets.py):
  real      each model's existing original-label run on these questions;
  padnone   the target re-encoded alone (<= 480 px high, H.264): the re-encode effect;
  padblack  black before and after, 3x the target's length, target at a random position: frame budget and position,
            with an obvious boundary;
  padreal   the same layout with clips of other videos of the same benchmark: real distractors.
Per model and condition: mIoU and parse rate against the original labels (shifted by the pre-padding), and, for the
padded conditions, how often the predicted centre falls inside the target clip ("found the clip"). Drops: padnone -
padblack (frame budget and position) and padblack - padreal (distractors), with 95% bootstrap intervals over
questions (one per video). Floors on the same questions: the whole video (naive; about a third of the original floor
when padded) and the cut-aware floor, which predicts exactly the target clip without reading the question (equal to
the original whole-video floor: a model that only finds the cuts can reach it).
Scored with the pre-registered loader (prereg_v2_analysis.load). The ten pre-registered models on Charades, the eight
that pass the exclusion rule on ActivityNet.
Usage: python exploratory_padding.py [root]   -> results/exploratory_padding.json
"""

import glob, json, os, sys
import numpy as np
from headline_full import ROOT, labels
from exploratory_labels import files_for
from prereg_v2_analysis import PREREG_MODELS, load

PAD = ("padnone", "padblack", "padreal")
B, SEED = 1000, 0


def iou(p, g):
    i = max(0.0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def largest(root, model, ds):
    fs = glob.glob(os.path.join(root, "*", model, f"{ds}.jsonl"))
    return max(fs, key=os.path.getsize) if fs else None


def first_spans(path):
    out = {}
    for line in open(path):
        for k, v in json.loads(line).items():
            out[os.path.splitext(k.split(">>>")[0])[0]] = (v.get("timestamps") or [None])[0]
    return out


def boot_ci(d, rng):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/aws")
    rng = np.random.default_rng(SEED)
    out = {"note": "EXPLORATORY distractor-padding control (user request 2026-12-06)"}
    for b in ("charades", "activitynet"):
        plan = json.load(open(os.path.join(ROOT, f"results/padding_plan_{b}.json")))
        LO = labels(os.path.join(ROOT, f"gpu_kit/data/{b}-original.json"))
        Lreal = {k: v for k, v in LO.items() if k in labels(os.path.join(ROOT, f"gpu_kit/data/{b}-blind.json"))}
        L = {c: labels(os.path.join(ROOT, f"gpu_kit/data/{b}-{c}.json")) for c in PAD}
        # one question per target video: align every condition by target video id
        order = sorted(k[0] for k in Lreal)
        real_by = {k[0]: k for k in Lreal}
        keys = {"real": [real_by[v] for v in order]}
        for c in PAD:
            by = {k[0].rsplit("__", 1)[0]: k for k in L[c]}
            keys[c] = [by[v] for v in order if v in by]
        base = {c: [k[0].rsplit("__", 1)[0] for k in keys[c]] for c in PAD}  # target video of each padded question
        floors = {"real_whole_video": 100 * np.mean([max(iou((0, x["d"]), w) for w in x["wins"]) for x in Lreal.values()])}
        for c in ("padblack", "padreal"):
            floors[f"{c}_whole_video"] = 100 * np.mean([max(iou((0, L[c][k]["d"]), w) for w in L[c][k]["wins"]) for k in keys[c]])
            floors[f"{c}_cut_aware"] = 100 * np.mean([max(iou((plan[v]["a"], plan[v]["a"] + plan[v]["target_dur"]), w)
                                                          for w in L[c][k]["wins"]) for k, v in zip(keys[c], base[c])])
        F = files_for(b, root)  # the pool that passes the pre-registered rule on this benchmark
        res = {"n": len(keys["real"]), "floors": floors, "models": {}}
        for m in sorted(PREREG_MODELS):
            if (m, "original") not in F:
                continue
            paths = {"real": F[(m, "original")]}
            paths.update({c: largest(root, m, f"{b}-{c}") for c in PAD})
            row, per = {}, {}
            for c, p in paths.items():
                if not p:
                    continue
                Lc = Lreal if c == "real" else L[c]
                r = load(p, Lc)
                a = np.array([r.get(k, (0.0, 0.0, float("nan"))) for k in keys[c]])
                row[c] = {"answered": int(sum(k in r for k in keys[c])), "mIoU": 100 * float(a[:, 0].mean()),
                          "parse_rate": 100 * float(np.mean(~np.isnan(a[:, 2])))}
                per[c] = a[:, 0]
                if c in ("padblack", "padreal"):
                    sp = first_spans(p)
                    inside = [plan[v]["a"] <= (s[0] + s[1]) / 2 <= plan[v]["a"] + plan[v]["target_dur"]
                              for k, v in zip(keys[c], base[c]) if (s := sp.get(k[0])) and len(s) == 2 and s[0] < s[1]]
                    row[c]["found_clip_pct"] = 100 * float(np.mean(inside)) if inside else None
            complete = {c for c in row if row[c]["answered"] == len(keys[c])}
            for x, y, name in (("real", "padnone", "reencode"), ("padnone", "padblack", "frame_budget_and_position"),
                               ("padblack", "padreal", "distractors"), ("real", "padreal", "total")):
                if x in complete and y in complete:
                    d = per[x] - per[y]  # same questions, aligned by target video (keys built from `order`)
                    row[f"drop_{name}"] = {"mIoU": 100 * float(d.mean()), "ci95": boot_ci(d, rng)}
            res["models"][m] = row
        out[b] = res
    json.dump(out, open(os.path.join(ROOT, "results/exploratory_padding.json"), "w"), indent=1)
    for b in ("charades", "activitynet"):
        r = out[b]
        print(f"{b}: {r['n']} questions; floors " + ", ".join(f"{k} {v:.1f}" for k, v in r["floors"].items()))
        for m, row in r["models"].items():
            print(f"  {m:34s} " + "  ".join(f"{c} {row[c]['mIoU']:5.1f}" for c in ("real",) + PAD if c in row))


if __name__ == "__main__":
    main()
