"""EXPLORATORY frontier check, summary (HANDOFF 16i): scores the Bedrock runs of exploratory_frontier.py on the 300 + 300
blind-set questions (original labels) with the pre-registered loader, next to the whole-video floor on the same
questions. Per model and benchmark: mIoU and parse rate with normal and shuffled frames; the gap above the floor and
the drop under shuffling, each with a 95% bootstrap interval over questions (one question per video).
Usage: python exploratory_frontier_summary.py   -> results/exploratory_frontier.json
"""

import glob, json, os
import numpy as np
from headline_full import ROOT, labels
from prereg_v2_analysis import load

B, SEED = 2000, 0


def iou(p, g):
    i = max(0.0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def ci(d, rng):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]


def main():
    rng = np.random.default_rng(SEED)
    out = {"note": "EXPLORATORY frontier check on Amazon Bedrock (32 frames as images; see exploratory_frontier.py)"}
    models = sorted(os.path.basename(d) for d in glob.glob(os.path.join(ROOT, "results/frontier/*")) if os.path.isdir(d))
    for b in ("charades", "activitynet"):
        LO = labels(os.path.join(ROOT, f"gpu_kit/data/{b}-original.json"))
        keys = sorted(k for k in labels(os.path.join(ROOT, f"gpu_kit/data/{b}-blind.json")))
        L = {k: LO[k] for k in keys}
        floor = np.array([max(iou((0.0, L[k]["d"]), w) for w in L[k]["wins"]) for k in keys])
        res = {"n": len(keys), "whole_video_floor_mIoU": 100 * float(floor.mean()), "models": {}}
        for m in models:
            row, arr = {}, {}
            for c, suffix in (("normal", ""), ("shuffled", "-shuffled")):
                p = os.path.join(ROOT, f"results/frontier/{m}/{b}-blind{suffix}.jsonl")
                if not os.path.exists(p):
                    continue
                r = load(p, L)
                rejected = sum(1 for line in open(p) if '"stop": "rejected"' in line)
                a = np.array([r.get(k, (0.0, 0.0, float("nan"))) for k in keys])
                answered = int(sum(k in r for k in keys))
                if answered < len(keys):  # an unfinished run is not scored
                    row[c] = {"answered": answered, "incomplete": True}
                    continue
                row[c] = {"answered": answered, "rejected_inputs": rejected, "mIoU": 100 * float(a[:, 0].mean()),
                          "parse_rate": 100 * float(np.mean(~np.isnan(a[:, 2])))}
                arr[c] = a[:, 0]
            if "normal" in arr:
                row["gap_above_floor"] = {"mIoU": 100 * float((arr["normal"] - floor).mean()), "ci95": ci(arr["normal"] - floor, rng)}
            if "normal" in arr and "shuffled" in arr:
                d = arr["normal"] - arr["shuffled"]
                row["drop_shuffled"] = {"mIoU": 100 * float(d.mean()), "ci95": ci(d, rng)}
            res["models"][m] = row
        out[b] = res
    json.dump(out, open(os.path.join(ROOT, "results/exploratory_frontier.json"), "w"), indent=1)
    for b in ("charades", "activitynet"):
        r = out[b]
        print(f"{b}: floor {r['whole_video_floor_mIoU']:.1f}")
        for m, row in r["models"].items():
            g, d = row.get("gap_above_floor", {}), row.get("drop_shuffled", {})
            if "mIoU" not in row.get("normal", {}):
                print(f"  {m:24s} incomplete ({row.get('normal', {}).get('answered', 0)} of {r['n']})"); continue
            print(f"  {m:24s} normal {row['normal']['mIoU']:5.1f}  gap {g.get('mIoU', 0):+5.1f} {[round(x, 1) for x in g.get('ci95', [])]}"
                  f"  shuffled {row.get('shuffled', {}).get('mIoU', float('nan')):5.1f}  drop {d.get('mIoU', float('nan')):5.1f} "
                  f"{[round(x, 1) for x in d.get('ci95', [])]}")


if __name__ == "__main__":
    main()
