"""Human reference: score each annotator against the other annotators of the
same clip (leave-one-rater-out) with the official protocol, and score the
content-free baselines against exactly the same held-in raters. Repeated over
Rel.Dis thresholds and with the rater-mean variant.
"""

import numpy as np
from audit_baselines import load_gt, official_f1, grid, even_n


def loo_sets(gt, rng):
    """For each clip pick one rater as 'human prediction'; GT keeps the others."""
    held, human = {}, {}
    for vid, g in gt.items():
        raters = g["substages_timestamps"]
        if float(g["f1_consis_avg"]) < 0.3 or len(raters) < 2:
            continue
        r = int(rng.integers(len(raters)))
        g2 = dict(g)
        g2["substages_timestamps"] = [x for i, x in enumerate(raters) if i != r]
        held[vid] = g2
        human[vid] = list(raters[r])
    return held, human


if __name__ == "__main__":
    for name, k, n in [("Kinetics-GEBD val", "k400_mr345_val_min_change_duration0.3.pkl", 9),
                       ("HMDB-GEBD", "hmdb_mr345_min_change_duration0.3.pkl", 3)]:
        gt = load_gt(k)
        print(f"== {name} (one random rater held out per clip as the 'human'; others are GT) ==")
        for th in [0.01, 0.02, 0.03, 0.05, 0.10]:
            rows = []
            for seed in range(3):
                held, human = loo_sets(gt, np.random.default_rng(seed))
                gk = grid(held, 1.0 if "Kinetics" in name else 0.75)
                ev = even_n(held, n)
                rows.append([official_f1(held, human, th), official_f1(held, gk, th), official_f1(held, ev, th),
                             official_f1(held, human, th, agg="mean"), official_f1(held, gk, th, agg="mean"),
                             official_f1(held, ev, th, agg="mean")])
            m = np.mean(rows, axis=0)
            print(f"  Rel.Dis {th:.2f} | best-rater F1: human {m[0]:.3f}  grid {m[1]:.3f}  even-{n} {m[2]:.3f}"
                  f" | rater-mean F1: human {m[3]:.3f}  grid {m[4]:.3f}  even-{n} {m[5]:.3f}")
