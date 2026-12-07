"""Untuned grid sweep on Kinetics-GEBD val: official F1@0.05 of "a boundary every k seconds" (no video), for k from 0.5 to
2 s. The paper's appendix uses it to show the grid is fragile: it beats FlowGEBD (0.713) only at 1.0 and 1.3 s.
Same official F1 port and grid as audit_baselines.py. Writes results/gebd_grid_sweep.json.
Usage: .venv/bin/python gebd_grid_sweep.py
"""

import json, os
from audit_baselines import ROOT, load_gt, official_f1, grid

SPACINGS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0]


def main():
    va = load_gt("k400_mr345_val_min_change_duration0.3.pkl")
    res = {str(k): official_f1(va, grid(va, k)) for k in SPACINGS}
    for k, f in res.items():
        print(f"  every {k:>4} s   F1@0.05 {f:.4f}{'   > FlowGEBD 0.713' if f > 0.7135 else ''}")
    json.dump(res, open(os.path.join(ROOT, "results/gebd_grid_sweep.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
