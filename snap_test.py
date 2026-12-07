"""Does moving grid points onto real visual changes help? Official protocol, all
5 raters. Each 1 s grid point moves to the largest change within +-0.5 s."""
import glob, os, numpy as np
from audit_baselines import load_gt, official_f1, grid

gt = load_gt("k400_mr345_val_min_change_duration0.3.pkl")
by_file = {os.path.basename(g["path_video"])[:-4]: v for v, g in gt.items()}
C = {}
for f in glob.glob("results/fps8/*.npz"):
    key = os.path.basename(f)[:-4]
    v = by_file.get(key)
    if v is None or float(gt[v]["f1_consis_avg"]) < 0.3:
        continue
    z = np.load(f)
    t = z["times"]
    C[v] = {"t": (t[1:] + t[:-1]) / 2, "vis_cos": z["vis_cos"], "pix": z["pix"]}
sub = {v: gt[v] for v in C}


def snap(sig):
    out = {}
    for v, c in C.items():
        dets = []
        for p in np.arange(1.0, float(gt[v]["video_duration"]), 1.0):
            m = np.abs(c["t"] - p) <= 0.5
            dets.append(float(c["t"][m][np.argmax(c[sig][m])]) if m.any() else p)
        out[v] = sorted(set(dets))
    return out


rng = np.random.default_rng(0)
jit = {v: sorted(set(np.clip(np.arange(1.0, float(gt[v]["video_duration"]), 1.0) + rng.uniform(-0.5, 0.5, len(np.arange(1.0, float(gt[v]["video_duration"]), 1.0))), 0, None))) for v in C}
print(f"{len(sub)} clips")
for th in [0.05, 0.03, 0.02]:
    print(f"Rel.Dis {th:.2f}: grid {official_f1(sub, grid(sub, 1.0), th):.3f} | snapped to vision change {official_f1(sub, snap('vis_cos'), th):.3f}"
          f" | snapped to colour change {official_f1(sub, snap('pix'), th):.3f} | random shift (control) {official_f1(sub, jit, th):.3f}")
