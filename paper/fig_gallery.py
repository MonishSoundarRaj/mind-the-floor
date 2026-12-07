"""Qualitative figure: three real questions, each a strip of frames across the video and the answers on a timeline.
Examples are chosen by rule, not by eye, from the 300-question sets of the shuffled-frame and padding controls:
  (a) ActivityNet Captions, original labels: among questions where predicting the whole video beats all eight models of
      the pool, the one with the median margin;
  (b) Charades-STA, original labels: among questions where every model beats predicting the whole video, the one with
      the median margin;
  (c) Charades-STA, black padding: among Time-R1 answers whose centre falls in the padding but which would overlap the
      label with IoU >= 0.5 if read as times from the start of the target clip, the one with the median gain.
Frames come from the re-encoded target videos of the padding control (data/tmp/frontier/videos/<benchmark>/
<video>__padnone.mp4, local copies of the benchmark videos; not redistributed). In (c) the padding is black, so its
frames are drawn black, and the clip's frames are taken at the matching offsets.
Usage: .venv/bin/python paper/fig_gallery.py [video_dir]   -> paper/figs/fig_gallery.{pdf,png}
"""

import glob, json, os, subprocess, sys, tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from headline_full import labels  # noqa: E402
from prereg_v2_analysis import load, PREREG_MODELS  # noqa: E402
from exploratory_labels import files_for  # noqa: E402
from figs_main import INK, GREY, MUTED, FLOOR, ORANGE, FULL_W, clean, save  # noqa: E402

SHOW = [("Time-R1-7B", "Time-R1"), ("Qwen3-VL-8B-Instruct", "Qwen3-VL-8B"), ("TimeLens-8B", "TimeLens-8B")]
NF = 8


def iou(p, g):
    i = max(0.0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def nq(q):
    return " ".join(q.split()).strip().strip(".").strip().lower()


def answers(path, vid):
    """{normalised query: (first span, query text)} for one video of a run file."""
    out = {}
    for line in open(path):
        for key, v in json.loads(line).items():
            kv, q, _ = key.split(">>>")
            if os.path.splitext(kv)[0] == vid:
                out[nq(q)] = ((v.get("timestamps") or [None])[0], q.strip())
    return out


def pick(b, rule):
    LO = labels(os.path.join(ROOT, f"gpu_kit/data/{b}-original.json"))
    keys = sorted(labels(os.path.join(ROOT, f"gpu_kit/data/{b}-blind.json")))
    L = {k: LO[k] for k in keys}
    F = files_for(b, os.path.join(ROOT, "results/aws"))
    models = [m for m in sorted(PREREG_MODELS) if (m, "original") in F]
    I = {m: load(F[(m, "original")], L) for m in models}
    sc = lambda m, k: I[m].get(k, (0.0,))[0]
    guess = {k: max(iou((0, L[k]["d"]), w) for w in L[k]["wins"]) for k in keys}
    if rule == "guess_wins":
        cand = [(guess[k] - max(sc(m, k) for m in models), k) for k in keys if all(guess[k] > sc(m, k) for m in models)]
    else:
        cand = [(min(sc(m, k) for m in models) - guess[k], k) for k in keys if all(sc(m, k) > guess[k] for m in models)]
    cand.sort()
    _, k = cand[len(cand) // 2]
    preds, q = {}, k[1]
    for m, _ in SHOW:
        hit = [v for qq, v in answers(F[(m, "original")], k[0]).items() if qq == nq(k[1])]
        preds[m] = hit[0][0] if hit else None
        q = hit[0][1] if hit else q
    return {"video": k[0], "query": q, "d": L[k]["d"], "wins": L[k]["wins"], "guess": [0.0, L[k]["d"]], "preds": preds,
            "n": len(cand), "pad": None}


def pick_padblack():
    b = "charades"
    plan = json.load(open(os.path.join(ROOT, f"results/padding_plan_{b}.json")))
    L = labels(os.path.join(ROOT, f"gpu_kit/data/{b}-padblack.json"))
    runs = {m: max(glob.glob(os.path.join(ROOT, "results/aws", "*", m, f"{b}-padblack.jsonl")), key=os.path.getsize)
            for m, _ in SHOW}
    first = {}
    for m, p in runs.items():
        first[m] = {}
        for line in open(p):
            for key, v in json.loads(line).items():
                first[m][os.path.splitext(key.split(">>>")[0])[0]] = ((v.get("timestamps") or [None])[0], key.split(">>>")[1].strip())
    cand = []
    for (vid, q), x in L.items():
        base = vid.rsplit("__", 1)[0]
        a, T = plan[base]["a"], plan[base]["target_dur"]
        s = first["Time-R1-7B"].get(vid, (None,))[0]
        if not s or len(s) != 2 or not s[0] < s[1] or a <= (s[0] + s[1]) / 2 <= a + T:
            continue
        sh = max(iou((s[0] + a, s[1] + a), w) for w in x["wins"])
        if sh >= 0.5:
            cand.append((sh - max(iou(s, w) for w in x["wins"]), vid, base, a, T, x))
    cand.sort()
    _, vid, base, a, T, x = cand[len(cand) // 2]
    return {"video": base, "query": first["Time-R1-7B"][vid][1], "d": x["d"], "wins": x["wins"], "guess": [0.0, x["d"]],
            "preds": {m: first[m].get(vid, (None,))[0] for m, _ in SHOW}, "n": len(cand), "pad": (a, T)}


def grab(path, t):
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "f.png")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{max(0.0, t):.2f}", "-i", path, "-frames:v", "1",
                        "-vf", "scale=-2:240", "-y", f], check=True)
        return plt.imread(f)[..., :3]


def crop_to(im, aspect):
    """Centre-crop an image to width/height = aspect (fills the cell without distortion)."""
    h, w = im.shape[:2]
    if w / h > aspect:
        nw = int(round(h * aspect)); x0 = (w - nw) // 2
        return im[:, x0:x0 + nw]
    nh = int(round(w / aspect)); y0 = (h - nh) // 2
    return im[y0:y0 + nh]


def main():
    from matplotlib.patches import Rectangle
    vdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data/tmp/frontier/videos")
    rows = [("activitynet", "ActivityNet Captions", pick("activitynet", "guess_wins")),
            ("charades", "Charades-STA", pick("charades", "models_win")),
            ("charades", "Charades-STA, black padding", pick_padblack())]
    NC, S, LANE = 10, 2.2, 0.62  # filmstrip cells; strip height and lane spacing in lane units
    lanes = [("labelled moment", ORANGE), ("whole video (no video)", FLOOR)] + [(n, "#8f8f88") for _, n in SHOW]
    fig = plt.figure(figsize=(FULL_W, 4.7))
    gs = fig.add_gridspec(3, 1, hspace=0.5, left=0.135, right=0.985, top=0.95, bottom=0.05)
    for r, (b, title, ex) in enumerate(rows):
        ax = fig.add_subplot(gs[r])
        D = ex["d"]
        ylo = -LANE * len(lanes) - 0.25
        ax.set_xlim(0, D); ax.set_ylim(ylo, S + 0.02)
        fig.canvas.draw()
        pos = ax.get_position(); W, H = fig.get_size_inches()
        cell_w_in = W * pos.width / NC
        strip_h_in = H * pos.height * S / (S + 0.02 - ylo)
        aspect = cell_w_in / strip_h_in
        path = os.path.join(vdir, b, f"{ex['video']}__padnone.mp4")
        pad = ex["pad"]
        edges = [k * D / NC for k in range(NC + 1)]
        if pad:  # cell edges at the clip's edges, so the black padding ends exactly where the clip starts
            cw = D / NC
            for e in (pad[0], pad[0] + pad[1]):
                g = min(range(1, NC), key=lambda k: abs(edges[k] - e))
                if abs(edges[g] - e) < 0.35 * cw:
                    edges[g] = e  # move the nearest cell edge instead of leaving a sliver
                else:
                    edges.append(e)
            edges = sorted(set(edges))
        segs = [(a0, a1) for a0, a1 in zip(edges[:-1], edges[1:]) if a1 - a0 > 1e-6]
        for n, (t0, t1) in enumerate(segs):
            tc = (t0 + t1) / 2
            if pad and not (pad[0] <= tc <= pad[0] + pad[1]):
                im = np.zeros((10, 10, 3))
            else:
                off = pad[0] if pad else 0.0
                cands = [grab(path, t0 + f * (t1 - t0) - off) for f in (0.5, 0.25, 0.75)]
                # keep the frame with the most visual content, avoiding title cards and fades (near-white or black)
                im = max(cands, key=lambda c: c.std() if 0.08 < c.mean() < 0.85 else -1.0)
                im = crop_to(im, aspect * (t1 - t0) / (D / NC))
            ax.imshow(im, extent=(t0, t1, 0, S), aspect="auto", zorder=2, interpolation="lanczos")
            if n:
                ax.plot([t0, t0], [0, S], color="white", lw=1.2, zorder=3)
        g0, g1 = ex["wins"][0]
        ax.add_patch(Rectangle((g0, 0), g1 - g0, S, facecolor=ORANGE, alpha=0.18, lw=0, zorder=4))
        ax.add_patch(Rectangle((g0, 0), g1 - g0, S, fill=False, edgecolor=ORANGE, lw=1.6, zorder=5))
        spans = [ex["wins"][0], ex["guess"]] + [ex["preds"][m] for m, _ in SHOW]
        for k, ((name, col), sp) in enumerate(zip(lanes, spans)):
            y = -LANE * (k + 0.75)
            ax.plot([0, D], [y, y], color="#efefea", lw=4.2, solid_capstyle="round", zorder=1)
            if sp:
                ax.plot([sp[0], sp[1]], [y, y], color=col, lw=4.2, solid_capstyle="round", zorder=3,
                        alpha=0.45 if name.startswith("whole") else 1.0)
            ax.text(-0.012 * D, y, name, ha="right", va="center", fontsize=6.6, color=INK)
        if pad:  # dashed guides where the clip starts and ends
            for x in (pad[0], pad[0] + pad[1]):
                ax.plot([x, x], [ylo + 0.1, 0], color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
        ax.set_yticks([])
        for sp_ in ("left", "right", "top"):
            ax.spines[sp_].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdb6")
        ax.tick_params(axis="x", labelsize=6.3, colors=MUTED, length=2)
        ticks = [t for t in ax.get_xticks() if 0 <= t <= D]
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g} s" if t == ticks[-1] else f"{t:g}" for t in ticks])
        ax.set_title(f"$\\bf{{{'abc'[r]})}}$   {title}   \u201c{ex['query'].rstrip('.')}\u201d", loc="left",
                     fontsize=7.5, color=INK, pad=3)
    save(fig, "fig_gallery")
    print({t: (ex["video"], ex["query"], f"chosen from {ex['n']}") for _, t, ex in rows})


if __name__ == "__main__":
    main()
