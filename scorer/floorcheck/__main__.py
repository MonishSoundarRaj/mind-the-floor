"""floorcheck command line.

  floorcheck score --pred PRED [PRED ...] --gt GT [--train TRAIN] [--bootstrap N] [--json OUT] [--latex]
  floorcheck grounding --test test.json [--train train.json] [--hard-out hard.json]
  floorcheck boundaries --gt k400_mr345_val.pkl [--pred submission.pkl] [--bootstrap N] [--json OUT]
(or python -m floorcheck ...)
"""

import argparse, json, math, os, pickle, sys


def _clean(x):
    """JSON-safe: NaN -> null."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and math.isnan(x):
        return None
    return x


def _default_name(paths, fmt):
    p = os.path.abspath(paths[0])
    if fmt == "timelens":  # harness layout: logs/<model>/<dataset>.jsonl
        return os.path.basename(os.path.dirname(p))
    return os.path.splitext(os.path.basename(p))[0]


def main(argv=None):
    from . import __version__
    ap = argparse.ArgumentParser(prog="floorcheck", description="Content-free floors and length-aware scores for "
                                 "temporal video grounding.")
    ap.add_argument("--version", action="version", version=f"floorcheck {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score grounding predictions with the floor, cIoU and length calibration",
                       description="Score one model's temporal grounding predictions.")
    s.add_argument("--pred", required=True, nargs="+", help="prediction file(s): TimeLens harness JSONL, generic rows "
                   "(JSON/JSONL with video, query and pred [s, e] or answer text), or lmms-eval logged samples; "
                   "several files (e.g. harness chunks) are merged")
    s.add_argument("--gt", required=True, help="ground truth: TimeLens-Bench annotation JSON or generic rows "
                   "(video, query, duration, span)")
    s.add_argument("--train", help="training split in the same formats: fits the fixed-window floor and enables the "
                   "text kNN floor")
    s.add_argument("--bootstrap", type=int, default=0, metavar="N", help="video-bootstrap resamples for 95%% intervals")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--json", metavar="OUT", help="write all results as JSON ('-' for stdout)")
    s.add_argument("--latex", action="store_true", help="print a LaTeX table row (mIoU, R@0.5, floor-normalised "
                   "mIoU, cIoU, length-calibrated mIoU) on stdout; the table then goes to stderr")
    s.add_argument("--name", help="model name for the LaTeX row (default: the harness model folder or file name)")
    s.add_argument("--pred-format", default="auto", choices=["auto", "timelens", "generic", "lmms-eval"])
    g = sub.add_parser("grounding", help="blind floors for a TimeLens-format grounding set")
    g.add_argument("--test", required=True)
    g.add_argument("--train")
    g.add_argument("--hard-out", help="write the blind-proof subset (needs --train)")
    b = sub.add_parser("boundaries", help="GEBD scoring with no-video floors")
    b.add_argument("--gt", required=True, help="official mr345 ground-truth pickle")
    b.add_argument("--pred", help="pickle of {video_id: [boundary seconds]}; without it, only the no-video floor")
    b.add_argument("--bootstrap", type=int, default=0, metavar="N",
                   help="video-bootstrap resamples for the normalized score's 95%% interval")
    b.add_argument("--json", metavar="OUT", help="write the full report as JSON ('-' for stdout)")
    a = ap.parse_args(argv)

    if a.cmd == "score":
        from .score import score, format_table, format_latex
        try:
            res = score(a.pred, a.gt, a.train, a.bootstrap, a.seed, a.pred_format)
        except (ValueError, OSError) as e:
            sys.exit(f"floorcheck: {e}")
        quiet_stdout = a.latex or a.json == "-"
        print(format_table(res), file=sys.stderr if quiet_stdout else sys.stdout)
        if a.json:
            text = json.dumps(_clean(res), indent=1, default=float)
            if a.json == "-":
                print(text)
            else:
                with open(a.json, "w") as f:
                    f.write(text + "\n")
        if a.latex:
            print(format_latex(res, a.name or _default_name(a.pred, res["inputs"]["pred_format"])))
    elif a.cmd == "grounding":
        from .grounding import floors, predicted_floor, blind_solvable
        test = json.load(open(a.test))
        train = json.load(open(a.train)) if a.train else None
        for m, s in floors(test, train).items():
            print(f"{m:34s} mIoU {s['mIoU']:5.1f}  R@0.3 {s['R@0.3']:5.1f}  R@0.5 {s['R@0.5']:5.1f}  R@0.7 {s['R@0.7']:5.1f}")
        p = predicted_floor(test)
        print(f"{'predicted from annotation stats':34s} mIoU {p['predicted_floor_mIoU']:5.1f}  (mean moment share {p['mean_moment_share']:.1f}%)")
        if a.hard_out and train:
            solv, hard = blind_solvable(test, train)
            json.dump([{"video": v, "query": q} for v, q in hard], open(a.hard_out, "w"))
            print(f"blind-solvable at IoU>=0.3: {len(solv)} / {len(solv) + len(hard)}; blind-proof subset written to {a.hard_out}")
    else:
        from .boundaries import load_gt, report, evenly_spaced, official_f1, avg_f1, grid
        gt = load_gt(a.gt)
        if a.pred:
            with open(a.pred, "rb") as f:
                r = report(gt, pickle.load(f, encoding="latin1"), a.bootstrap)
            if a.json:
                text = json.dumps(r, indent=1, default=float)
                if a.json == "-":
                    print(text)
                    return
                open(a.json, "w").write(text + "\n")
            print(f"official F1@0.05       {r['official_F1@0.05']:.3f}   (no video, 9 evenly spaced: "
                  f"{r['no_video_reference']['official_F1@0.05 (9 evenly spaced)']:.3f})")
            print(f"Avg F1 (0.05-0.5)      {r['avg_F1@0.05:0.5']:.3f}   (no video, grid 1.5 s: "
                  f"{r['no_video_reference']['avg_F1 (grid 1.5 s)']:.3f})")
            print(f"rater-mean F1@0.05     {r['rater_mean_F1@0.05']:.3f}")
            print(f"F1@0.02                {r['F1@0.02']:.3f}")
            ns = r["normalized_strict"]
            ci = f"  95% CI [{ns['mean_ci95'][0]:+.3f}, {ns['mean_ci95'][1]:+.3f}]" if "mean_ci95" in ns else ""
            print(f"normalized (0 = best no-video, 1 = human), Rel.Dis 0.01/0.02/0.03: "
                  f"{ns[0.01]:+.3f} {ns[0.02]:+.3f} {ns[0.03]:+.3f}  mean {ns['mean']:+.3f}{ci}")
        else:
            print(f"no-video floor: 9 evenly spaced F1@0.05 {official_f1(gt, evenly_spaced(gt, 9)):.3f}; "
                  f"grid 1.5 s Avg F1 {avg_f1(gt, grid(gt, 1.5)):.3f}")


if __name__ == "__main__":
    main()
