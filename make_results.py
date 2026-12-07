"""One command from finished runs to every number in the paper, without peeking at unfinished benchmarks.

1. Sync predictions from S3 if a local .mtf_s3 file names the bucket (skip with --no-sync).
2. Completeness gate (shows no scores): for each benchmark, every pre-registered model under both label sets must
   have answered >= 99.9% of the queries. Prints coverage and the pre-registered parse rate (exclusion below 95%).
3. Builds results/_gated/ with links to the prediction files of complete benchmarks only, and runs every analysis on
   it, so an incomplete benchmark (e.g. ActivityNet mid-run) is never scored:
     prereg_v2_analysis.py (--boot 2000), the same without VideoChat-R1 (pre-registered sensitivity),
     exploratory_labels.py, length_analysis.py, exploratory_label_shrink.py per complete benchmark.
4. make_numbers.py writes paper/draft/numbers.tex, which selects the pre-written text in paper/draft/outcomes.tex.
Usage: .venv/bin/python make_results.py [--no-sync] [--boot 2000]
"""

import argparse, glob, json, os, shutil, subprocess, sys
from headline_full import ROOT, labels
from exploratory_labels import files_for, spans
from prereg_v2_analysis import PREREG_MODELS

BENCH = ("charades", "activitynet", "qvhighlights")
AWS = os.path.join(ROOT, "results/aws")
GATED = os.path.join(ROOT, "results/_gated")
PY = sys.executable


def run(args, out=None):
    print("$", " ".join(os.path.relpath(a, ROOT) if a.startswith(ROOT) else a for a in args), flush=True)
    with open(out, "w") if out else open(os.devnull, "w") as f:
        r = subprocess.run(args, cwd=ROOT, stdout=f if out else None, text=True)
    if r.returncode:
        sys.exit(f"failed: {args}")


def gate():
    complete = []
    for b in BENCH:
        L = {"original": labels(os.path.join(ROOT, f"gpu_kit/data/{b}-original.json")),
             "timelens": labels(os.path.join(ROOT, f"data/vtg/timelens/{b}-timelens.json"))}
        F = files_for(b, AWS, include_excluded=True)  # the gate reports every run, excluded ones included
        rows, ok = [], True
        for m in sorted(PREREG_MODELS):
            for lab in ("original", "timelens"):
                if (m, lab) not in F:
                    rows.append((m, lab, 0.0, None)); ok = False; continue
                P = spans(F[(m, lab)], L[lab])
                cov = len(P) / len(L[lab])
                parsed = sum(v is not None for v in P.values()) / len(L[lab])
                rows.append((m, lab, cov, parsed)); ok &= cov >= 0.999
        done = sum(r[2] >= 0.999 for r in rows)
        print(f"\n{b}: {done}/{len(rows)} runs complete -> {'COMPLETE' if ok else 'incomplete, not scored'}")
        for m, lab, cov, parsed in rows:
            if cov > 0:
                flag = "  <95% parsed: EXCLUDE per pre-registration" if parsed is not None and parsed < 0.95 else ""
                print(f"  {m:34s} {lab:9s} coverage {cov:6.1%}  parsed {parsed:6.1%}{flag}")
        if ok:
            complete.append(b)
    return complete


def build_gated(complete):
    shutil.rmtree(GATED, ignore_errors=True)
    for f in glob.glob(os.path.join(AWS, "*", "*", "*.jsonl")):
        if os.path.basename(f).split("-")[0] in complete:
            dst = os.path.join(GATED, os.path.relpath(f, AWS))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(f, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    cfg = os.path.join(ROOT, ".mtf_s3")  # local, untracked: "<s3 url of the run's v2 prefix> <aws profile>"
    if not a.no_sync and os.path.exists(cfg):
        url, profile = open(cfg).read().split()[:2]
        run(["aws", "s3", "sync", url, AWS, "--quiet", "--profile", profile])
    complete = gate()
    if not complete:
        sys.exit("\nno complete benchmark; nothing scored")
    print(f"\nscoring only: {', '.join(complete)}\n")
    build_gated(complete)
    run([PY, "prereg_v2_analysis.py", GATED, "--boot", str(a.boot), "--out", os.path.join(ROOT, "results/prereg_v2.json")])
    run([PY, "prereg_v2_analysis.py", GATED, "--boot", str(a.boot), "--drop", "VideoChat-R1_7B",
         "--out", os.path.join(ROOT, "results/prereg_v2_drop_vcr1.json")])
    run([PY, "prereg_v2_analysis.py", GATED, "--boot", str(a.boot), "--drop", "Time-R1-7B", "TimeLens-7B", "TimeLens-8B",
         "VideoChat-R1_7B", "--out", os.path.join(ROOT, "results/exploratory_neutral6.json")])  # the six convention-neutral models
    run([PY, "prereg_v2_analysis.py", GATED, "--boot", str(a.boot), "--drop", "Time-R1-7B", "TimeLens-7B", "TimeLens-8B",
         "VideoChat-R1_7B", "MiMo-VL-7B-RL", "--out", os.path.join(ROOT, "results/exploratory_neutral5.json")])
    # the five models trained on neither convention, as declared in the addendum (section 5); neutral6 also keeps MiMo-VL
    run([PY, "exploratory_labels.py", GATED])
    run([PY, "exploratory_protocol_swaps.py", AWS])  # Charades, original labels: base and RL models under each other's protocols
    run([PY, "exploratory_protocol_swaps.py", AWS, "activitynet"])  # the same on a 1,001-question ActivityNet sample
    run([PY, "exploratory_2026_models.py", AWS])  # models released in 2026, outside the pre-registered pool
    run([PY, "prereg_v2_analysis.py", "--extended", "--out", os.path.join(ROOT, "results/exploratory_prereg_v2_extended.json")])
    run([PY, "length_analysis.py", GATED], out=os.path.join(ROOT, "results/length_analysis.txt"))
    for b in complete:
        run([PY, "exploratory_label_shrink.py", b, GATED])
        run([PY, "exploratory_recall.py", b, GATED])  # R@0.3/0.5/0.7 under IoU and cIoU
        run([PY, "exploratory_calibration.py", b, GATED])  # calibration sample size, convention matching, blind-proof
        run([PY, "exploratory_kept_replaced.py", b, GATED])  # post hoc (2026-12-06): kept vs dropped vs new queries
        run([PY, "exploratory_answer_types.py", b, GATED])  # what the models output (hedges, templates, length)
    run([PY, "make_numbers.py"])  # paper/draft/numbers.tex: macros and outcome flags for the pre-written text
    print("\ndone: results/prereg_v2.json, prereg_v2_drop_vcr1.json, exploratory_labels.json, length_analysis.json, "
          "exploratory_label_shrink_<benchmark>.json")


if __name__ == "__main__":
    main()
