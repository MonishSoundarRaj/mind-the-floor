# Mind the Floor: How Much of a Temporal Video Benchmark Needs No Video?

Monish Soundar Raj

**[Paper (arXiv:2612.11940)](https://arxiv.org/abs/2612.11940)** | **[Project page](https://monishsoundarraj.github.io/mind-the-floor/)** |
**[Predictions on Hugging Face](https://huggingface.co/datasets/MonishSoundarRaj1/mind-the-floor-predictions)** | **[Leaderboard and in-browser scorer](https://huggingface.co/spaces/MonishSoundarRaj1/mind-the-floor)** |
**[floorcheck on PyPI](https://pypi.org/project/floorcheck/)**

![A guess that never looks at the video sets a high floor](docs/teaser.png)

Temporal video benchmarks are meant to reward models that watch the video. To a large degree, they reward two
statistics of the annotations instead: how long the annotated moments last, and how evenly event boundaries are
spaced. This repository measures how much, reproduces every analysis in the paper, and provides floorcheck, a tool that
reports the content-free floor next to any score.

## Findings

- **A guess that never sees the video sets a high floor.** Returning the whole video, a fixed window or a regular grid
  of boundaries earns 79% of the best published score on the median of nine main grounding benchmarks (47% across all
  15 with a published comparison). On ActivityNet Captions, predicting the whole video scores 34.6 mIoU, above 11 of
  the 12 video LLMs in Number-It's comparison table; the twelfth is fine-tuned on ActivityNet. On Kinetics-GEBD, nine
  evenly spaced boundaries tie a strong supervised detector on Avg F1.
- **It holds in our own runs.** On ActivityNet Captions, three of eight open video LLMs score below predicting the
  whole video. In an exploratory control on 300 questions, two frontier models are only 3 to 4 points above it,
  although shuffling their frames costs them 12 to 19 points, so they do use the video.
- **The labels decide which models rank first (pre-registered).** Scored against the original labels and the TimeLens
  re-annotation of the same videos, open video LLMs rank partly differently (Kendall's tau_b 0.50 for 8 models on
  ActivityNet Captions, 0.16 for 10 on Charades-STA). On ActivityNet, the confirmatory benchmark, removing predicted
  length adds little (0.57): the re-annotation reorders models, and the reordering is not a length artifact. On
  Charades-STA, length accounts for most of the difference (0.16 to 0.82).
- **The protocol carries part of the gain.** Under one harness, Time-R1 and VideoChat-R1 gain 2 to 8 mIoU over their
  base model on Charades-STA and ActivityNet; under their own protocols, 12 to 17.

<p align="center"><img src="docs/floor_share.png" width="520" alt="How much of each benchmark needs no video: the no-video floor as a share of the best published score"></p>

## What to report

1. The content-free floor of every benchmark next to its scores. floorcheck computes it from the annotation file alone.
2. For temporal grounding, floor-normalised and length-calibrated mIoU, and the ratio of predicted to true moment length.
3. For event boundaries, the strict floor-normalised F1, and which evaluation code (seconds or frames) produced each
   number, including numbers copied from other papers.
4. For models trained on a benchmark's own annotation style, a second label convention or the length-calibrated
   score, so a gain in localisation can be told apart from a learned length prior.
5. A model next to its base under the same protocol, saying which.

## floorcheck

```bash
pip install floorcheck
floorcheck grounding --help      # content-free floors, blind-solvable split, headroom above the floor
floorcheck boundaries --help     # GEBD scoring with no-video floors and a human reference
```

`floorcheck score` reports, next to the official mIoU and R@k: the content-free floor, floor-normalised mIoU,
length-calibrated mIoU (one length factor per model, fitted on held-out videos), cIoU and the predicted-to-true length
ratio, with video-bootstrap intervals. See `scorer/README.md`.

## Reproducing the paper

| What | Where |
|---|---|
| Content-free floors, grounding (23 benchmarks with the GEBD rows) | `blind_vtg*.py`, `floor_rule.py`, `hard_subsets.py` |
| Content-free floors and metrics, GEBD | `audit_*.py`, `rescore*.py`, `tapos_baselines.py` |
| Pre-registered test (original vs TimeLens labels) | `prereg_v2_analysis.py` |
| Exploratory analyses (identical-text questions, length-free variants, length calibration, label shrink) | `exploratory_labels.py`, `length_analysis.py`, `exploratory_label_shrink.py` |
| Exploratory controls (shuffled and blacked-out frames, distractor padding, frontier models on Amazon Bedrock, protocol swaps, where the guess wins) | `exploratory_blind_control.py`, `exploratory_padding.py`, `exploratory_frontier.py`, `exploratory_frontier_summary.py`, `exploratory_protocol_swaps.py`, `exploratory_padding_clock.py`, `exploratory_kept_replaced.py`, `exploratory_answer_types.py` |
| Everything above from finished runs, scoring only complete benchmarks | `make_results.py` |
| Model runs (TimeLens harness, per-model adapters, 2026 models through vLLM) | `gpu_kit/` |
| Figures and the appendix pool table | `paper/figs_main.py`, `paper/fig_floor_share.py`, `paper/figs_floor_wins_variants.py`, `paper/fig1_panels.py`, `paper/make_pool_table.py`, `paper/make_padding_table.py`, `paper/fig_gallery.py` (needs local copies of the benchmark videos) |

Per-query predictions of every model are on Hugging Face ([MonishSoundarRaj1/mind-the-floor-predictions](https://huggingface.co/datasets/MonishSoundarRaj1/mind-the-floor-predictions)). Videos and labels are not
redistributed: get them from TimeLens-Bench and the original benchmark releases (`gpu_kit/setup.sh`,
`gpu_kit/make_paired_sets.py`).

From the released predictions to the paper's numbers, without a GPU:

```bash
pip install -r requirements.txt
# official labels, under their own licences: TimeLens-Bench (charades/activitynet/qvhighlights-timelens.json),
# Charades-STA test, ActivityNet Captions val_2.json, QVHighlights highlight_val_release.jsonl
python release/rebuild_runs.py --table predictions.parquet --controls controls.parquet --timelens-dir <dir> \
    --charades-sta <file> --anet-val2 <file> --qvh-val <file>   # the six label sets and every run file
python make_results.py --no-sync             # every pre-registered and exploratory result, then paper/draft/numbers.tex
```

Tested before release on all three benchmarks (2026-12-06): the rebuilt label sets equal ours, and all 25 result files
and `paper/draft/numbers.tex` come out byte for byte the same.

## Pre-registration

`paper/PREREGISTRATION_v2.md` was locked before any ActivityNet or QVHighlights output was scored; the dated addendum
records the only change (the unparsed-answer rule, fixed before scoring). Verify both:

```bash
shasum -a 256 paper/PREREGISTRATION_v2.md paper/PREREGISTRATION_v2_ADDENDUM_2026-12-04.md   # compare with the .sha256 files
ots verify paper/PREREGISTRATION_v2.md.ots                                                   # Bitcoin-anchored timestamp
```

## Licence and citation

Code: MIT (`LICENSE`). Our predictions and scores: CC BY 4.0. Videos and labels keep their own licences (see the
dataset card). If you use the code, the predictions or floorcheck, please cite:

```bibtex
@misc{soundarraj2026mindthefloor,
  title         = {Mind the Floor: How Much of a Temporal Video Benchmark Needs No Video?},
  author        = {Soundar Raj, Monish},
  year          = {2026},
  eprint        = {2612.11940},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2612.11940},
  url           = {https://arxiv.org/abs/2612.11940}
}
```

The entry generated from the DOI lists the author as "Raj, Monish Soundar"; the surname is "Soundar Raj", as above.
