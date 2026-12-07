# floorcheck

One command that scores a video LLM's temporal grounding predictions and puts the usual numbers next to two
things they hide: the score you get without watching the video (the content-free floor), and how much of the score
comes from where the model looked versus how long it said the moment lasts.

CPU only, NumPy only, a few seconds per benchmark.

## Quick start

```bash
pip install ./scorer            # gives the `floorcheck` command (Python >= 3.9, NumPy)

floorcheck score --pred logs/MyModel/charades-timelens.jsonl \
                 --gt   charades-timelens.json \
                 --train charades-sta-train.json \
                 --bootstrap 1000 --json results.json
```

Example output (Qwen2.5-VL-7B on original Charades-STA labels, with the Charades-STA train split):

```
3679 queries in 1313 videos; 3679 predicted, 0 missing; parsed 100.0%  [100.0, 100.0]
95% intervals: 1000 bootstrap resamples of videos

Official score (first predicted span, best ground-truth window, unparsed = 0)
  mIoU                           54.7  [53.4, 55.9]
  R@0.3                          78.5  [76.7, 80.2]
  R@0.5                          62.5  [60.3, 64.5]
  R@0.7                          38.2  [36.2, 40.2]
Where the model looked vs how long it said the moment lasts
  cIoU (length-free diagnostic)  58.2  [56.8, 59.5]
  centre score                   88.6  [88.0, 89.2]
  length error |log ratio|       0.29  [0.28, 0.31]   predicted share 0.280 vs ground truth 0.276
  length-calibrated mIoU         56.0  [54.7, 57.2]   factors x1.19 / x1.23 (2 folds by video)
Content-free floor (annotations only, no video)
  floor-normalised mIoU         0.347  [0.325, 0.367]   floor: fixed window [0.00, 0.46] 30.6
  floor                                             mIoU  R@0.3  R@0.5  R@0.7   cIoU
  whole video [0, D]                                27.0   34.4    0.2    0.0   18.9
  fixed window [0.00, 0.46] (train)                 30.6   49.3   27.6   11.6   28.0
  text kNN (train)                                  28.1   41.5   26.5   11.1   29.0
  constant centre 0.17, cIoU only (hindsight)          -      -      -      -   29.1
```

Add `--latex` for a row to paste into your results table (the readable table then goes to stderr):

```
% floorcheck: cite "Mind the Floor" (arXiv, 2026)
% model & mIoU & R@0.5 & floor-normalised mIoU (floor: fixed window [0.00, 0.46] 30.6) & cIoU & length-calibrated mIoU   [...]
Qwen2.5-VL-7B-Instruct & 54.7 & 62.5 & 0.347 & 58.2 & 56.0 \\
```

Options: `--train` fits the fixed-window floor on a training split and adds the text kNN floor; `--bootstrap N`
adds 95% intervals; `--json OUT` writes everything (`-` for stdout); `--name` sets the model name in the LaTeX row;
`--pred-format` overrides format detection. `--pred` takes several files (for example the harness's per-GPU
chunks), which are merged.

## Input formats (detected automatically)

**Predictions**
- **TimeLens harness** JSONL, one object per line:
  `{"<video file>>>><query>>>><span>": {"timestamps": [[s, e], ...], "answers": "...", "duration": D}}`.
  lmms-eval's combined submission JSON (`{"<video>>>><query>>>><span>": "<answer text>"}`) also works.
- **Generic rows**, a JSON list or JSONL: `{"video": "3MSZA.mp4", "query": "...", "pred": [s, e]}` or, with the
  raw model output, `{"video": ..., "query": ..., "answer": "The event happens in 24.3 - 30.4 seconds."}`.
  Text answers are parsed with TimeLens's `extract_time` after dropping anything before the last `</think>`.
- **lmms-eval logged samples** (`--log_samples`, file `<date>_samples_<task>.jsonl`) for the temporal grounding
  tasks that key their per-sample result by `<video>>>><query>>>><span>`: `timelens_charades`,
  `timelens_activitynet`, `timelens_qvhighlights` and `temporal_grounding_charades`. floorcheck re-parses the
  logged answers with TimeLens's parser and applies the unparsed rule below, so its mIoU can differ slightly from
  the number lmms-eval prints (its Charades-STA task uses a different parser).

**Ground truth and training split**
- **TimeLens-Bench annotation JSON**: `{video_id: {"duration": D, "spans": [[s, e], ...], "queries": [...],
  "all_windows": optional}}`.
- **Generic rows**: `{"video": ..., "query": ..., "duration": D, "span": [s, e]}` (or `"spans": [[s, e], ...]`
  when several windows are correct; the best match counts).

Predictions and labels are matched on the video id (file name without a video extension) and the query
(whitespace collapsed, trailing full stop removed). floorcheck warns when many queries have no prediction, or when
the span stored with a prediction differs from `--gt`: both usually mean the predictions were made on another label
version (for example Charades-STA original vs TimeLens-refined labels).

## What each number means

- **Unparsed.** A prediction with no span, zero or negative length, or a start at or after the video end (the
  TimeLens harness writes [D+10, D+20] when it finds no answer). It scores 0 on every metric and lowers the parse
  rate.
- **mIoU, R@0.3/0.5/0.7.** The official score: temporal IoU of the first predicted span with the best-matching
  ground-truth window, the prediction not clipped to the video; R@t is the share of queries with IoU >= t.
- **cIoU (length-free).** A window of the ground-truth length placed at the predicted centre, clipped to the video,
  scored by IoU. It asks only "did the model look in the right place?"; it needs the true length, so it is a
  diagnostic, not a leaderboard score.
- **Centre score.** 1 - |predicted centre - true centre| / video length, averaged: where the model looked, on a
  0-100 scale.
- **Length error.** Mean |log(predicted length / true length)| over parsed predictions (0 = right length; 0.69 =
  off by a factor of 2), shown with the mean predicted and true moment share of the video.
- **Content-free floors.** Scores from annotations alone, never a video frame: the whole video [0, D]; one fixed
  window at the same relative position in every video (fitted on `--train`, otherwise on the test labels in
  hindsight, which makes it an upper bound); with `--train`, a text kNN that predicts from the 50 most similar
  training queries; and, for cIoU, the best constant relative centre (hindsight).
- **Floor-normalised mIoU.** (mIoU - floor) / (100 - floor): the share of the headroom above the floor that the
  model captures, 0 = no better than ignoring the video, 1 = perfect. The floor is the best one fitted without test
  labels (the whole video, or with `--train` also the fitted window and text kNN); the output says which.
- **Length-calibrated mIoU.** Each predicted centre is kept and its length multiplied by one factor, fitted to
  maximise mIoU on half of the videos and scored on the other half (two folds split by md5 of the video id), with
  windows clipped to the video. It needs no true lengths at test time; a big gain over mIoU and fitted factors far
  from 1 mean the model's length convention, not its localisation, costs it score.
- **Intervals.** `--bootstrap N` resamples videos (all queries of a video together) and reports 95% percentile
  intervals for every number; floors keep their fitted windows, and the length factors are refitted in each
  resample.

## What to put in a paper's table

1. **mIoU and R@0.5** as usual, so the row stays comparable to prior work, and say which label version you used.
2. **The floor once per benchmark**, as its own row ("content-free floor"): the whole-video score, or the best
   train-fitted floor if you have a training split. A model close to the floor is not using the video much.
3. **Floor-normalised mIoU**, to compare across benchmarks whose floors differ.
4. **cIoU and length-calibrated mIoU**, when you compare models trained on different annotation conventions or claim
   gains in localisation: a ranking that changes under cIoU or calibration is about predicted lengths.
5. The **parse rate** if it is below about 99%, and the evaluation protocol (prompt, frames, fps, parser).

`--latex` prints items 1, 3 and 4 as one row, with the floor in the comment line above it.

## Python

```python
from floorcheck.score import score, format_table
res = score(["preds.jsonl"], "charades-timelens.json", train_path=None, bootstrap=1000)
print(res["metrics"]["mIoU"], res["metrics"]["cIoU"], res["floor_used"])
```

## Other subcommands

**`floorcheck grounding`**: blind floors, the floor predicted from annotation statistics, and the blind-proof
subset of a TimeLens-format set.

```bash
floorcheck grounding --test charades-timelens.json --train charades-sta-train.json --hard-out hard.json
```

The text kNN floor uses scikit-learn's TF-IDF when it is installed (`pip install "./scorer[sklearn]"`) and an
equivalent NumPy implementation otherwise; on Charades-STA both give identical floors.

**`floorcheck boundaries`**: scoring for Generic Event Boundary Detection that reports the official metrics next to
what a method adds over a baseline that never looks at the video (in Python: `from floorcheck import boundaries`).

```bash
floorcheck boundaries --gt k400_mr345_val_min_change_duration0.3.pkl --pred submission.pkl --bootstrap 200
```

Add `--json OUT` (or `--json -` for stdout) for the full report; without `--pred` it prints the no-video floor only.

`--pred` is a pickle of `{video_id: [boundary times in seconds]}`, the official challenge submission format. `--gt`
is the official mr345 ground-truth pickle.

What it reports:

- **Official F1@0.05 and Avg F1 (0.05 to 0.5).** These use the official rule:
  each video is scored against its best-matching rater.
- **Rater-mean F1@0.05.** The same matching, but averaged over raters instead of
  taking the best.
- **F1@0.02.**
- **Normalized strict score.** At Rel.Dis 0.01, 0.02 and 0.03, the score is
  `(F1 - floor) / (human - floor)`.
  - **Human:** one rater per clip is held out and scored against the rest. Every
    method is scored against those same remaining raters.
  - **Floor:** the best no-video baseline for that tolerance, chosen on the
    Kinetics-GEBD train split: 12 evenly spaced boundaries per clip at these
    tolerances.
  - **Reading it:** 0 means no better than ignoring the video, 1 means as good as
    a human annotator.
  - **Confidence interval:** a 95% interval over videos is reported with `--bootstrap`.

Why strict tolerances: at Rel.Dis 0.05 a no-video baseline scores 0.737
F1@0.05. At Rel.Dis 0.10, a grid of one boundary every 1.5 s matches or beats
published supervised methods. Methods separate from the no-video floor only at
tolerances of 0.03 and below.

## Tests

```bash
python -m pytest scorer/tests          # or: python scorer/tests/test_score.py; python scorer/tests/test_reproduction.py
```

`test_score.py` checks the definitions on tiny synthetic cases. `test_reproduction.py` re-scores the paper's
prediction files and checks the paper's numbers (it is skipped when the repository's data are absent).

## Licence note

`floorcheck/_timelens_parse.py` contains `extract_time` copied from TimeLens (`timelens/utils.py`,
BSD-3-Clause, (c) 2025 Jun Zhang); its licence notice is kept in that file.

If you use floorcheck, please cite "Mind the Floor" (arXiv, 2026).
