# Datasheet: Mind the Floor predictions

This datasheet follows "Datasheets for Datasets" (Gebru et al., 2021). It describes the per-query predictions and
scores released with the paper "Mind the Floor: Content-Free Baselines in Temporal Video Benchmarks".

> **Draft status (remove before release).** Open decisions:
> 1. The licence for our predictions and scores: CC BY 4.0 (decided 2026-12-05). Code: MIT.
> 2. Whether to ship query text. The default build leaves it out: queries are annotation text, and the Charades
>    licence does not allow redistribution (see "Distribution"). `export_predictions.py --with-query-text` adds it.
> 3. Author names, contact address and citation, once the paper is public.
> 4. Some runs are still in progress, so the counts below describe a partial snapshot.

## Motivation

**Why was the dataset created?**
To make the paper's evaluation auditable. Temporal grounding benchmarks are often scored without a content-free
reference, and two label sets for the same videos can rank models differently. This release gives every model's answer
to every query, under both label sets, so others can check our numbers, rescore with other metrics, and study how
label conventions change rankings.

**Who created it?**
The authors of the paper. Names will be added at publication.

**Who funded it?**
To be added by the authors. Inference ran on rented cloud GPUs.

## Composition

**What does an instance represent?**
One row is one model's answer to one query of one benchmark under one label set.

**What benchmarks and label sets are covered?**
Three benchmarks, each under two label sets on the same videos:

| Benchmark | Videos | Original labels (queries) | TimeLens labels (queries) |
|---|---|---|---|
| Charades-STA (test) | 1,313 | 3,679 | 3,363 |
| ActivityNet Captions (val_2) | 1,455 | 5,196 | 4,500 |
| QVHighlights (val) | 1,511 | 1,541 | 1,541 |

- *Original labels:* the benchmark's own annotations, restricted to the videos in TimeLens-Bench.
- *TimeLens labels:* the TimeLens-Bench re-annotation of the same videos (Zhang et al., CVPR 2026).

**Which models?**
Ten pre-registered models from five vision and language families, fixed in the analysis plan before any output was
scored: Qwen2.5-VL-7B-Instruct, Time-R1-7B, VideoChat-R1-7B, MiMo-VL-7B-RL, TimeLens-7B (Qwen2.5-VL family);
Qwen3-VL-8B-Instruct, TimeLens-8B (Qwen3-VL); VideoChat-Flash-Qwen2-7B-res448 (UMT + Qwen2); InternVL3.5-8B
(InternViT + Qwen3); LLaVA-OneVision-7B (SigLIP + Qwen2).

Exploratory runs, added later and marked `pre_registered = false`:
- newer open models (Qwen3.5, Qwen3.6, Qwen3.8, Gemma 4, Molmo3) under a fixed common protocol;
- protocol checks: a model run under another model's protocol (folder names `<model>@<protocol>`), and one engine
  check (`Qwen3-VL-8B-Instruct@vllm`, the same model through the vLLM path used for the newer models).

**How many instances are there?**
A full run of the ten pre-registered models gives 10 x 19,820 = 198,200 rows, plus the exploratory rows. The current
snapshot is smaller because runs are still in progress. `predictions/manifest.json` lists every source file with its
line count and SHA-256, and `summary.json` lists every model, benchmark and label set with its status.

**What does each row contain?**

| Column | Meaning |
|---|---|
| model | Run name (the output folder name; `@` marks a protocol or engine check) |
| hf_model_id | Hugging Face model id |
| family | Vision and language backbone family |
| protocol | Protocol name and a one-line description (prompt, frames, parser) |
| pre_registered | True for the ten models fixed in the analysis plan |
| benchmark | charades, activitynet or qvhighlights |
| label_set | original or timelens |
| video_id | Video id in the source dataset (Charades id, ActivityNet id, QVHighlights clip id) |
| query | Query text, as in the label file (empty when exported with `--no-query-text`) |
| query_key | First 16 hex digits of SHA-1 of the normalised query; joins with the official files |
| duration | Video duration in seconds, from the label file, used for scoring |
| raw_answer | The model's raw text output |
| pred_start, pred_end | The first [start, end] pair returned by the model's answer parser, in seconds |
| parsed | Whether the answer counts (see "Preprocessing") |
| iou | Temporal IoU with the ground truth (best window if several); 0 when not parsed |
| ciou | Length-free IoU (see "Preprocessing"); 0 when not parsed |

**Is any information missing?**
- Ground-truth windows are not included, for licence reasons. `join_labels.py` adds them from the official files and
  checks that it reproduces every IoU and cIoU.
- If a model wrote no line for a query, the row has an empty `raw_answer` and scores 0. In the current snapshot every
  query of every finished run has a line.
- Videos are not included.

**Are there recommended splits?**
No. All label sets are evaluation sets. Do not train on them (see "Uses").

**Are there errors or noise?**
- Each model's own parser is used as released, quirks included. For example, the TimeLens parser reads "2.5s - 3.5s"
  as (2, 3).
- Some models write malformed answers (for example MiMo-VL's "<0.1> - <3.1>"). These are kept as returned.
- Original Charades-STA windows sometimes end after the video duration in the label file (547 of 3,679 queries). We
  score them as given, without clipping, as the paper does.

**Does the dataset contain personal or sensitive data?**
We collected no personal data. The table holds model outputs about third-party videos. Charades videos show paid
crowd workers acting in their own homes. ActivityNet and QVHighlights videos come from YouTube. Model answers describe
actions and appearance in general terms ("a person opens the door") and may repeat the query text. They contain no
names.

## Collection process

**How was the data produced?**
Each model answered each query once, with greedy decoding, on one NVIDIA L40S 48 GB GPU per job, in December 2026.
- The four TimeLens and Qwen models ran in the TimeLens evaluation harness.
- The other pre-registered models ran through adapters that follow the TimeLens paper's appendix on benchmarking
  existing models, or each model's own released settings (the `protocol` column names which).
- The exploratory models ran with vLLM or their own loaders, under a protocol fixed before any of their output was
  scored.
- Videos were the TimeLens-Bench video files, so both label sets used the same inputs.

**Was there a pre-registration?**
Yes. The analysis plan, including the model list, the exclusion rule and the metrics, was fixed and timestamped
before any output was scored. It is released with the paper. Exploratory runs are labelled as such.

**Were people involved?**
No new annotation was collected. No ethics review was needed because no human subjects data was gathered.

## Preprocessing and scoring

- **Prediction:** the first [start, end] pair returned by the model's parser.
- **Unparsed:** a missing answer, a span with end at or before start, or a span starting at or after the end of the
  video. Unparsed answers score 0. (The harness writes [D+10, D+20] when it finds no answer, which this rule catches.)
- **IoU:** intersection over union of the predicted and true windows. When a query has several true windows
  (QVHighlights original labels), the best one counts.
- **cIoU (length-free):** a window of the true length is placed at the predicted centre, clipped to the video, and
  scored by IoU. It keeps where the model looked and drops how long it said the moment lasts.
- **Means:** over every query in the label set; queries without an answer count as 0.
- **Mean predicted share:** mean of (end - start) / duration over parsed answers.
- **Whole-video floor:** predicting [0, duration] for every query, scored the same way.
- **Floor-normalised mIoU:** (mIoU - floor) / (100 - floor). 0 is the floor and 100 is perfect.
- **Matching:** answers are matched to label queries on video id and query text, after collapsing white space and
  removing a trailing full stop.
- **Repeated runs:** when a run exists more than once, the largest output file is kept. Smoke tests (first N queries
  only) and progress files are left out.
- **Removed from the raw files:** the ground-truth span that the evaluation code stores inside each answer's key.

The raw answers are kept verbatim. Scores are recomputed from the raw files by `export_predictions.py`, which also
checks three published numbers (TimeLens-8B on Charades with TimeLens labels: 55.4 mIoU; Qwen2.5-VL-7B on Charades with
original labels: 54.7; MiMo-VL-7B on Charades with TimeLens labels: 38.5).

## Uses

**Intended uses**
- Checking the paper's numbers and analyses.
- Rescoring with other metrics, for example other IoU thresholds or length-aware scores.
- Studying parsing failures, predicted moment lengths, and how label conventions change rankings.
- Comparing new baselines against the same models and the same floor.

**Uses to avoid**
- **Training or tuning models on these answers.** They are answers to benchmark test queries; using them for training
  leaks the test sets.
- Reading the scores as general model rankings. Each score depends on the protocol (prompt, frames, parser) listed
  in the `protocol` column.
- Commercial use. The source annotations carry non-commercial terms.

**Known limitations**
- One run per model, with greedy decoding; no sampling variance.
- Protocols differ between models by design (each model's own released settings where they exist).
- Partial tables until all runs finish.

## Distribution

**How will it be distributed?**
As a Hugging Face dataset with a leaderboard Space, and with the code in the paper's repository. Nothing has been
published yet.

**Licence of our contribution**
The predictions, scores and code are ours: predictions and scores under CC BY 4.0, code under MIT (decided
2026-12-05). Model licences (checked 2026-12-05 on each Hugging Face card): Apache-2.0 for Qwen2.5-VL, Qwen3-VL,
Qwen3.5, Gemma 4, InternVL3.5, LLaVA-OneVision, VideoChat-Flash, VideoChat-R1, Time-R1 and Molmo3; MIT for MiMo-VL;
TimeLens-7B/8B link to the TimeLens repository licence (BSD-3 style plus academic-use terms). None of these licences
claims the model's outputs; the TimeLens rows are research outputs of models under academic-use terms, which this card
states.

**Licences of the source annotations (checked 2026-12-04)**

| Source | What we found | In this release |
|---|---|---|
| Charades (videos and annotations), AI2 | "License for Non-Commercial Use" (2016), shipped with the dataset: academic, non-profit or government research use. It "does not grant the right to modify and publicly release the data in any form" and "does not grant the right to distribute the data to a third party in any form". | No ground truth, no videos |
| Charades-STA (Gao et al., ICCV 2017) | Sentence-level time spans built on Charades, distributed from the TALL repository. No licence file and no terms stated. Charades terms apply to the underlying data. | No ground truth |
| ActivityNet Captions (Krishna et al., ICCV 2017) | No licence or terms on the dataset page or in the annotation archive's readme. The evaluation code repository is MIT, which covers code only. | No ground truth |
| QVHighlights (Lei et al., NeurIPS 2021) | Annotations under CC BY-NC-SA 4.0 (`data/LICENSE` in the moment_detr repository); code under MIT. Redistribution is allowed, but shipping them would make the whole table non-commercial and share-alike. | No ground truth |
| TimeLens-Bench (Zhang et al., CVPR 2026) | The Hugging Face card says `license: other`, name `bsd-3-clause`, linking to the TimeLens repository licence. That licence is BSD-3 style plus two added terms: academic use only, with no commercial or production use, and "not intended for use within the European Union". The labels are also derived from the three datasets above. | No ground truth |
| Videos (Charades, YouTube) | Third-party content. | Not included |

Ground truth can be added locally with `join_labels.py` from the official files.

**Query text.** Queries are part of the annotations too, so the default build leaves them out and keeps `query_key`
for joining with the official files; `--with-query-text` adds them for local use. Where a model's raw answer repeats
the query, the default build replaces that text with `<query>`.

## Maintenance

**Who maintains it?**
The paper's authors. Contact details will be added at publication. Please report problems as issues on the code
repository.

**How is it updated?**
Rerun the export from the project root as runs finish:

```
.venv/bin/python release/export_predictions.py --crosscheck
```

It rescans the run folders, rewrites `predictions/`, `summary.json`, `summary.md` and `space/summary.json`, prints
the reproduction check, and with `--crosscheck` compares every per-query score with the paper's analysis code. Each
release will carry a date, and `predictions/manifest.json` records the SHA-256 of every source file.

**Will older versions stay available?**
Yes, through the dataset repository's version history.

**Can others contribute?**
New runs under the same protocols are welcome. They should come with the raw output files so the scores can be
recomputed with the same code.
