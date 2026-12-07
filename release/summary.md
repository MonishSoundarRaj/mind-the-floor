# Mind the Floor: summary tables

Generated 2026-12-07 01:39 UTC by `export_predictions.py`. 77 model x benchmark x label-set results from 17 model folders (0 partial). Runs still in progress are missing, so the tables are partial.

All scores are in percent except the mean predicted share, which is a fraction of the video (0 to 1). Means are over every query in the label set; a missing or unparsed answer scores 0. Rows marked *exploratory* are outside the pre-registered pool of ten models. The floor row predicts the whole video for every query, without looking at it. It is scored exactly like the models: ground truth is not clipped to the video, and when a query has several windows the best one counts. Floor-norm. is (mIoU - floor) / (100 - floor), so 0 means the floor and 100 means perfect.

## Reproduction check

| Model | Set | Expected mIoU | Recomputed | Result |
|---|---|---|---|---|
| TimeLens-8B | charades-timelens | 55.4 | 55.4 | pass |
| Qwen2.5-VL-7B-Instruct | charades-original | 54.7 | 54.7 | pass |
| MiMo-VL-7B-RL | charades-timelens | 38.5 | 38.5 | pass |

## charades (original labels), 3679 queries

| Model | Type | Parsed % | mIoU | Floor-norm. | R@0.3 | R@0.5 | R@0.7 | cIoU | Share | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | exploratory | 100.0 | 61.5 | 47.3 | 83.9 | 71.7 | 49.5 | 64.9 | 0.277 | complete |
| VideoChat-R1_7B@mimo-vl | exploratory | 99.2 | 58.3 | 42.8 | 81.1 | 68.8 | 44.8 | 60.6 | 0.288 | complete |
| Time-R1-7B@mimo-vl | exploratory | 100.0 | 56.9 | 41.0 | 81.2 | 66.1 | 40.4 | 58.2 | 0.323 | complete |
| VideoChat-R1_7B | pre-registered | 99.8 | 56.2 | 40.1 | 79.7 | 65.5 | 40.0 | 57.3 | 0.311 | complete |
| Time-R1-7B | pre-registered | 99.6 | 55.0 | 38.4 | 78.8 | 63.4 | 38.1 | 55.7 | 0.330 | complete |
| Qwen2.5-VL-7B-Instruct | pre-registered | 100.0 | 54.7 | 37.9 | 78.5 | 62.5 | 38.2 | 58.2 | 0.280 | complete |
| Qwen3-VL-8B-Instruct | pre-registered | 100.0 | 53.7 | 36.7 | 80.2 | 63.8 | 32.8 | 63.0 | 0.246 | complete |
| VideoChat-Flash-Qwen2-7B_res448 | pre-registered | 99.6 | 48.3 | 29.2 | 72.4 | 52.1 | 27.2 | 56.0 | 0.268 | complete |
| TimeLens-8B | pre-registered | 100.0 | 44.2 | 23.6 | 74.9 | 42.2 | 15.7 | 62.0 | 0.220 | complete |
| Qwen2.5-VL-7B-Instruct@time-r1 | exploratory | 93.7 | 42.9 | 21.8 | 63.5 | 44.8 | 23.8 | 46.4 | 0.299 | complete |
| TimeLens-7B | pre-registered | 100.0 | 42.0 | 20.6 | 69.5 | 39.5 | 14.8 | 60.4 | 0.198 | complete |
| Qwen2.5-VL-7B-Instruct@videochat-r1 | exploratory | 93.0 | 39.2 | 16.7 | 60.4 | 39.0 | 18.4 | 43.1 | 0.312 | complete |
| MiMo-VL-7B-RL | pre-registered | 98.4 | 36.9 | 13.5 | 60.0 | 34.5 | 12.6 | 47.4 | 0.243 | complete |
| InternVL3_5-8B-HF | pre-registered | 100.0 | 28.9 | 2.6 | 38.9 | 19.8 | 8.2 | 59.1 | 0.140 | complete |
| gemma-4-12B-it | exploratory | 99.3 | 28.5 | 2.1 | 42.8 | 20.0 | 6.3 | 55.3 | 0.154 | complete |
| **Whole video (content-free floor)** | floor | 100.0 | 27.0 | 0.0 | 34.4 | 0.2 | 0.0 | 18.9 | 1.000 | complete |
| llava-onevision-qwen2-7b-ov-hf | pre-registered | 96.1 | 8.6 | -25.2 | 8.5 | 2.0 | 0.9 | 26.0 | 0.114 | complete |

## charades (timelens labels), 3363 queries

| Model | Type | Parsed % | mIoU | Floor-norm. | R@0.3 | R@0.5 | R@0.7 | cIoU | Share | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| TimeLens-8B | pre-registered | 100.0 | 55.4 | 45.0 | 76.8 | 62.8 | 35.5 | 56.1 | 0.223 | complete |
| TimeLens-7B | pre-registered | 99.9 | 48.9 | 37.0 | 70.8 | 55.8 | 28.3 | 51.8 | 0.203 | complete |
| Qwen3-VL-8B-Instruct | pre-registered | 100.0 | 48.4 | 36.3 | 69.2 | 53.3 | 27.8 | 50.1 | 0.244 | complete |
| Qwen3-VL-8B-Instruct@vllm | exploratory | 100.0 | 48.0 | 35.9 | 69.0 | 50.0 | 27.1 | 49.4 | 0.244 | complete |
| Qwen3.5-9B | exploratory | 100.0 | 47.4 | 35.2 | 70.9 | 46.1 | 23.7 | 54.6 | 0.264 | complete |
| VideoChat-Flash-Qwen2-7B_res448 | pre-registered | 99.7 | 40.0 | 26.0 | 60.7 | 37.1 | 18.0 | 42.3 | 0.258 | complete |
| Qwen2.5-VL-7B-Instruct | pre-registered | 100.0 | 39.6 | 25.6 | 60.4 | 38.0 | 16.5 | 42.5 | 0.275 | complete |
| VideoChat-R1_7B | pre-registered | 99.7 | 39.3 | 25.2 | 58.1 | 34.7 | 16.1 | 43.9 | 0.318 | complete |
| MiMo-VL-7B-RL | pre-registered | 98.5 | 38.5 | 24.2 | 56.1 | 40.9 | 19.3 | 40.4 | 0.237 | complete |
| Time-R1-7B | pre-registered | 99.7 | 38.2 | 23.8 | 56.6 | 32.4 | 16.3 | 40.1 | 0.331 | complete |
| InternVL3_5-8B-HF | pre-registered | 100.0 | 33.5 | 18.0 | 50.1 | 32.3 | 15.3 | 44.9 | 0.143 | complete |
| gemma-4-12B-it | exploratory | 99.4 | 32.3 | 16.6 | 48.1 | 30.7 | 14.9 | 41.4 | 0.157 | complete |
| **Whole video (content-free floor)** | floor | 100.0 | 18.9 | 0.0 | 18.3 | 8.0 | 3.2 | 15.1 | 1.000 | complete |
| llava-onevision-qwen2-7b-ov-hf | pre-registered | 95.3 | 9.7 | -11.4 | 12.4 | 6.4 | 2.5 | 20.0 | 0.101 | complete |

## activitynet (original labels), 5196 queries

| Model | Type | Parsed % | mIoU | Floor-norm. | R@0.3 | R@0.5 | R@0.7 | cIoU | Share | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | exploratory | 100.0 | 44.5 | 17.0 | 60.0 | 43.5 | 28.6 | 54.8 | 0.291 | complete |
| Time-R1-7B | pre-registered | 99.0 | 42.1 | 13.5 | 61.0 | 41.0 | 22.7 | 51.7 | 0.270 | complete |
| Qwen3-VL-8B-Instruct | pre-registered | 99.7 | 41.3 | 12.2 | 55.9 | 39.9 | 25.4 | 53.4 | 0.272 | complete |
| VideoChat-R1_7B | pre-registered | 99.5 | 39.7 | 9.8 | 57.9 | 38.1 | 20.9 | 48.8 | 0.298 | complete |
| TimeLens-8B | pre-registered | 100.0 | 38.9 | 8.7 | 53.1 | 37.0 | 22.6 | 51.5 | 0.258 | complete |
| TimeLens-7B | pre-registered | 100.0 | 37.3 | 6.3 | 52.7 | 35.1 | 19.8 | 49.7 | 0.256 | complete |
| **Whole video (content-free floor)** | floor | 100.0 | 33.1 | 0.0 | 46.0 | 19.9 | 11.3 | 28.4 | 1.000 | complete |
| gemma-4-12B-it | exploratory | 99.7 | 29.5 | -5.4 | 40.2 | 24.7 | 13.9 | 45.0 | 0.270 | complete |
| InternVL3_5-8B-HF | pre-registered | 100.0 | 27.5 | -8.4 | 36.9 | 23.1 | 12.7 | 46.6 | 0.214 | complete |
| MiMo-VL-7B-RL | pre-registered | 93.8 | 27.0 | -9.2 | 37.6 | 23.3 | 12.6 | 40.2 | 0.225 | complete |
| Qwen2.5-VL-7B-Instruct | pre-registered | 100.0 | 26.2 | -10.3 | 33.8 | 20.5 | 11.7 | 49.1 | 0.125 | complete |
| VideoChat-Flash-Qwen2-7B_res448 | pre-registered | 99.9 | 24.9 | -12.3 | 32.1 | 19.1 | 10.9 | 44.0 | 0.182 | complete |
| llava-onevision-qwen2-7b-ov-hf | pre-registered | 95.5 | 12.4 | -31.0 | 13.0 | 7.3 | 5.0 | 32.1 | 0.172 | complete |

## activitynet (timelens labels), 4500 queries

| Model | Type | Parsed % | mIoU | Floor-norm. | R@0.3 | R@0.5 | R@0.7 | cIoU | Share | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| TimeLens-8B | pre-registered | 100.0 | 53.0 | 42.5 | 68.6 | 58.2 | 40.8 | 55.6 | 0.168 | complete |
| Qwen3.5-9B | exploratory | 100.0 | 50.8 | 39.8 | 67.1 | 53.1 | 37.3 | 54.1 | 0.173 | complete |
| Qwen3-VL-8B-Instruct | pre-registered | 99.2 | 47.0 | 35.1 | 62.2 | 51.5 | 34.7 | 49.4 | 0.166 | complete |
| TimeLens-7B | pre-registered | 100.0 | 46.4 | 34.4 | 63.2 | 51.0 | 32.8 | 50.7 | 0.162 | complete |
| Time-R1-7B | pre-registered | 98.5 | 37.5 | 23.5 | 51.8 | 35.8 | 21.9 | 40.7 | 0.197 | complete |
| MiMo-VL-7B-RL | pre-registered | 92.9 | 34.7 | 20.1 | 48.1 | 37.0 | 22.0 | 39.1 | 0.154 | complete |
| VideoChat-R1_7B | pre-registered | 98.6 | 34.5 | 19.9 | 47.9 | 33.0 | 19.3 | 37.9 | 0.204 | complete |
| gemma-4-12B-it | exploratory | 99.1 | 33.3 | 18.4 | 45.8 | 32.4 | 20.0 | 39.9 | 0.158 | complete |
| Qwen2.5-VL-7B-Instruct | pre-registered | 99.9 | 32.5 | 17.4 | 45.6 | 32.5 | 17.0 | 41.8 | 0.103 | complete |
| InternVL3_5-8B-HF | pre-registered | 100.0 | 30.2 | 14.6 | 42.4 | 28.5 | 16.2 | 39.9 | 0.130 | complete |
| VideoChat-Flash-Qwen2-7B_res448 | pre-registered | 99.8 | 25.8 | 9.2 | 36.0 | 22.4 | 12.1 | 33.8 | 0.124 | complete |
| **Whole video (content-free floor)** | floor | 100.0 | 18.3 | 0.0 | 18.0 | 13.0 | 10.8 | 16.5 | 1.000 | complete |
| llava-onevision-qwen2-7b-ov-hf | pre-registered | 90.4 | 10.6 | -9.3 | 12.3 | 8.5 | 6.4 | 18.9 | 0.124 | complete |

## qvhighlights (original labels), 1541 queries

| Model | Type | Parsed % | mIoU | Floor-norm. | R@0.3 | R@0.5 | R@0.7 | cIoU | Share | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| Time-R1-7B | pre-registered | 99.9 | 64.4 | 53.2 | 83.7 | 70.3 | 53.4 | 68.9 | 0.261 | complete |
| TimeLens-8B | pre-registered | 100.0 | 62.5 | 50.8 | 81.2 | 68.3 | 52.1 | 68.7 | 0.229 | complete |
| Qwen3.5-9B | exploratory | 100.0 | 60.7 | 48.3 | 75.3 | 62.5 | 50.4 | 68.8 | 0.256 | complete |
| Qwen3-VL-8B-Instruct | pre-registered | 100.0 | 59.3 | 46.5 | 74.1 | 62.0 | 49.3 | 65.9 | 0.246 | complete |
| VideoChat-R1_7B | pre-registered | 99.9 | 58.9 | 46.0 | 81.5 | 65.6 | 43.0 | 64.7 | 0.263 | complete |
| TimeLens-7B | pre-registered | 99.9 | 56.1 | 42.3 | 78.2 | 62.4 | 41.1 | 64.2 | 0.198 | complete |
| gemma-4-12B-it | exploratory | 99.9 | 51.4 | 36.2 | 69.0 | 52.3 | 36.0 | 61.7 | 0.254 | complete |
| InternVL3_5-8B-HF | pre-registered | 99.9 | 48.8 | 32.8 | 70.0 | 49.6 | 29.1 | 64.6 | 0.198 | complete |
| MiMo-VL-7B-RL | pre-registered | 95.4 | 42.1 | 23.9 | 59.9 | 43.2 | 25.1 | 49.3 | 0.223 | complete |
| VideoChat-Flash-Qwen2-7B_res448 | pre-registered | 100.0 | 32.8 | 11.7 | 43.5 | 28.4 | 15.8 | 48.1 | 0.192 | complete |
| Qwen2.5-VL-7B-Instruct | pre-registered | 100.0 | 29.6 | 7.5 | 33.9 | 21.3 | 13.0 | 53.7 | 0.094 | complete |
| **Whole video (content-free floor)** | floor | 100.0 | 23.9 | 0.0 | 20.0 | 9.0 | 6.1 | 21.9 | 1.000 | complete |
| llava-onevision-qwen2-7b-ov-hf | pre-registered | 99.5 | 13.4 | -13.8 | 15.1 | 8.1 | 5.4 | 26.3 | 0.148 | complete |

## qvhighlights (timelens labels), 1541 queries

| Model | Type | Parsed % | mIoU | Floor-norm. | R@0.3 | R@0.5 | R@0.7 | cIoU | Share | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| TimeLens-8B | pre-registered | 100.0 | 65.4 | 56.3 | 80.1 | 71.3 | 55.6 | 69.6 | 0.162 | complete |
| Qwen3.5-9B | exploratory | 100.0 | 62.5 | 52.5 | 76.1 | 66.1 | 51.9 | 66.9 | 0.187 | complete |
| Qwen3-VL-8B-Instruct | pre-registered | 99.8 | 59.2 | 48.5 | 74.0 | 64.5 | 49.1 | 62.4 | 0.177 | complete |
| TimeLens-7B | pre-registered | 100.0 | 56.1 | 44.5 | 74.4 | 62.8 | 42.6 | 64.0 | 0.148 | complete |
| Time-R1-7B | pre-registered | 99.7 | 54.7 | 42.7 | 72.5 | 57.2 | 41.5 | 59.4 | 0.204 | complete |
| VideoChat-R1_7B | pre-registered | 99.3 | 49.9 | 36.7 | 68.5 | 53.5 | 35.7 | 55.2 | 0.205 | complete |
| gemma-4-12B-it | exploratory | 99.3 | 47.4 | 33.5 | 62.6 | 48.8 | 35.1 | 53.8 | 0.175 | complete |
| InternVL3_5-8B-HF | pre-registered | 99.9 | 43.9 | 29.1 | 59.5 | 45.7 | 28.7 | 54.4 | 0.147 | complete |
| MiMo-VL-7B-RL | pre-registered | 96.2 | 40.6 | 24.8 | 55.3 | 41.5 | 27.6 | 45.8 | 0.162 | complete |
| Qwen2.5-VL-7B-Instruct | pre-registered | 99.9 | 33.5 | 15.9 | 43.7 | 30.7 | 16.5 | 50.2 | 0.086 | complete |
| VideoChat-Flash-Qwen2-7B_res448 | pre-registered | 100.0 | 30.4 | 12.0 | 40.3 | 27.6 | 16.7 | 40.5 | 0.146 | complete |
| **Whole video (content-free floor)** | floor | 100.0 | 20.9 | 0.0 | 20.4 | 12.7 | 9.5 | 17.4 | 1.000 | complete |
| llava-onevision-qwen2-7b-ov-hf | pre-registered | 98.7 | 10.5 | -13.1 | 11.7 | 7.7 | 5.6 | 20.5 | 0.108 | complete |
