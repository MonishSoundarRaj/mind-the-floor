"""Grounding eval for models the TimeLens harness does not run, in the harness's output format.

Follows TimeLens (arXiv 2512.14698) App. "Benchmarking Existing MLLMs":
  mimo-vl       MiMo-VL-7B-RL: same settings as Qwen2.5-VL in the harness (2 fps, min_tokens 64,
                total_tokens 14336, the harness prompt); the answer is read after </think>.
  time-r1       Time-R1-7B: its own codebase settings (prompt "r1" from src/vllm_inference/data/config.py,
                answer "a to b" inside <answer>).
  videochat-r1  VideoChat-R1_7B: its own settings (GROUND_TEMPLATE_THINK, total_pixels 3584*28*28,
                min_pixels 16*28*28, max_new_tokens 2048, parse_timestamp_output).
  internvl      InternVL3.5-8B-HF (not in TimeLens): TimeLens's GPT-4o protocol, 1 fps frames each
                preceded by "Frame at {t}s:", at most 64 frames (uniform beyond 64 s), one 448 px tile per
                frame, the harness prompt.
  videochat-flash  VideoChat-Flash-Qwen2-7B_res448: its own chat API, prompt (charades.yaml), parser (eval_tvg.py),
                512 frames, greedy. Remote code pinned to transformers 4.40.1: run it from its own venv.
  llava-ov      LLaVA-OneVision-Qwen2-7B (transformers-native): 32 uniform frames with the LLaVA-Video time
                instruction, the harness prompt.
Video for the Qwen2.5-VL-based styles goes through qwen_vl_utils exactly as in the harness.
Queries are batched (left padding) to keep thinking models affordable; --batch 1 matches the harness.

Run from the TimeLens repo root (for DATASET_DICT), one process per GPU:
  python eval_adapter.py --style time-r1 --model_path Boshenxx/Time-R1-7B --dataset charades-timelens \
      --pred_path logs/paired/Time-R1-7B_<stamp>/charades-timelens --chunk 4 --index 0
Or with --annos <json list of {video_path, query, duration, span}> instead of --dataset (smoke tests).
Writes <pred_path>_<index>.jsonl lines {"<video>>>><query>>>><span>": {timestamps, answers, duration}}.
"""

import argparse, copy, json, math, os, re, sys

GROUNDER_PROMPT = (
    "Please find the visual event described by the sentence '{}', determining its starting and ending times. "
    "The format should be: 'The event happens in <start time> - <end time> seconds'."
)
TIME_R1_PROMPT = (
    'To accurately pinpoint the event "{}" in the video, determine the precise time period of the event.\n\n'
    "Output your thought process within the <think> </think> tags, including analysis with either specific time "
    "ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.\n\n"
    'Then, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to '
    'end time" within the <answer> </answer> tags. For example: "12.54 to 17.83".'
)
VIDEOCHAT_R1_PROMPT = (
    'To accurately pinpoint the event "{}" in the video, determine the precise time period of the event.\n\n'
    "Output your thought process within the <think> </think> tags, including analysis with either specific "
    "timestamps (xx.xx) or time ranges (xx.xx to xx.xx) in <timestep> </timestep> tags.\n\n"
    'Then, provide the start and end times (in seconds, precise to two decimal places) in the format "start time to '
    'end time" within the <answer> </answer> tags. For example: "12.54 to 17.83".'
)

# VideoChat-Flash's own Charades grounding prompt (lmms-eval_videochat tasks/temporal_grounding/charades.yaml)
VCFLASH_PROMPT = (
    "Please find the visual event described by a sentence in the video, determining its starting and ending times. "
    "The format should be: 'The event happens in the start time - end time'. For example, The event 'person turn a light "
    "on' happens in the 24.3 - 30.4 seonds. Now I will give you the textual sentence: {}. Please return its start time "
    "and end time."
)

# EXPLORATORY prompt test (2026-12-05): a dataset named "...-tight" or "...-full" (gpu_kit/make_identical_sets.py) adds
# one sentence to the model's own prompt; every other dataset gets the prompt unchanged. The harness gets the same
# sentences from patch_timelens.py. Question: is a model's moment-length habit promptable or fixed in its weights?
PROMPT_VARIANTS = {
    "tight": " Give the tightest interval that contains only the action itself.",
    "full": " Give the full interval, including any preparation before the action and any aftermath after it.",
}


def prompt_variant(dataset):
    """The extra prompt sentence for a "-tight" / "-full" dataset name, else ""."""
    return next((s for k, s in PROMPT_VARIANTS.items() if str(dataset or "").endswith("-" + k)), "")


# EXPLORATORY blind-video control (2026-12-06, gpu_kit/make_blind_sets.py): for a dataset named "...-black" every
# decoded frame is replaced by a black one; for "...-shuffled" the frames are permuted in time (fixed seed per video).
# Frame count, size, timestamps and prompt stay the same. Every other dataset is untouched (blind_mode returns "").
def blind_mode(dataset):
    d = str(dataset or "")
    return "black" if d.endswith("-black") else "shuffled" if d.endswith("-shuffled") else ""


def blind_frames(x, mode, seed):
    """One clip's frames: a list of PIL images, or a torch tensor / NumPy array with time on axis 0 (a tuple whose
    first element is one of those keeps its other elements)."""
    import random
    import numpy as np
    if isinstance(x, tuple):
        return (blind_frames(x[0], mode, seed),) + x[1:]
    n = len(x) if isinstance(x, list) else x.shape[0]
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    if isinstance(x, list):
        if mode == "black":
            from PIL import Image
            return [Image.new(im.mode, im.size) for im in x]
        return [x[i] for i in idx]
    if type(x).__module__.startswith("torch"):
        import torch
        return torch.zeros_like(x) if mode == "black" else x[torch.tensor(idx)]
    return np.zeros_like(x) if mode == "black" else x[np.array(idx)]


def blind_pre(pre, style, mode, seed):
    """Apply the condition to the decoded inputs main() prefetches for one query."""
    if style in ("internvl", "llava-ov", "videochat-flash"):  # (frames, times) or VideoChat-Flash's (frames, msg)
        return (blind_frames(pre[0], mode, seed),) + tuple(pre[1:])
    images, videos, kw = pre  # qwen_vision: (images, one video tensor per query, video kwargs)
    return images, [blind_frames(v, mode, seed) for v in videos], kw


STYLES = {
    #                  prompt               min_px         total_px          max_new  parser
    "mimo-vl":         (GROUNDER_PROMPT,     64 * 28 * 28,  14336 * 28 * 28,  2048,    "after_think"),
    "time-r1":         (TIME_R1_PROMPT,      64 * 28 * 28,  14336 * 28 * 28,  2048,    "answer_to"),
    "videochat-r1":    (VIDEOCHAT_R1_PROMPT, 16 * 28 * 28,  3584 * 28 * 28,   2048,    "answer_to"),
    "internvl":        (GROUNDER_PROMPT,     None,          None,             512,     "after_think"),
    "videochat-flash": (VCFLASH_PROMPT,      None,          None,             1024,    "vcflash"),
    "llava-ov":        (GROUNDER_PROMPT,     None,          None,             512,     "after_think"),
}


def extract_time(paragraph):
    """Verbatim from TimeLens timelens/utils.py (BSD-3-Clause, (c) 2025 Jun Zhang), so adapter models are
    parsed exactly like harness models, quirks included (e.g. "2.5s - 3.5s" -> (2, 3))."""
    paragraph = paragraph.lower()
    timestamps = []
    time_regex = re.compile(r"\b(\d{1,2}:\d{2}:\d{2}(?:\.\d+)?|\d{1,2}:\d{2}(?:\.\d+)?)\b")
    time_matches = re.findall(time_regex, paragraph)
    time_matches = time_matches[: len(time_matches) // 2 * 2]
    if time_matches:
        time_matches_converted = []
        for t in time_matches:
            parts = t.split(":")
            if len(parts) == 3:
                h, m = map(int, parts[:2])
                time_in_sec = h * 3600 + m * 60 + float(parts[2])
            elif len(parts) == 2:
                time_in_sec = int(parts[0]) * 60 + float(parts[1])
            time_matches_converted.append(float(time_in_sec))
        timestamps = [(time_matches_converted[i], time_matches_converted[i + 1])
                      for i in range(0, len(time_matches_converted), 2)]
    if len(timestamps) == 0:
        for time_pattern in [r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)", r"(\d+\.?\d*)\s+to\s+(\d+\.?\d*)"]:
            time_matches = re.findall(time_pattern, paragraph)
            if time_matches:
                timestamps = [(float(start), float(end)) for start, end in time_matches]
                break
    if len(timestamps) == 0:
        time_matches = re.findall(re.compile(r"\b(\d+\.\d+|\d+)\b"), paragraph)
        time_matches = time_matches[: len(time_matches) // 2 * 2]
        timestamps = [(float(time_matches[i]), float(time_matches[i + 1])) for i in range(0, len(time_matches), 2)]
    return [list(t) for t in timestamps]


def extract_time_vcflash(paragraph):
    """Verbatim from VideoChat-Flash lmms-eval_videochat/lmms_eval/tasks/temporal_grounding/eval_tvg.py."""
    prompt = 'A specific example is : 20.8 - 30.0 seconds'.lower()
    paragraph = paragraph.lower().replace(prompt, '').replace("to", '-')
    sentences = re.split(r'[!?\n]', paragraph)
    keywords = ["starts", "ends", "happens in", "start time", "end time", "start", "end", "happen"]
    candidates = [s for s in sentences if any(k in s for k in keywords)]
    timestamps = []
    for time_pattern in [r"(\d+\.*\d*)\s*-\s*(\d+\.*\d*)"]:
        time_matches = re.findall(time_pattern, paragraph)
        if time_matches:
            timestamps = [[float(start), float(end)] for start, end in time_matches]
    if len(sentences) == 0:
        return []
    if len(timestamps) == 0:
        times = []
        time_regex = re.compile(r'\b(\d+\.\d+\b|\b\d+)\b')
        for sentence in candidates:
            time = re.findall(time_regex, sentence)
            if time:
                times.append(float(time[0]))
        times = times[:len(times) // 2 * 2]
        timestamps = [(times[i], times[i + 1]) for i in range(0, len(times), 2)]
    if len(timestamps) == 0:
        times = []
        time_regex = re.compile(r'\b((\d{1,2}:\d{2}:\d{2}))\b')
        for sentence in candidates:
            time = re.findall(time_regex, sentence)
            if not time:
                continue
            t = time[0]
            if t.count(':') == 2:
                h, m, s = map(int, t.split(':'))
                times.append(h * 3600 + m * 60 + s)
            elif t.count(':') == 1:
                m, s = map(int, t.split(':'))
                times.append(m * 60 + s)
        times = times[:len(times) // 2 * 2]
        timestamps = [(times[i], times[i + 1]) for i in range(0, len(times), 2)]
    results = [[s, e] if e > s else [e, s] for s, e in timestamps]
    return results[:1]


def parse(answer, how):
    if how == "vcflash":
        return extract_time_vcflash(answer)
    if how == "answer_to":
        # Time-R1 / VideoChat-R1: "a to b" inside the last <answer>; else anywhere (VideoChat-R1 parse_timestamp_output)
        inside = re.findall(r"<answer>(.*?)</answer>", answer, re.S)
        for text in ([inside[-1]] if inside else []) + [answer]:
            m = re.findall(r"(\d+\.?\d*) (?:to|and) (\d+\.?\d*)", text)
            if m:
                return [[float(m[-1][0]), float(m[-1][1])]]
        return []
    text = answer.split("</think>")[-1]
    return extract_time(text)


def load_annos(args):
    if args.annos:
        annos = json.load(open(args.annos))
    else:
        from timelens.dataset.timelens_data import DATASET_DICT
        annos = DATASET_DICT[args.dataset].load_annos(split=args.split)
    annos.sort(key=lambda x: x["duration"], reverse=True)  # as the harness: long videos first, balanced chunks
    return annos[args.index :: args.chunk]


def qwen_msgs(batch, prompt, min_px, total_px, fps):
    return [[{"role": "user", "content": [
        {"type": "video", "video": a["video_path"], "min_pixels": min_px, "total_pixels": total_px, "fps": fps},
        {"type": "text", "text": prompt.format(a["query"])}]}] for a in batch]


def qwen_vision(batch, prompt, min_px, total_px, fps):
    from qwen_vl_utils import process_vision_info
    return process_vision_info(qwen_msgs(batch, prompt, min_px, total_px, fps), return_video_kwargs=True)


def qwen_batch(model, processor, batch, prompt, min_px, total_px, fps, max_new, profile=False, pre=None):
    import time
    import torch
    t0 = time.time()
    msgs = qwen_msgs(batch, prompt, min_px, total_px, fps)
    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    images, videos, video_kwargs = pre or qwen_vision(batch, prompt, min_px, total_px, fps)
    t1 = time.time()
    inputs = processor(text=texts, images=images, videos=videos, padding=True, return_tensors="pt", **video_kwargs)
    inputs = inputs.to(model.device)
    t2 = time.time()
    with torch.inference_mode():
        # use_cache=True: Time-R1 and VideoChat-R1 ship use_cache=false from RL training, which re-runs the whole
        # 13k-token prompt for every new token (~150 s/query on an L40S). Same outputs, as in their vLLM evals.
        out = model.generate(**inputs, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=max_new,
                             use_cache=True)
    if profile:  # the pilot's thinking models took ~140 s/query for ~60 visible tokens: find where the time goes
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        new = out[:, inputs.input_ids.shape[1]:]
        n_new = [int((row != processor.tokenizer.pad_token_id).sum()) for row in new]
        print(f"PROFILE decode {t1 - t0:.1f}s | preprocess {t2 - t1:.1f}s | generate {time.time() - t2:.1f}s | "
              f"input tokens {inputs.input_ids.shape[1]} | new tokens {n_new} of max {max_new} | "
              f"last ids {new[0, -4:].tolist()}", flush=True)
    return processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)


def frames_at(video_path, duration, max_frames=64):
    """1 fps (frame centres), or max_frames uniform for longer videos; returns PIL images and times (s)."""
    import av
    from PIL import Image
    n = min(max(1, int(math.floor(duration))), max_frames)
    times = [(i + 0.5) * duration / n for i in range(n)]
    out, want = [], list(times)
    with av.open(video_path) as c:
        s = c.streams.video[0]
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base) if fr.pts is not None else 0.0
            while want and t >= want[0]:
                out.append(fr.to_image())
                want.pop(0)
            if not want:
                break
    last = out[-1] if out else Image.new("RGB", (448, 448))
    out += [last] * (n - len(out))
    return out, times


def frames_uniform(video_path, duration, n=32):
    """n frames at uniform times (segment centres); returns PIL images and times (s)."""
    import av
    from PIL import Image
    times = [(i + 0.5) * duration / n for i in range(n)]
    out, want = [], list(times)
    with av.open(video_path) as c:
        s = c.streams.video[0]
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base) if fr.pts is not None else 0.0
            while want and t >= want[0]:
                out.append(fr.to_image())
                want.pop(0)
            if not want:
                break
    last = out[-1] if out else Image.new("RGB", (384, 384))
    return out + [last] * (n - len(out)), times


def llava_ov_one(model, processor, a, prompt, max_new, pre=None):
    """LLaVA-OneVision (transformers-native): 32 uniform frames with the LLaVA-Video time instruction."""
    import numpy as np
    import torch
    frames, times = pre or frames_uniform(a["video_path"], a["duration"])
    instr = (f"The video lasts for {a['duration']:.2f} seconds, and {len(frames)} frames are uniformly sampled from it. "
             f"These frames are located at {', '.join(f'{t:.2f}s' for t in times)}.Please answer the following questions "
             "related to this video.\n")
    conv = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": instr + prompt.format(a["query"])}]}]
    text = processor.apply_chat_template(conv, add_generation_prompt=True)
    video = np.stack([np.asarray(f.convert("RGB")) for f in frames])
    inputs = processor(text=[text], videos=[video], return_tensors="pt").to(model.device, model.dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new, use_cache=True)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def videochat_flash_frames(model, video_path):
    """The load_video call chat() makes (its original, saved at load time), so main() can decode it ahead."""
    return sys.modules[type(model).__module__]._load_video(video_path, max_num_frames=512,
                                                            media_dict={"video_read_type": "decord"})


def videochat_flash_one(model, tokenizer, a, prompt, max_new, pre=None):
    """VideoChat-Flash's own chat API, as in its lmms-eval wrapper: up to 512 frames, greedy, decord reader."""
    pre = pre or videochat_flash_frames(model, a["video_path"])
    sys.modules[type(model).__module__].load_video = lambda *_, **__: pre  # chat() reads frames via this name
    return model.chat(video_path=a["video_path"], tokenizer=tokenizer, user_prompt=prompt.format(a["query"]),
                      return_history=False, max_num_frames=512, media_dict={"video_read_type": "decord"},
                      generation_config={"max_new_tokens": max_new, "do_sample": False})


def internvl_one(model, processor, a, prompt, max_new, pre=None):
    import torch
    frames, times = pre or frames_at(a["video_path"], a["duration"])
    content = []
    for t in times:
        content += [{"type": "text", "text": f"Frame at {t:.1f}s:"}, {"type": "image"}]
    content.append({"type": "text", "text": prompt.format(a["query"])})
    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=frames, crop_to_patches=False, return_tensors="pt").to(model.device, torch.bfloat16)
    with torch.inference_mode():
        out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new, use_cache=True)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", required=True, choices=sorted(STYLES))
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dataset")
    ap.add_argument("--annos")
    ap.add_argument("--split", default="test")
    ap.add_argument("--pred_path", required=True)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--total_tokens", type=int, help="override the style's video budget (debug/smoke tests only)")
    ap.add_argument("--profile", type=int, default=0, help="print time split and token counts for the first N batches")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--attn", default="flash_attention_2")
    args = ap.parse_args()

    import torch
    prompt, min_px, total_px, max_new, how = STYLES[args.style]
    prompt += prompt_variant(args.dataset)  # "" for every pre-registered dataset
    if args.total_tokens:
        total_px = args.total_tokens * 28 * 28
        min_px = min(min_px, total_px)
    dtype = torch.bfloat16 if args.device != "cpu" else torch.float32
    if args.style == "videochat-flash":  # remote code; needs its own venv (transformers 4.40.1, see setup.sh)
        from transformers import AutoModel, AutoTokenizer
        processor = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        # fp16 from the start: an fp32 load peaks at ~30 GB of host RAM, all a g6e.xlarge has
        model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True, torch_dtype=torch.float16).to(args.device).eval()
        mod = sys.modules[type(model).__module__]
        mod._load_video = mod.load_video
    else:
        from transformers import AutoModelForImageTextToText, AutoProcessor
        model = AutoModelForImageTextToText.from_pretrained(args.model_path, dtype=dtype, attn_implementation=args.attn,
                                                            device_map=args.device).eval()
        processor = AutoProcessor.from_pretrained(args.model_path, padding_side="left")
    one = {"internvl": internvl_one, "llava-ov": llava_ov_one, "videochat-flash": videochat_flash_one}.get(args.style)

    annos = load_annos(args)
    out_path = f"{args.pred_path}_{args.index}.jsonl"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            done.update(json.loads(line))
    todo = [a for a in annos if f"{os.path.basename(a['video_path'])}>>>{a['query']}>>>{span0(a)}" not in done]
    print(f"{args.style} {args.model_path} | {len(annos)} queries, {len(todo)} to do -> {out_path}", flush=True)

    step = 1 if one else args.batch
    prep = {"internvl": lambda b: frames_at(b[0]["video_path"], b[0]["duration"]),
            "llava-ov": lambda b: frames_uniform(b[0]["video_path"], b[0]["duration"]),
            "videochat-flash": lambda b: videochat_flash_frames(model, b[0]["video_path"]),
            }.get(args.style, lambda b: qwen_vision(b, prompt, min_px, total_px, args.fps))
    mode = blind_mode(args.dataset)
    if mode:  # exploratory blind-video control: same decoded frames, then blacked out or shuffled
        import zlib
        decode = prep
        prep = lambda b: blind_pre(decode(b), args.style, mode, zlib.crc32(os.path.basename(b[0]["video_path"]).encode()))
        print(f"BLIND-VIDEO CONTROL: {mode} frames (exploratory)", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    with open(out_path, "a") as f:
        for n, (batch, pre) in enumerate(prefetched(todo, step, prep, ThreadPoolExecutor(3))):
            i = n * step
            if one:
                answers = [one(model, processor, batch[0], prompt, max_new, pre=pre)]
            else:
                answers = qwen_batch(model, processor, batch, prompt, min_px, total_px, args.fps, max_new,
                                     profile=i // step < args.profile, pre=pre)
            for a, ans in zip(batch, answers):
                ts = parse(ans, how) or [[a["duration"] + 10, a["duration"] + 20]]  # harness fallback for no answer
                key = f"{os.path.basename(a['video_path'])}>>>{a['query']}>>>{span0(a)}"
                f.write(json.dumps({key: {"timestamps": ts, "answers": ans, "duration": a["duration"]}}) + "\n")
            f.flush()
            if i % (50 * step) == 0:
                print(f"[{i + len(batch)}/{len(todo)}] {answers[-1][-160:]!r} -> {ts}", flush=True)


def prefetched(todo, step, prep, pool):
    """Yield (batch, prep(batch)) in order, with prep run on pool threads ahead of the GPU: a 4-vCPU host otherwise
    idles the GPU while one core decodes (ActivityNet: ~18 s/query). Each video is decoded once for all its queries
    (sorted by duration, so they are adjacent) and every query gets its own copy. Same deterministic decode functions
    and arguments, so the inputs are identical."""
    futs = {}
    key = lambda j: tuple((a["video_path"], a["duration"]) for a in todo[j:j + step])
    for i in range(0, len(todo), step):
        nxt, j = [], i
        while j < len(todo) and len(nxt) < 3:  # this video and the next two
            k = key(j)
            if k not in nxt:
                nxt.append(k)
                if k not in futs:
                    futs[k] = pool.submit(prep, todo[j:j + step])
            j += step
        for k in [k for k in futs if k not in nxt]:
            del futs[k]
        yield todo[i:i + step], copy.deepcopy(futs[key(i)].result())


def span0(a):
    s = a["span"]
    return s[0] if isinstance(s[0], (list, tuple)) else s


if __name__ == "__main__":
    main()
