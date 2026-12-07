"""Exploratory extension: 2026 open video LLMs on the pre-registered queries (NOT part of the pre-registered pool).

Protocol, fixed before any output is scored (2026-12-04):
  - Queries, prompt and parser are those of the pre-registered adapter models: TimeLens's grounding prompt
    (GROUNDER_PROMPT), greedy decoding, max 512 new tokens, TimeLens's extract_time on the text after </think>.
    Thinking is switched off where the chat template allows it (enable_thinking=False).
  - qwen-native (Qwen3.5 / 3.6 / 3.8 / 4, which use Qwen3-VL's video processor): exactly the TimeLens harness's
    settings for Qwen3-VL-8B in the pre-registered run: qwen-vl-utils' process_vision_info at 2 fps, min_pixels
    64*32*32, total_pixels 14336*32*32, image_patch_size 16, with the video metadata (timestamps); served with vLLM
    as in the Qwen3-VL README (pre-sampled frames + mm_processor_kwargs from qwen-vl-utils).
  - frames (Gemma 4 and other models without timestamp-aware video input): TimeLens's GPT-4o protocol, used for
    InternVL3.5 in the pre-registered run: 1 fps frame centres, at most 64 frames (uniform beyond 64 s), each preceded
    by "Frame at {t}s:". Served with vLLM.
  - molmo-native (Molmo3, which takes no interleaved image/text): its own video loader (up to 2 fps, 128 evenly spaced
    frames for longer videos, with timestamps), Transformers remote code as Ai2 documents it, batch 1, .venv-molmo.
Output: the same jsonl format as eval_adapter.py ({"<video>>>><query>>>><span>": {timestamps, answers, duration}}),
written as it goes, so a rerun resumes. Run from the TimeLens root with .venv-new.
"""

import argparse, importlib.util, json, os, sys, time
os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")  # torchvision 0.29 has no read_video; same frame indices
from concurrent.futures import ThreadPoolExecutor

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
from eval_adapter import GROUNDER_PROMPT, extract_time, frames_at, span0  # light imports only; frozen for the prereg

QWEN3_MIN_PIXELS, QWEN3_TOTAL_PIXELS = 64 * 32 * 32, 14336 * 32 * 32  # harness: min_tokens 64, total_tokens 14336


def load_annos(dataset, chunk=1, index=0, limit=0):
    """The harness's own loader (timelens/dataset/timelens_data.py imports only json/os/re), loaded by path so this
    venv need not import the timelens package."""
    spec = importlib.util.spec_from_file_location("tld", "timelens/dataset/timelens_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    annos = mod.DATASET_DICT[dataset].load_annos(split="test")
    annos.sort(key=lambda x: x["duration"], reverse=True)  # as the harness: long videos first; same video adjacent
    annos = annos[index::chunk]
    return annos[:limit] if limit else annos


def key_of(a):
    return f"{os.path.basename(a['video_path'])}>>>{a['query']}>>>{span0(a)}"


def qwen_messages(a):
    return [{"role": "user", "content": [
        {"type": "video", "video": a["video_path"], "min_pixels": QWEN3_MIN_PIXELS, "total_pixels": QWEN3_TOTAL_PIXELS,
         "fps": 2},
        {"type": "text", "text": GROUNDER_PROMPT.format(a["query"])}]}]


def qwen_prep(batch, processor):
    """vLLM inputs for a batch, as the harness prepares Qwen3-VL inputs; each video is decoded once per batch."""
    from qwen_vl_utils import process_vision_info
    cache, out = {}, []
    for a in batch:
        msgs = qwen_messages(a)
        if a["video_path"] not in cache:
            _, videos, video_kwargs = process_vision_info(msgs, image_patch_size=16, return_video_kwargs=True,
                                                          return_video_metadata=True)
            cache[a["video_path"]] = (videos, video_kwargs)
        videos, video_kwargs = cache[a["video_path"]]
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        out.append({"prompt": prompt, "multi_modal_data": {"video": videos}, "mm_processor_kwargs": video_kwargs})
    return out


def frames_prep(batch, processor=None):
    convs = []
    for a in batch:
        frames, times = frames_at(a["video_path"], a["duration"])
        content = []
        for img, t in zip(frames, times):
            content += [{"type": "text", "text": f"Frame at {t:.1f}s:"}, {"type": "image_pil", "image_pil": img}]
        content.append({"type": "text", "text": GROUNDER_PROMPT.format(a["query"])})
        convs.append([{"role": "user", "content": content}])
    return convs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", required=True, choices=["qwen-native", "frames", "molmo-native"])
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pred_path", required=True)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first N queries only (smoke tests)")
    ap.add_argument("--step", type=int, default=16, help="queries per vLLM call (bounds host memory)")
    ap.add_argument("--max_model_len", type=int, default=65536)
    ap.add_argument("--quantization", default=None)
    args = ap.parse_args()
    if args.style == "molmo-native":
        return run_molmo(args)

    from vllm import LLM, SamplingParams
    kw = dict(model=args.model_path, max_model_len=args.max_model_len, gpu_memory_utilization=0.90, seed=0,
              enable_prefix_caching=True)
    if args.quantization:
        kw["quantization"] = args.quantization
    processor = None
    if args.style == "qwen-native":
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(args.model_path)
        kw.update(limit_mm_per_prompt={"video": 1, "image": 0})
        prep, run = qwen_prep, lambda llm, x, sp: llm.generate(x, sp, use_tqdm=False)
    else:
        kw.update(limit_mm_per_prompt={"image": 64, "video": 0})
        prep = frames_prep
        run = lambda llm, x, sp: llm.chat(x, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    llm = LLM(**kw)
    sp = SamplingParams(temperature=0.0, max_tokens=512)

    annos = load_annos(args.dataset, args.chunk, args.index, args.limit)
    out_path = f"{args.pred_path}_{args.index}.jsonl"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            done.update(json.loads(line))
    todo = [a for a in annos if key_of(a) not in done]
    print(f"{args.style} {args.model_path} | {len(annos)} queries, {len(todo)} to do -> {out_path}", flush=True)

    batches = [todo[i:i + args.step] for i in range(0, len(todo), args.step)]
    pool = ThreadPoolExecutor(2)  # decode the next batches on CPU threads while the GPU runs this one
    futs = [pool.submit(prep, b, processor) for b in batches[:2]]
    errors, t0, n = 0, time.time(), 0
    with open(out_path, "a") as f:
        for j, batch in enumerate(batches):
            if j + 2 < len(batches):
                futs.append(pool.submit(prep, batches[j + 2], processor))
            try:
                inputs = futs[j].result()
                answers = [o.outputs[0].text for o in run(llm, inputs, sp)]
            except Exception as e:  # one bad video must not stop the job: retry one by one, record failures
                print(f"BATCH ERROR {type(e).__name__}: {str(e)[:600]}", flush=True)
                answers = []
                for a in batch:
                    try:
                        answers.append(run(llm, prep([a], processor), sp)[0].outputs[0].text)
                    except Exception as e1:
                        errors += 1
                        answers.append("")
                        print(f"ERROR {type(e1).__name__}: {str(e1)[:600]}", flush=True)
            futs[j] = None  # free the decoded frames
            for a, ans in zip(batch, answers):
                ts = extract_time(ans.split("</think>")[-1]) or [[a["duration"] + 10, a["duration"] + 20]]  # harness fallback
                f.write(json.dumps({key_of(a): {"timestamps": ts, "answers": ans, "duration": a["duration"]}}) + "\n")
            f.flush()
            n += len(batch)
            print(f"[{n}/{len(todo)}] {(time.time() - t0) / n:.2f} s/query, errors {errors} | {answers[-1][-120:]!r}",
                  flush=True)


def run_molmo(args):
    """Molmo3 through its remote code, as in its model card: processor.load_video, then the chat template on the video
    and the grounding prompt; greedy; the text answer is parsed like every other model's."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model_path, trust_remote_code=True,
                                                        dtype=torch.bfloat16).cuda().eval()
    annos = load_annos(args.dataset, args.chunk, args.index, args.limit)
    out_path = f"{args.pred_path}_{args.index}.jsonl"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            done.update(json.loads(line))
    todo = [a for a in annos if key_of(a) not in done]
    print(f"molmo-native {args.model_path} | {len(annos)} queries, {len(todo)} to do -> {out_path}", flush=True)
    errors, t0, cache = 0, time.time(), (None, None)
    with open(out_path, "a") as f:
        for n, a in enumerate(todo, 1):
            try:
                if cache[0] != a["video_path"]:  # same-video queries are adjacent: decode each video once
                    cache = (a["video_path"], processor.load_video(a["video_path"]))
                msgs = [{"role": "user", "content": [{"type": "video"},
                                                     {"type": "text", "text": GROUNDER_PROMPT.format(a["query"])}]}]
                inputs = processor.apply_chat_template(msgs, videos=[cache[1]], tokenize=True).to("cuda")
                with torch.inference_mode():
                    out = model.generate(**inputs, max_new_tokens=512, do_sample=False, return_dict_in_generate=True)
                ans = processor.tokenizer.decode(out.sequences[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            except Exception as e:
                errors += 1
                ans = ""
                print(f"ERROR {type(e).__name__}: {str(e)[:600]}", flush=True)
            ts = extract_time(ans.split("</think>")[-1]) or [[a["duration"] + 10, a["duration"] + 20]]  # harness fallback
            f.write(json.dumps({key_of(a): {"timestamps": ts, "answers": ans, "duration": a["duration"]}}) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] {(time.time() - t0) / n:.2f} s/query, errors {errors} | {ans[-120:]!r}", flush=True)


if __name__ == "__main__":
    main()
