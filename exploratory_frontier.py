"""EXPLORATORY frontier-model check (user request 2026-12-06; HANDOFF 16i): a proprietary model on the same 300 + 300
original-label questions as the blind and padding controls, through Amazon Bedrock (OpenAI GPT-6.2, account
agreements accepted 2026-12-06).

The model takes images, not video, so it gets 32 frames at segment centres (gpu_kit/make_frontier_frames.py, <=512 px),
each preceded by its time, after one line giving the video's length (the labelled duration, as the open models get),
and then the TimeLens harness's grounding question, word for word. Answers are parsed with the harness's own parser
(floorcheck._timelens_parse.extract_time); no answer gets the harness fallback [D+10, D+20] (unparsed). With --video, a
model that takes video gets the file itself and only the harness question (Amazon Nova Pro; TwelveLabs Pegasus 1.5,
whose 360 px minimum needs the smaller clips upscaled, see HANDOFF 16i). Greedy where the
model allows it. Output in the harness format under results/frontier/<model>/<b>-blind.jsonl (outside results/aws,
so no pre-registered analysis reads it), one line per question with the token usage; resumable.
Usage: python exploratory_frontier.py --model <bedrock id> [--condition normal|shuffled] [--limit N] [--bench charades activitynet]
       [--frames data/tmp/frontier/frames] [--price-in 8 --price-out 32]   (USD per million tokens, for the estimate)
"""

import argparse, concurrent.futures as cf, json, os, random, sys, threading, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scorer"))
from floorcheck._timelens_parse import extract_time  # noqa: E402  the harness parser, verbatim

PROMPT = ("Please find the visual event described by the sentence '{}', determining its starting and ending times. "
          "The format should be: 'The event happens in <start time> - <end time> seconds'.")


def request(frames_dir, d, query, shuffled=False):
    """shuffled: the frames go in a permuted order (fixed per video, as the GPU blind control seeds it) while the time
    labels stay in order, so the model sees real frames under the wrong times."""
    times = json.load(open(os.path.join(frames_dir, "times.json")))
    order = list(range(len(times)))
    if shuffled:
        random.Random(zlib.crc32((os.path.basename(frames_dir) + ".mp4").encode())).shuffle(order)
    content = [{"text": f"The video lasts for {d:.1f} seconds. {len(times)} frames are uniformly sampled from it; "
                        f"each is preceded by its time in seconds."}]
    for k, t in enumerate(times):
        content.append({"text": f"Frame at {t:.1f}s:"})
        img = os.path.join(frames_dir, f"{order[k]:02d}.jpg")
        content.append({"image": {"format": "jpeg", "source": {"bytes": open(img, "rb").read()}}})
    content.append({"text": PROMPT.format(query)})
    return [{"role": "user", "content": content}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", nargs="+", default=["charades", "activitynet"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--videos", nargs="*", help="only these target videos (smoke test)")
    ap.add_argument("--condition", choices=["normal", "shuffled"], default="normal")
    ap.add_argument("--video", help="native video instead of frames: folder with <b>/<video>__padnone.mp4 (the re-encoded "
                    "target alone from make_padded_sets.py, <=480 px, under Bedrock's 25 MB inline limit); harness prompt only")
    ap.add_argument("--frames", default=os.path.join(HERE, "data/tmp/frontier/frames"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--price-in", type=float, default=0.0)
    ap.add_argument("--price-out", type=float, default=0.0)
    a = ap.parse_args()
    import boto3
    from botocore.config import Config
    client = boto3.Session(profile_name="mindthefloor", region_name="us-east-1").client(
        "bedrock-runtime", config=Config(read_timeout=300, retries={"max_attempts": 8, "mode": "adaptive"}))
    short = a.model.split(".", 1)[-1].replace(":", "_")
    tot = {"in": 0, "out": 0, "n": 0}
    lock = threading.Lock()
    for b in a.bench:
        qs = json.load(open(os.path.join(HERE, f"gpu_kit/data/{b}-blind.json")))
        items = [(v, float(x["duration"]), q, s) for v, x in sorted(qs.items()) for q, s in zip(x["queries"], x["spans"])]
        if a.videos:
            items = [it for it in items if it[0] in a.videos]
        if a.limit:
            items = items[:a.limit]
        tag = "@smoke" if a.videos else ("@" + str(a.limit) if a.limit else "")
        cond = "-shuffled" if a.condition == "shuffled" else ""
        out = os.path.join(HERE, "results/frontier", short, f"{b}-blind{cond}{tag}.jsonl")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        done = set()
        if os.path.exists(out):
            for line in open(out):
                done.update(json.loads(line))
        key = lambda v, q, s: f"{v}.mp4>>>{q}>>>{s}"
        todo = [it for it in items if key(it[0], it[2], it[3]) not in done]
        print(f"{b}: {len(items)} questions, {len(todo)} to do -> {out}", flush=True)
        cfg = {"maxTokens": a.max_tokens, "temperature": 0.0}

        def send(msgs):
            if "pegasus" in a.model:  # TwelveLabs Pegasus: its own request body (video + prompt), not Converse
                vb, prompt = msgs[0]["content"][0]["video"]["source"]["bytes"], msgs[0]["content"][1]["text"]
                body = {"inputPrompt": prompt, "mediaSource": {"base64String": __import__("base64").b64encode(vb).decode()},
                        "temperature": 0}
                out = json.loads(client.invoke_model(modelId=a.model, body=json.dumps(body))["body"].read())
                return {"output": {"message": {"content": [{"text": out.get("message", "")}]}},
                        "usage": {"inputTokens": out.get("input_tokens"), "outputTokens": out.get("output_tokens")},
                        "stopReason": out.get("stopReason")}
            return client.converse(modelId=a.model, messages=msgs, inferenceConfig=cfg)

        def call(msgs):
            for wait in (0, 30, 60, 120, 240, 300, 300, 300, 300, 300):  # the account's tokens-per-minute quota
                time.sleep(wait)
                try:
                    return send(msgs)
                except (client.exceptions.ThrottlingException, client.exceptions.ModelTimeoutException,
                        client.exceptions.ServiceUnavailableException, client.exceptions.InternalServerException,
                        client.exceptions.ModelNotReadyException):
                    continue  # transient on AWS's side: wait and retry
            raise RuntimeError("still throttled after ~35 min")

        def ask(it):
            v, d, q, s = it
            if a.video:
                vb = open(os.path.join(a.video, b, f"{v}__padnone.mp4"), "rb").read()
                msgs = [{"role": "user", "content": [{"video": {"format": "mp4", "source": {"bytes": vb}}},
                                                     {"text": PROMPT.format(q)}]}]
            else:
                msgs = request(os.path.join(a.frames, b, v), d, q, shuffled=a.condition == "shuffled")
            try:
                r = call(msgs)
            except client.exceptions.ValidationException as e:
                if "temperature" not in str(e):  # an input the model rejects: recorded, counted as unparsed, reported
                    return {key(v, q, s): {"timestamps": [], "answers": f"INPUT REJECTED: {str(e)[:200]}", "duration": d,
                                           "usage": {"in": 0, "out": 0}, "stop": "rejected"}}
                cfg.pop("temperature", None)  # some reasoning models fix the temperature themselves
                r = call(msgs)
            text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
            ts = extract_time(text) or [[d + 10, d + 20]]
            u = r.get("usage", {})
            return {key(v, q, s): {"timestamps": ts, "answers": text, "duration": d,
                                   "usage": {"in": u.get("inputTokens"), "out": u.get("outputTokens")},
                                   "stop": r.get("stopReason")}}

        with open(out, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
            for n, row in enumerate(ex.map(ask, todo), 1):
                with lock:
                    f.write(json.dumps(row) + "\n"); f.flush()
                    u = next(iter(row.values()))["usage"]
                    tot["in"] += u["in"] or 0; tot["out"] += u["out"] or 0; tot["n"] += 1
                if n % 25 == 0 or n == len(todo):
                    cost = (tot["in"] * a.price_in + tot["out"] * a.price_out) / 1e6
                    print(f"  {n}/{len(todo)}  tokens in {tot['in']:,} out {tot['out']:,}  ~${cost:.2f}", flush=True)
    if tot["n"]:
        per = (tot["in"] * a.price_in + tot["out"] * a.price_out) / 1e6 / tot["n"]
        print(f"done: {tot['n']} calls, {tot['in'] / tot['n']:.0f} input and {tot['out'] / tot['n']:.0f} output tokens per "
              f"question, ~${per:.4f} per question at the given prices")


if __name__ == "__main__":
    main()
