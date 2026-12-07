"""EXPLORATORY blind-video control (added 2026-12-06 at the user's request, after the ActivityNet result; HANDOFF 16g).
Do the models use the video? The same questions are run with every frame black and with the frames shuffled in time
(same frame count, size and timestamps; eval_adapter.py and the harness patch in patch_timelens.py pick the condition
from the dataset name's suffix, -black or -shuffled), and compared with each model's existing original-label run.

Writes, in TimeLens's JSON format, from the ORIGINAL labels (the same durations and query text the original-label runs
used, so the only difference is the frames):
  <b>-blind.json       300 questions, at most one per video, videos drawn at random (seed 0), for charades and
                       activitynet;
  charades-blindsmoke.json   6 of the Charades ones, for a smoke test of every input path.
Usage: .venv/bin/python gpu_kit/make_blind_sets.py
"""

import json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
N, SEED = 300, 0


def pick(b):
    O = json.load(open(os.path.join(HERE, "data", f"{b}-original.json")))
    rng = random.Random(SEED)
    vids = sorted(O)
    rng.shuffle(vids)
    out = {}
    for v in vids[:N]:
        i = rng.randrange(len(O[v]["queries"]))
        out[v] = {"duration": O[v]["duration"], "spans": [O[v]["spans"][i]], "queries": [O[v]["queries"][i]]}
    return out


if __name__ == "__main__":
    for b in ("charades", "activitynet"):
        s = pick(b)
        json.dump(s, open(os.path.join(HERE, "data", f"{b}-blind.json"), "w"))
        print(f"{b}: {len(s)} questions in {len(s)} videos -> gpu_kit/data/{b}-blind.json")
        if b == "charades":
            smoke = dict(list(s.items())[:6])
            json.dump(smoke, open(os.path.join(HERE, "data", "charades-blindsmoke.json"), "w"))
            print("charades smoke: 6 questions -> gpu_kit/data/charades-blindsmoke.json")
