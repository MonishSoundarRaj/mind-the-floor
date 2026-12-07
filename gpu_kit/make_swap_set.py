"""EXPLORATORY protocol swaps on ActivityNet Captions (added 2026-12-06 at the user's request, after the Charades swaps;
exploratory_protocol_swaps.py). Do the RL protocols inflate the RL gain on a second benchmark?

The swap runs (the base model under each RL model's protocol, each RL model under the harness protocol) are run on a
fixed random sample of the ActivityNet original-label questions and compared, question by question, with the existing
full runs under each model's own protocol. Videos are drawn at random (seed 0) and every question of a drawn video is
kept, until at least 1,000 questions; durations, spans and query text are the original-label file's, unchanged.

Writes gpu_kit/data/activitynet-swap.json (TimeLens's JSON format). Usage: .venv/bin/python gpu_kit/make_swap_set.py
"""

import json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
N, SEED = 1000, 0


def main():
    O = json.load(open(os.path.join(HERE, "data", "activitynet-original.json")))
    vids = sorted(O)
    random.Random(SEED).shuffle(vids)
    out, n = {}, 0
    for v in vids:
        if n >= N:
            break
        out[v] = O[v]
        n += len(O[v]["queries"])
    p = os.path.join(HERE, "data", "activitynet-swap.json")
    json.dump(out, open(p, "w"))
    print(f"wrote {p}: {len(out)} videos, {n} questions")


if __name__ == "__main__":
    main()
