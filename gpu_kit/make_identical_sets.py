"""EXPLORATORY prompt test (added 2026-12-05, HANDOFF section 18): the 870 Charades-STA questions whose normalised text
is identical under the original (O) and TimeLens (C) labels, in TimeLens's JSON format, written twice:
charades-identical-tight.json and charades-identical-full.json. The content is the same; the name selects the extra
prompt sentence (eval_adapter.PROMPT_VARIANTS, and the harness patch in patch_timelens.py). Spans are the original
labels and do not affect inference; scoring joins on (video, query) against both label files.
Usage: .venv/bin/python gpu_kit/make_identical_sets.py
"""

import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from headline_full import nq  # the same query normalisation as exploratory_labels.py

O = json.load(open(os.path.join(HERE, "data", "charades-original.json")))
C = json.load(open(os.path.join(os.path.dirname(HERE), "data", "vtg", "timelens", "charades-timelens.json")))
stem = lambda v: os.path.splitext(v)[0]
c_keys = {(stem(v), nq(q)) for v, it in C.items() for q in it["queries"]}
out, n = {}, 0
for v, it in O.items():
    keep = [(q, s) for q, s in zip(it["queries"], it["spans"]) if (stem(v), nq(q)) in c_keys]
    if keep:
        out[v] = {"duration": it["duration"], "spans": [s for _, s in keep], "queries": [q for q, _ in keep]}
        n += len(keep)
for variant in ("tight", "full"):
    json.dump(out, open(os.path.join(HERE, "data", f"charades-identical-{variant}.json"), "w"))
print(f"{n} queries in {len(out)} videos -> gpu_kit/data/charades-identical-{{tight,full}}.json")
