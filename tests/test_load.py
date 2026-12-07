"""Unit test for the pre-registered loader's parse rule (python3 tests/test_load.py)."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prereg_v2_analysis import load

L = {("v1", "a"): {"d": 30.0, "wins": [(5.0, 10.0)]}, ("v1", "b"): {"d": 30.0, "wins": [(5.0, 10.0)]},
     ("v1", "c"): {"d": 30.0, "wins": [(5.0, 10.0)]}, ("v1", "d"): {"d": 30.0, "wins": [(5.0, 10.0)]}}
rows = {"v1.mp4>>>a>>>[5, 10]": {"timestamps": [[5.0, 10.0]]},     # exact: parsed, IoU 1
        "v1.mp4>>>b>>>[5, 10]": {"timestamps": [[40.0, 50.0]]},    # harness no-answer fallback [D+10, D+20]
        "v1.mp4>>>c>>>[5, 10]": {"timestamps": [[7.0, 7.0]]},      # zero length
        "v1.mp4>>>d>>>[5, 10]": {"timestamps": []}}                # nothing
with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
    for k, v in rows.items():
        f.write(json.dumps({k: v}) + "\n")
out = load(f.name, L)
assert out[("v1", "a")][0] == 1.0 and out[("v1", "a")][1] == 1.0
for q in "bcd":
    i, c, share = out[("v1", q)]
    assert i == 0.0 and c == 0.0 and share != share, (q, out[("v1", q)])  # unparsed: no IoU, no cIoU credit, share NaN
print("ok: exact span parsed; fallback, zero-length and empty answers unparsed with no credit")
