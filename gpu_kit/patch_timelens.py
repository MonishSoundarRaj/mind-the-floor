"""Register the paired original-label sets and NExT-GQA in a TimeLens checkout.
Run from the TimeLens repo root after copying gpu_kit/data to data/paired:
  python /path/to/gpu_kit/patch_timelens.py
Appends dataset classes to timelens/dataset/timelens_data.py (idempotent)."""

import os

PATH = "timelens/dataset/timelens_data.py"
MARK = "# --- paired sets (iccv-pilot) ---"
ADD = f'''
{MARK}
class CharadesOriginalDataset(ActivitynetTimeLensDataset):
    ANNO_PATH_TEST = "data/paired/charades-original.json"
    VIDEO_ROOT = "data/TimeLens-Bench/videos/charades"
    DATASET_SOURCE = "Charades-Original"


class ActivitynetOriginalDataset(ActivitynetTimeLensDataset):
    ANNO_PATH_TEST = "data/paired/activitynet-original.json"
    VIDEO_ROOT = "data/TimeLens-Bench/videos/activitynet"
    DATASET_SOURCE = "ActivityNet-Original"


class QVHighlightsOriginalDataset(ActivitynetTimeLensDataset):
    ANNO_PATH_TEST = "data/paired/qvhighlights-original.json"
    VIDEO_ROOT = "data/TimeLens-Bench/videos/qvhighlights"
    DATASET_SOURCE = "QVHighlights-Original"


class NextGQATestDataset(ActivitynetTimeLensDataset):
    ANNO_PATH_TEST = "data/paired/nextgqa-test.json"
    VIDEO_ROOT = "data/nextgqa/videos"  # flat <video_id>.mp4, see setup.sh
    DATASET_SOURCE = "NExT-GQA"


DATASET_DICT.update({{
    "charades-original": CharadesOriginalDataset,
    "activitynet-original": ActivitynetOriginalDataset,
    "qvhighlights-original": QVHighlightsOriginalDataset,
    "nextgqa-test": NextGQATestDataset,
}})
'''

# Blind-proof subsets (make_hard_files.py): one class per paired set, registered as "<set>-hard".
MARK_HARD = "# --- blind-proof subsets (iccv-pilot) ---"
ROOTS = {"charades": "data/TimeLens-Bench/videos/charades", "activitynet": "data/TimeLens-Bench/videos/activitynet",
         "qvhighlights": "data/TimeLens-Bench/videos/qvhighlights", "nextgqa": "data/nextgqa/videos"}
HARD = [f"{b}-{lab}-hard" for b in ("charades", "activitynet", "qvhighlights") for lab in ("original", "timelens")]
HARD += ["nextgqa-test-hard", "charades-original-strat"]  # strat: the 912 blind-proof + 300 random others (estimates the full set)
ADD_HARD = f"\n{MARK_HARD}\n" + "".join(
    f'''class Hard{i}Dataset(ActivitynetTimeLensDataset):
    ANNO_PATH_TEST = "data/paired/{s}.json"
    VIDEO_ROOT = "{ROOTS[s.split('-')[0]]}"
    DATASET_SOURCE = "{s}"


''' for i, s in enumerate(HARD)) + "DATASET_DICT.update({" + ", ".join(f'"{s}": Hard{i}Dataset' for i, s in enumerate(HARD)) + "})\n"

src = open(PATH).read()
# Exploratory prompt test sets (make_identical_sets.py): own marker, so checkouts patched before 2026-12-05 get them too.
MARK_ID = "# --- prompt-test sets (iccv-pilot) ---"
IDS = ["charades-identical-tight", "charades-identical-full"]
ADD_ID = f"\n{MARK_ID}\n" + "".join(
    f'''class PromptTest{i}Dataset(ActivitynetTimeLensDataset):
    ANNO_PATH_TEST = "data/paired/{s}.json"
    VIDEO_ROOT = "{ROOTS['charades']}"
    DATASET_SOURCE = "{s}"


''' for i, s in enumerate(IDS)) + "DATASET_DICT.update({" + ", ".join(f'"{s}": PromptTest{i}Dataset' for i, s in enumerate(IDS)) + "})\n"

# Exploratory blind-video control sets (make_blind_sets.py): the condition is the name's suffix (-black / -shuffled).
MARK_BL = "# --- blind-video control sets (iccv-pilot) ---"
BL = [f"{s}-{c}" for s in ("charades-blind", "activitynet-blind", "charades-blindsmoke") for c in ("black", "shuffled")]
ADD_BL = f"\n{MARK_BL}\n" + "".join(
    f'''class Blind{i}Dataset(ActivitynetTimeLensDataset):
    ANNO_PATH_TEST = "data/paired/{s.rsplit('-', 1)[0]}.json"
    VIDEO_ROOT = "{ROOTS[s.split('-')[0]]}"
    DATASET_SOURCE = "{s}"


''' for i, s in enumerate(BL)) + "DATASET_DICT.update({" + ", ".join(f'"{s}": Blind{i}Dataset' for i, s in enumerate(BL)) + "})\n"

# Exploratory distractor-padding sets (make_padded_sets.py): padded videos live in data/padded/<benchmark>/.
MARK_PAD = "# --- padding control sets (iccv-pilot) ---"
PADS = [f"{b}-{c}" for b in ("charades", "activitynet") for c in ("padnone", "padblack", "padreal")] + ["charades-padsmoke"]
ADD_PAD = f"\n{MARK_PAD}\n" + "".join(
    f'''class Pad{i}Dataset(ActivitynetTimeLensDataset):
    ANNO_PATH_TEST = "data/paired/{s}.json"
    VIDEO_ROOT = "data/padded/{s.split('-')[0]}"
    DATASET_SOURCE = "{s}"


''' for i, s in enumerate(PADS)) + "DATASET_DICT.update({" + ", ".join(f'"{s}": Pad{i}Dataset' for i, s in enumerate(PADS)) + "})\n"

# Exploratory protocol swaps on ActivityNet (make_swap_set.py): a fixed random sample of the original-label questions,
# the original videos.
MARK_SW = "# --- protocol-swap sample, ActivityNet (iccv-pilot) ---"
ADD_SW = f"""
{MARK_SW}
class SwapAnetDataset(ActivitynetTimeLensDataset):
    ANNO_PATH_TEST = "data/paired/activitynet-swap.json"
    VIDEO_ROOT = "{ROOTS['activitynet']}"
    DATASET_SOURCE = "activitynet-swap"


DATASET_DICT.update({{"activitynet-swap": SwapAnetDataset}})
"""

for mark, add in ((MARK, ADD), (MARK_HARD, ADD_HARD), (MARK_ID, ADD_ID), (MARK_BL, ADD_BL), (MARK_PAD, ADD_PAD), (MARK_SW, ADD_SW)):
    if mark in src:
        print("already patched:", mark)
    else:
        head, sep, tail = src.partition('\nif __name__ == "__main__":')
        src = head + add + sep + tail
        open(PATH, "w").write(src)
        print("patched", PATH, mark)

# The harness's DataLoader holds 10 workers x 2 prefetched videos; with Qwen3-VL inputs that exceeds a 32 GB host
# (OOM-killed on g6e.xlarge). TIMELENS_WORKERS lowers it; loading only, so predictions are unchanged.
DL = "evaluation/eval_dataloader.py"  # relative to the TimeLens root, like PATH
dl = open(DL).read()
if "TIMELENS_WORKERS" in dl:
    print("already patched:", DL)
else:
    assert dl.count("num_workers=10,") == 1
    open(DL, "w").write(dl.replace("num_workers=10,", 'num_workers=int(os.environ.get("TIMELENS_WORKERS", 10)),'))
    print("patched", DL)

# EXPLORATORY prompt test (2026-12-05): datasets named "...-tight" / "...-full" add one sentence to the harness prompt,
# the same sentences as eval_adapter.PROMPT_VARIANTS; every other dataset keeps the official prompt unchanged.
UT = "evaluation/utils.py"
ut = open(UT).read()
MARK_PV = "# --- prompt variants (iccv-pilot) ---"
if MARK_PV in ut:
    print("already patched:", UT)
else:
    anchor = "        else:\n            self.prompt = GROUNDER_PROMPT\n"
    assert ut.count(anchor) == 1, "harness prompt code changed; check evaluation/utils.py"
    ut = ut.replace(anchor, anchor + f"""        {MARK_PV}
        for _k, _s in (("tight", " Give the tightest interval that contains only the action itself."),
                       ("full", " Give the full interval, including any preparation before the action and any aftermath after it.")):
            if str(getattr(args, "dataset", "")).endswith("-" + _k):
                self.prompt = self.prompt + _s
""")
    open(UT, "w").write(ut)
    print("patched", UT)

# EXPLORATORY blind-video control (2026-12-06): for a dataset named "...-black" / "...-shuffled" every decoded frame is
# blacked out, or the frames are permuted in time (fixed seed per video), after process_vision_info; frame count,
# timestamps and prompt are unchanged. GroundingDataset sets MTF_BLIND from the dataset name before the DataLoader
# starts its workers (they inherit it); for every other dataset it is "" and the inputs are returned untouched.
ut = open(UT).read()
MARK_BV = "# --- blind-video control (iccv-pilot) ---"
if MARK_BV in ut:
    print("already patched:", UT, MARK_BV)
else:
    imp = "from qwen_vl_utils import process_vision_info\n"
    end_pv = "            if str(getattr(args, \"dataset\", \"\")).endswith(\"-\" + _k):\n                self.prompt = self.prompt + _s\n"
    assert ut.count(imp) == 1 and ut.count(end_pv) == 1, "harness code changed; check evaluation/utils.py"
    ut = ut.replace(imp, imp + f'''{MARK_BV}
import os as _mtf_os, random as _mtf_random, zlib as _mtf_zlib
_mtf_pvi = process_vision_info
_mtf_logged = []


def _mtf_frames(x, mode, seed):
    import numpy as _np, torch as _torch
    if isinstance(x, tuple):  # (video tensor, metadata)
        return (_mtf_frames(x[0], mode, seed),) + x[1:]
    idx = list(range(x.shape[0]))
    _mtf_random.Random(seed).shuffle(idx)
    if _torch.is_tensor(x):
        return _torch.zeros_like(x) if mode == "black" else x[_torch.tensor(idx)]
    return _np.zeros_like(x) if mode == "black" else x[_np.array(idx)]


def process_vision_info(messages, *args, **kwargs):
    out = _mtf_pvi(messages, *args, **kwargs)
    mode = _mtf_os.environ.get("MTF_BLIND", "")
    if mode not in ("black", "shuffled") or out[1] is None:
        return out
    seed = _mtf_zlib.crc32(_mtf_os.path.basename(str(messages[0]["content"][0]["video"])).encode())
    vids = [_mtf_frames(v, mode, seed) for v in out[1]]
    if not _mtf_logged:
        _mtf_logged.append(1)
        v0 = vids[0][0] if isinstance(vids[0], tuple) else vids[0]
        print(f"BLIND-VIDEO CONTROL applied: {{mode}}, {{tuple(v0.shape)}}, mean {{float(v0.float().mean()):.2f}}", flush=True)
    return (out[0], vids) + tuple(out[2:])
''')
    ut = ut.replace(end_pv, end_pv + f'''        {MARK_BV}
        _d = str(getattr(args, "dataset", ""))
        _mtf_os.environ["MTF_BLIND"] = "black" if _d.endswith("-black") else "shuffled" if _d.endswith("-shuffled") else ""
        if _mtf_os.environ["MTF_BLIND"]:
            print(f"BLIND-VIDEO CONTROL: {{_mtf_os.environ['MTF_BLIND']}} frames (exploratory)", flush=True)
''')
    open(UT, "w").write(ut)
    print("patched", UT, MARK_BV)
