"""Readers for prediction, ground-truth and train files.

Every reader returns a dict keyed by (video id, normalised query), the keys the paper's analysis uses:
the video id is the file name without a video extension, and the query is whitespace-collapsed with a trailing
full stop removed. A later record with the same key replaces an earlier one, as in the paper's loader.

Predictions -> {key: {"spans": [[start, end], ...], "label_span": [s, e] or None}}
  timelens   TimeLens harness JSONL: {"<video file>>>><query>>>><span>": {"timestamps": [[s, e], ...], ...}}.
             A value that is a plain string (lmms-eval's combined submission JSON) is parsed as a text answer.
  generic    JSON list or JSONL of rows {"video", "query", "duration" (optional here), and either "pred": [s, e]
             (or [[s, e], ...]) or "answer": "<raw model text>"}.
  lmms-eval  lmms-eval logged samples (--log_samples), {date}_samples_<task>.jsonl, for the temporal grounding tasks
             that key their per-sample metric by "<video>>>><query>>>><span>" (timelens_charades,
             timelens_activitynet, timelens_qvhighlights, temporal_grounding_charades); older JSON logs with a
             "logs" list also work.
Ground truth / train -> {key: {"d": duration, "wins": [(s, e), ...]}}
  timelens   TimeLens-Bench annotation JSON {video: {"duration", "spans", "queries", optional "all_windows"}}.
  generic    JSON list or JSONL of rows {"video", "query", "duration", "span": [s, e] or "spans": [[s, e], ...]};
             every listed window is accepted (scored against the best match).
Text answers are parsed with TimeLens's extract_time after dropping any reasoning before the last "</think>".
"""

import json, os, re
from ._timelens_parse import extract_time

VIDEO_EXT = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v", ".flv", ".mpg", ".mpeg", ".wmv", ".3gp", ".ts"}
VIDEO_FIELDS = ("video", "video_id", "video_path", "vid")
QUERY_FIELDS = ("query", "caption", "sentence")
PRED_FIELDS = ("pred", "prediction", "pred_span")
TEXT_FIELDS = ("answer", "response", "output")
GT_FIELDS = ("spans", "span", "gt", "windows", "timestamp")


def video_id(v):
    """'path/to/3MSZA.mp4' -> '3MSZA'; only a video extension is removed ('j7rJ_360.0_510.0' stays as it is)."""
    b = os.path.basename(str(v).rstrip("/"))
    root, ext = os.path.splitext(b)
    return root if ext.lower() in VIDEO_EXT else b


def norm_query(q):
    """As the paper's nq: collapse whitespace, strip, drop a trailing full stop."""
    return re.sub(r"\s+", " ", str(q)).strip().strip(".").strip()


def parse_text(text):
    """Spans from a free-text answer: TimeLens's extract_time on the text after the last </think>."""
    if isinstance(text, (list, tuple)):
        text = text[0] if text else ""
        if isinstance(text, (list, tuple)):
            text = text[0] if text else ""
    if not isinstance(text, str):
        return []
    return extract_time(text.split("</think>")[-1])


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def to_spans(x):
    """[s, e] or [[s, e], ...] (or a JSON string of either) -> [[s, e], ...]; anything else -> []. A malformed entry
    becomes None so that a malformed first span stays unparsed instead of promoting the second one."""
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except ValueError:
            return []
    if not isinstance(x, (list, tuple)) or not x:
        return []
    if all(_num(v) for v in x):
        return [[float(x[0]), float(x[1])]] if len(x) >= 2 else []
    return [[float(s[0]), float(s[1])] if isinstance(s, (list, tuple)) and len(s) >= 2 and _num(s[0]) and _num(s[1])
            else None for s in x]


def read_records(path):
    """A JSON document (dict or list) or JSON Lines (list of objects)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except ValueError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def _first(row, fields):
    for f in fields:
        if f in row and row[f] is not None:
            return row[f]
    return None


def _split_key(key):
    """'<video>>>><query>>>><span>' -> (video, query, span string)."""
    parts = key.split(">>>")
    return parts[0], ">>>".join(parts[1:-1]), parts[-1]


def _harness_key(key):
    return isinstance(key, str) and key.count(">>>") >= 2


# ----------------------------------------------------------------------------------------------- predictions

def detect_pred_format(recs):
    rows = [recs] if isinstance(recs, dict) else recs
    if isinstance(recs, dict) and isinstance(recs.get("logs"), list):
        return "lmms-eval"
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ValueError("cannot read the predictions: expected JSON objects (one per line, or a list)")
    r = rows[0]
    if r and all(_harness_key(k) for k in r):
        return "timelens"
    if any(f in r for f in ("doc_id", "filtered_resps", "resps", "doc_hash")):
        return "lmms-eval"
    if _first(r, VIDEO_FIELDS) is not None and _first(r, QUERY_FIELDS) is not None:
        return "generic"
    raise ValueError("cannot tell the prediction format from the first record (keys: %s); use --pred-format"
                     % ", ".join(list(r)[:8]))


def _label_span(s):
    sp = to_spans(s)
    return sp[0] if sp else None


def timelens_preds(recs):
    rows = [recs] if isinstance(recs, dict) else recs
    out = {}
    for rec in rows:
        for key, v in rec.items():
            vid, q, span = _split_key(key)
            if isinstance(v, dict):
                spans = to_spans(v.get("timestamps") or [])
            else:  # lmms-eval's combined submission file: {key: raw answer text}
                spans = parse_text(v)
            out[(video_id(vid), norm_query(q))] = {"spans": spans, "label_span": _label_span(span)}
    return out


def generic_preds(recs):
    rows = [recs] if isinstance(recs, dict) else recs
    out = {}
    for r in rows:
        vid, q = _first(r, VIDEO_FIELDS), _first(r, QUERY_FIELDS)
        if vid is None or q is None:
            raise ValueError("generic prediction row without 'video' and 'query': %s" % json.dumps(r)[:200])
        p = _first(r, PRED_FIELDS)
        if p is not None:
            spans = to_spans(p)
        else:
            t = _first(r, TEXT_FIELDS)
            if t is None:
                raise ValueError("generic prediction row needs 'pred' ([start, end]) or 'answer' (text): %s"
                                 % json.dumps(r)[:200])
            spans = parse_text(t)
        out[(video_id(vid), norm_query(q))] = {"spans": spans, "label_span": _label_span(_first(r, GT_FIELDS))}
    return out


def lmms_eval_preds(recs):
    rows = recs["logs"] if isinstance(recs, dict) and "logs" in recs else ([recs] if isinstance(recs, dict) else recs)
    out, unread = {}, 0
    for s in rows:
        hit = None
        for val in s.values():  # the per-sample metric entry {"<video>>>><query>>>><span>": "<answer>"}
            if isinstance(val, dict) and len(val) == 1:
                (key, text), = val.items()
                if _harness_key(key):
                    hit = (key, text)
                    break
        if hit:
            vid, q, span = _split_key(hit[0])
            out[(video_id(vid), norm_query(q))] = {"spans": parse_text(hit[1]), "label_span": _label_span(span)}
            continue
        doc = s.get("doc") if isinstance(s.get("doc"), dict) else {}
        vid, q = _first(doc, VIDEO_FIELDS), _first(doc, QUERY_FIELDS)
        text = s.get("filtered_resps", s.get("resps"))
        if vid is None or q is None or text is None:
            unread += 1
            continue
        out[(video_id(vid), norm_query(q))] = {"spans": parse_text(text),
                                               "label_span": _label_span(_first(doc, GT_FIELDS))}
    if not out:
        raise ValueError("no temporal grounding samples found in the lmms-eval log (expected a metric entry keyed "
                         "'<video>>>><query>>>><span>', as written by the timelens_* and temporal_grounding_charades "
                         "tasks)")
    return out, unread


def read_preds(paths, fmt="auto"):
    """Merge one or more prediction files (later files win). Returns (preds, format, notes)."""
    preds, notes, used = {}, [], set()
    for path in paths:
        recs = read_records(path)
        f = detect_pred_format(recs) if fmt == "auto" else fmt
        used.add(f)
        if f == "timelens":
            preds.update(timelens_preds(recs))
        elif f == "generic":
            preds.update(generic_preds(recs))
        elif f == "lmms-eval":
            p, unread = lmms_eval_preds(recs)
            preds.update(p)
            if unread:
                notes.append(f"{unread} lmms-eval samples in {os.path.basename(path)} had no readable video/query/answer")
        else:
            raise ValueError(f"unknown prediction format {f!r}")
    return preds, "+".join(sorted(used)), notes


# ------------------------------------------------------------------------------------------------ ground truth

def read_gt(path):
    """Returns (gt, format, number of duplicate keys replaced)."""
    recs = read_records(path)
    out, dup = {}, 0
    if isinstance(recs, dict) and recs and all(isinstance(v, dict) and "queries" in v for v in recs.values()):
        for v, x in recs.items():  # as the paper's headline_full.labels
            wins = x.get("all_windows") or [[s] for s in x["spans"]]
            for q, w in zip(x["queries"], wins):
                k = (video_id(v), norm_query(q))
                dup += k in out
                out[k] = {"d": float(x["duration"]), "wins": [tuple(map(float, s)) for s in w]}
        _check_durations(out, path)
        return out, "timelens", dup
    rows = [recs] if isinstance(recs, dict) else recs
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ValueError(f"cannot read the ground truth in {path}")
    for r in rows:
        vid, q, d = _first(r, VIDEO_FIELDS), _first(r, QUERY_FIELDS), r.get("duration")
        wins = [w for w in to_spans(_first(r, GT_FIELDS)) if w]
        if vid is None or q is None or d is None or not wins:
            raise ValueError("ground-truth rows need 'video', 'query', 'duration' and 'span' ([start, end]) or "
                             "'spans' ([[start, end], ...]): %s" % json.dumps(r)[:200])
        k = (video_id(vid), norm_query(q))
        dup += k in out
        out[k] = {"d": float(d), "wins": [tuple(w) for w in wins]}
    _check_durations(out, path)
    return out, "generic", dup


def _check_durations(gt, path):
    bad = [k for k, x in gt.items() if not x["d"] > 0]
    if bad:
        raise ValueError(f"{len(bad)} ground-truth queries in {path} have a duration <= 0 (first: video {bad[0][0]!r})")
