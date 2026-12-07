"""EXPLORATORY distractor-padding control (user request 2026-12-06, after the ActivityNet result; HANDOFF 16h).
Runs on a CPU box with ffmpeg; standard library only.

The same 300 original-label questions per benchmark as the blind control (<b>-blind.json). Each target video is
rebuilt three ways (H.264, at most 480 px high, the target's own frame rate, no audio):
  padnone   the target alone, re-encoded: separates the re-encode from everything else;
  padblack  black frames before and after it, 3x the target's length in total, the target at a random position
            (pre-padding drawn uniformly in [0, 2d]): the frame-budget and position effect, with a trivially visible
            boundary;
  padreal   the same layout filled with clips of other videos of the same benchmark: real distractors. Distractor
            videos share no content word with the question (stop words removed) across all their original captions
            and have the target's aspect ratio (within 10%, so no letterboxing marks the cuts); clips start at random
            points (seed fixed per benchmark).
Ground truth moves by the pre-padding length; the plan (every segment with source, start and length) is written to
<out>/<b>-pad-plan.json so the videos can be rebuilt exactly.
Dataset files (TimeLens format) for the harness and adapter: <b>-padnone.json (duration as in the original labels,
as the original-label runs used), <b>-padblack.json and <b>-padreal.json (measured duration of the padded file,
shifted spans), and charades-padsmoke.json (6 padreal questions for a smoke test).
Usage: [BENCH="charades activitynet"] python3 make_padded_sets.py <dir with blind and original label JSONs> <source video root> <out dir> [jobs]
"""

import concurrent.futures as cf, json, os, random, re, subprocess, sys

STOP = set("""a an the and or but then is are was were be been being it its this that these those there here of to in on
at into onto from by for with without over under up down out off again while as after before during through about
around against between near behind next front back side top bottom inside outside other another one two three some any
all each both his her their them they he she him hers theirs we us our you your me my person people man woman men women
boy girl guy lady someone somebody who which what when where video camera shown seen see shows showing starts start
begins begin continues continue still also just very more most finally first second its has have had does did doing""".split())
CRF, PRESET, MAXH = "23", "veryfast", 480


def words(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2}


def probe(path):
    out = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                     "stream=width,height,r_frame_rate:format=duration", "-of", "json", path],
                                    capture_output=True, text=True, check=True).stdout)
    st = out["streams"][0]
    num, den = (int(x) for x in st["r_frame_rate"].split("/"))
    fps = num / den if den else 30.0
    return {"dur": float(out["format"]["duration"]), "w": int(st["width"]), "h": int(st["height"]),
            "fps": round(fps, 3) if 5 <= fps <= 60 else 30.0}


def plan_benchmark(b, qs, captions, info, rng):
    vids = sorted(qs)
    cap_words = {u: words(" ".join(captions.get(u, {}).get("queries", []))) for u in vids}
    plan = {}
    for v in vids:
        q, d = qs[v]["queries"][0], info[v]["dur"]
        qw = words(q)
        ar = info[v]["w"] / info[v]["h"]
        arx = lambda u: abs(info[u]["w"] / info[u]["h"] / ar - 1)  # aspect mismatch: letterboxing would mark the cuts
        cands = [u for u in vids if u != v and not (qw & cap_words[u]) and arx(u) < 0.1]
        if len(cands) < 20:  # fall back to the closest videos: same aspect first, then fewest shared words
            cands = sorted((u for u in vids if u != v), key=lambda u: (arx(u) >= 0.1, len(qw & cap_words[u]), u))[:40]

        def fill(length):
            segs, used = [], set()
            while length > 0.5:
                pool = [c for c in cands if c not in used] or cands
                u = rng.choice(pool)
                used.add(u)
                du = info[u]["dur"] - 0.2
                ln = min(length, du)
                if ln < 0.5:
                    continue
                s = rng.uniform(0.0, du - ln)
                segs.append([u, round(s, 3), round(ln, 3)])
                length -= ln
            return segs

        a = rng.uniform(0.0, 2.0 * d)
        pre, post = fill(a), fill(2.0 * d - a)
        h = min(MAXH, info[v]["h"]) // 2 * 2
        w = max(2, round(info[v]["w"] * h / info[v]["h"] / 2) * 2)
        plan[v] = {"query": q, "target_dur": d, "w": w, "h": h, "fps": info[v]["fps"],
                   "pre": pre, "post": post, "a": round(sum(x[2] for x in pre), 3), "b": round(sum(x[2] for x in post), 3)}
    return plan


def cmd(src, v, p, cond, out):
    w, h, f = p["w"], p["h"], p["fps"]
    norm = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={f},format=yuv420p"
    enc = ["-an", "-c:v", "libx264", "-preset", PRESET, "-crf", CRF, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-threads", "2", out]
    tgt = os.path.join(src, v + ".mp4")
    if cond == "padnone":
        return ["ffmpeg", "-y", "-v", "error", "-i", tgt, "-vf", norm] + enc
    ins, flt, labels = [], [], []
    def seg_black(n, length):
        flt.append(f"color=c=black:s={w}x{h}:r={f}:d={length},format=yuv420p,setsar=1[k{n}]"); labels.append(f"[k{n}]")
    def seg_clip(n, path, start, length):
        ins.extend(["-ss", str(start), "-t", str(length), "-i", path])
        flt.append(f"[{len(ins) // 6 - 1}:v]{norm},setpts=PTS-STARTPTS[k{n}]"); labels.append(f"[k{n}]")
    n = 0
    for part in ("pre", "target", "post"):
        if part == "target":
            ins.extend(["-ss", "0", "-t", str(p["target_dur"] + 1), "-i", tgt])  # whole target (the -t is a no-op cap)
            flt.append(f"[{len(ins) // 6 - 1}:v]{norm},setpts=PTS-STARTPTS[k{n}]"); labels.append(f"[k{n}]"); n += 1
            continue
        segs = p[part]
        if cond == "padblack":
            if p["a" if part == "pre" else "b"] > 0:
                seg_black(n, p["a" if part == "pre" else "b"]); n += 1
        else:
            for u, s, ln in segs:
                seg_clip(n, os.path.join(src, u + ".mp4"), s, ln); n += 1
    flt.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=0[out]")
    return ["ffmpeg", "-y", "-v", "error"] + ins + ["-filter_complex", ";".join(flt), "-map", "[out]"] + enc


def main():
    lab_dir, video_root, out = sys.argv[1:4]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    for b in os.environ.get("BENCH", "charades activitynet").split():
        qs = json.load(open(os.path.join(lab_dir, f"{b}-blind.json")))
        captions = json.load(open(os.path.join(lab_dir, f"{b}-original.json")))
        src = os.path.join(video_root, b)
        with cf.ThreadPoolExecutor(jobs) as ex:
            info = dict(zip(sorted(qs), ex.map(lambda v: probe(os.path.join(src, v + ".mp4")), sorted(qs))))
        plan = plan_benchmark(b, qs, captions, info, random.Random(f"{b}-pad-0"))
        vdir = os.path.join(out, b)
        os.makedirs(vdir, exist_ok=True)
        todo = [(v, c) for v in sorted(plan) for c in ("padnone", "padblack", "padreal")]

        def run(vc):
            v, c = vc
            dst = os.path.join(vdir, f"{v}__{c}.mp4")
            if not os.path.exists(dst):
                r = subprocess.run(cmd(src, v, plan[v], c, dst + ".tmp.mp4"), capture_output=True, text=True)
                if r.returncode:
                    return vc, r.stderr[-400:]
                os.replace(dst + ".tmp.mp4", dst)
            return vc, probe(dst)["dur"]

        with cf.ThreadPoolExecutor(jobs) as ex:
            got = dict(ex.map(run, todo))
        bad = {f"{v}__{c}": r for (v, c), r in got.items() if isinstance(r, str)}
        if bad:
            print(f"{b}: {len(bad)} failed, e.g. {list(bad.items())[:2]}")
        sets = {c: {} for c in ("padnone", "padblack", "padreal")}
        drift = []
        for v, p in plan.items():
            for c in sets:
                dur = got.get((v, c))
                if isinstance(dur, str) or dur is None:
                    continue
                if c == "padnone":
                    sets[c][f"{v}__{c}"] = {"duration": qs[v]["duration"], "spans": qs[v]["spans"], "queries": qs[v]["queries"]}
                else:
                    want = p["a"] + p["target_dur"] + p["b"]
                    drift.append(abs(dur - want))
                    p[f"{c}_duration"] = dur
                    sets[c][f"{v}__{c}"] = {"duration": dur, "spans": [[s + p["a"], e + p["a"]] for s, e in qs[v]["spans"]],
                                            "queries": qs[v]["queries"]}
        for c, s in sets.items():
            json.dump(s, open(os.path.join(out, f"{b}-{c}.json"), "w"))
        json.dump(plan, open(os.path.join(out, f"{b}-pad-plan.json"), "w"), indent=0)
        if b == "charades":
            json.dump(dict(list(sets["padreal"].items())[:6]), open(os.path.join(out, "charades-padsmoke.json"), "w"))
        print(f"{b}: {len(plan)} targets; built {sum(len(s) for s in sets.values())} of {3 * len(plan)} videos; "
              f"padded length drift max {max(drift or [0]):.2f} s, median {sorted(drift)[len(drift) // 2] if drift else 0:.2f} s")


if __name__ == "__main__":
    main()
