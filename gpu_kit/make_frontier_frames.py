"""EXPLORATORY frontier-model check (user request 2026-12-06; HANDOFF 16i): frames for the 300 + 300 blind-set questions.

For each question of <b>-blind.json (original labels): 32 frames at the centres of 32 equal segments of the labelled
duration (as LLaVA-OneVision's adapter samples), clamped to the file's real length, at most 512 px on the long side,
JPEG quality 85. Writes <out>/<b>/<video>/<k>.jpg and <out>/<b>/<video>/times.json ([t_0 .. t_31] in seconds).
Runs where the source videos are (standard library + ffmpeg).
Usage: python3 make_frontier_frames.py <label dir> <video root> <out> [jobs]
"""

import concurrent.futures as cf, json, os, subprocess, sys

N, LONG = 32, 512


def real_duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def one(args):
    b, v, d, src, out = args
    path = os.path.join(src, b, v + ".mp4")
    dst = os.path.join(out, b, v)
    os.makedirs(dst, exist_ok=True)
    real = real_duration(path)
    times = [min((k + 0.5) * d / N, real - 0.05) for k in range(N)]
    for k, t in enumerate(times):
        f = os.path.join(dst, f"{k:02d}.jpg")
        if not os.path.exists(f):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
                            "-vf", f"scale='if(gt(iw,ih),min({LONG},iw),-2)':'if(gt(iw,ih),-2,min({LONG},ih))'",
                            "-q:v", "4", f], check=True)
    json.dump([round((k + 0.5) * d / N, 3) for k in range(N)], open(os.path.join(dst, "times.json"), "w"))
    return v


def main():
    lab, src, out = sys.argv[1:4]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    todo = []
    for b in ("charades", "activitynet"):
        qs = json.load(open(os.path.join(lab, f"{b}-blind.json")))
        todo += [(b, v, float(x["duration"]), src, out) for v, x in qs.items()]
    with cf.ThreadPoolExecutor(jobs) as ex:
        done = list(ex.map(one, todo))
    print(f"frames for {len(done)} questions -> {out}")


if __name__ == "__main__":
    main()
