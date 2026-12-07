"""Appendix table: distractor padding (exploratory), from results/exploratory_padding.json and
results/exploratory_padding_clock.json. Writes paper/draft/tab_padding.tex (input by sec_appendix.tex)."""

import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = {"InternVL3_5-8B-HF": "InternVL3.5-8B", "MiMo-VL-7B-RL": "MiMo-VL-7B", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B",
     "Qwen3-VL-8B-Instruct": "Qwen3-VL-8B", "Time-R1-7B": "Time-R1-7B", "TimeLens-7B": "TimeLens-7B", "TimeLens-8B": "TimeLens-8B",
     "VideoChat-Flash-Qwen2-7B_res448": "VideoChat-Flash-7B", "VideoChat-R1_7B": "VideoChat-R1-7B",
     "llava-onevision-qwen2-7b-ov-hf": "LLaVA-OV-7B"}


def main():
    P = json.load(open(os.path.join(ROOT, "results/exploratory_padding.json")))
    ts = json.load(open(os.path.join(ROOT, "results/exploratory_padding_clock.json")))["per_frame_timestamps"]
    lines = []
    for b, title in (("charades", "Charades-STA"), ("activitynet", "ActivityNet Captions")):
        lines.append(f"\\midrule\n\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for m, r in sorted(P[b]["models"].items(), key=lambda kv: -kv[1]["real"]["mIoU"]):
            fb, fr = r["padblack"]["found_clip_pct"], r["padreal"]["found_clip_pct"]
            dag = "$^\\dagger$" if ts.get(m) else ""
            lines.append(f"{N[m]}{dag} & {r['real']['mIoU']:.1f} & {r['padnone']['mIoU']:.1f} & {r['padblack']['mIoU']:.1f} & "
                         f"{r['padreal']['mIoU']:.1f} & {fb:.0f} / {fr:.0f} \\\\")
    fc, fa = P["charades"]["floors"], P["activitynet"]["floors"]
    tex = ("% generated from results/exploratory_padding.json and results/exploratory_padding_clock.json\n"
           "\\begin{table}[t]\n\\centering\\footnotesize\n"
           "\\caption{\\textbf{Distractor padding} (exploratory; 300 original-label questions per benchmark, mIoU). Original video,\n"
           "re-encoded alone, padded to three times the target's length with black frames, or with clips of other videos of the\n"
           "subset; found: how often the predicted centre falls inside the inserted target clip (\\% of usable answers, black /\n"
           "real). "
           "$^\\dagger$timestamps interleaved with the frames. "
           f"Floors: whole video {fc['real_whole_video']:.1f} and {fa['real_whole_video']:.1f} on the original video, "
           f"{fc['padreal_whole_video']:.1f} and {fa['padreal_whole_video']:.1f} on the padded ones; predicting exactly\n"
           f"the inserted clip (needs only the cuts with black padding, an oracle with real distractors) {fc['padreal_cut_aware']:.1f} and {fa['padreal_cut_aware']:.1f} "
           "(Charades-STA, ActivityNet).}\n"
           "\\label{tab:padding}\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lccccc}\n\\toprule\n"
           "Model & Orig. & Re-enc. & Black & Real & Found (\\%) \\\\\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(os.path.join(ROOT, "paper/draft/tab_padding.tex"), "w").write(tex)
    print("wrote paper/draft/tab_padding.tex")


if __name__ == "__main__":
    main()
