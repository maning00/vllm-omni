#!/usr/bin/env python3
"""Evidence 06: figures for the report's optimization / insight pages (PIL, same style as demo_chart.py).

Usage: python3 demo_insights.py <out dir>
Numbers are copied from evidence 01 (sec. 5-6), 05 (sec. 5-23) and 06; the latency tail and the stone strip are read
from the original runs. Every figure states its source in the footnote.
"""

import glob
import json
import math
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, "/data/wk_runs")
from wk_videos import font  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
BLUE_L, ORANGE_L = "#b9d4f5", "#fbcdb5"
TEXT, MUTED, GRID, SURFACE, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#ffffff", "#b5b5b5"


def canvas(w, h, title, sub, foot):
    img = Image.new("RGB", (w, h), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((60, 36), title, fill=TEXT, font=font(31))
    d.text((60, 82), sub, fill=MUTED, font=font(20))
    d.text((60, h - 40), foot, fill=MUTED, font=font(16))
    return img, d


def bar(d, x, y, w, h, color):
    d.rounded_rectangle((x, y, x + max(w, 3), y + h), 4, fill=color)


def use_history(out):
    img, d = canvas(1600, 760, "Finding the right memory was not enough: the model has to read it",
                    "Going back to place A. Every row has the right chunk retrieved, except the last one.",
                    "Stonehenge, one run per row, evidence 05 sec. 5-14. Matches = SIFT inliers (neighbouring chunks at A: 677). Attention "
                    "averaged over sampled layers.")
    d.text((430, 140), "share of attention on the retrieved chunk", fill=TEXT, font=font(20))
    d.text((1180, 140), "matches with first visit (last frame)", fill=TEXT, font=font(20))
    rows = [("WorldKV as is", 7.0, "9", "a different place", NEUTRAL),
            ("+ moved closer in time", 9.7, "7", "a different place", NEUTRAL),
            ("+ boosted (ours)", 27.9, "488", "back at A", BLUE),
            ("boosted, WRONG chunk (B)", None, "6", "draws B instead (243 matches with B)", ORANGE)]
    for i, (name, share, match, verdict, color) in enumerate(rows):
        y = 185 + i * 86
        d.text((410, y + 24), name, fill=TEXT, font=font(21), anchor="rm")
        if share is None:
            d.text((430, y + 24), "boosted the same way, share not measured", fill=MUTED, font=font(18), anchor="lm")
        else:
            bar(d, 430, y, share * 20, 48, color)
            d.text((430 + share * 20 + 14, y + 24), f"{share}%", fill=TEXT, font=font(21), anchor="lm")
        d.text((1180, y + 12), match, fill=TEXT, font=font(26), anchor="lm")
        d.text((1180, y + 40), verdict, fill=MUTED, font=font(17), anchor="lm")
    d.line((60, 545, 1540, 545), fill=GRID, width=2)
    d.text((60, 562), "Extra time per chunk for the boost", fill=TEXT, font=font(22))
    for i, (name, dt, mem, color) in enumerate([("four copies of the chunk", 19.0, "+26.6 GiB GPU memory", NEUTRAL),
                                               ("split attention, merged (ours)", 5.8, "no extra GPU memory", BLUE)]):
        y = 602 + i * 46
        d.text((410, y + 16), name, fill=TEXT, font=font(20), anchor="rm")
        bar(d, 430, y, dt * 20, 32, color)
        d.text((430 + dt * 20 + 14, y + 16), f"+{dt:g}%", fill=TEXT, font=font(20), anchor="lm")
        d.text((1180, y + 16), mem, fill=TEXT, font=font(20), anchor="lm")
    img.save(out / "fig-use-history.png")


def late_memory(out):
    import imageio.v2 as imageio

    img, d = canvas(1600, 860, "A better final frame can hide a visible glitch",
                    "Same run up to chunk 30; only the chunk retrieved while turning back is different. The camera stands still from chunk 32 on.",
                    "Chunk numbers count from 1. Stonehenge seed 42, one run each, evidence 05 sec. 19. Retrieval content differs, "
                    "transfer time was not varied.")
    first = lambda c: 9 + 12 * (c - 1)  # noqa: E731  first video frame of chunk c (0-based)
    cols = [(14, 11, "first visit"), (30, 11, "arriving (31)"), (32, 11, "standing still (33)"), (33, 4, "0.3 s later (34)")]
    rows = [("lse-g16", "Closest pose, one frame per chunk", "491 matches at the end, but the tall stone pops in", ORANGE),
            ("c15-g16", "Whole-chunk path (ours)", "419 matches, and the stone enters with the camera", BLUE)]
    for j, (run, name, verdict, color) in enumerate(rows):
        video = imageio.get_reader(f"/demo/insight/vid/{run}.mp4")
        y = 150 + j * 330
        d.rectangle((60, y, 68, y + 26), fill=color)
        d.text((80, y - 2), name, fill=TEXT, font=font(22))
        d.text((1540, y - 2), verdict, fill=TEXT, font=font(22), anchor="ra")
        for i, (c, o, label) in enumerate(cols):
            x = 60 + i * 373
            img.paste(Image.fromarray(video.get_data(first(c) + o)).resize((361, 208)), (x, y + 36))
            d.text((x, y + 250), label, fill=MUTED, font=font(18))
            if i:
                d.ellipse((x + (45 if j == 0 or i > 1 else 50), y + 80, x + 125, y + 215), outline=color, width=4)
        video.close()
    img.save(out / "fig-late-memory.png")


def memory_life(out):
    img, d = canvas(1600, 760, "How far back it remembers = whether the right chunk is still in the store",
                    "Same store size (24 chunks, 86 GiB, oldest dropped first). The user looks at A, goes away, and comes back.",
                    "One scene, one seed, evidence 05 sec. 15. With the target kept, 24 chunks gave byte-identical output to a "
                    "320 GiB store. Reads: evidence 06 sec. 16:10.")
    unit, x0 = 20, 340
    for j, (name, total, back, verdict, color) in enumerate([
            ("away for 12 s of video", 34, 30, "back at A", BLUE), ("away for 24 s of video", 50, 46, "a different place", ORANGE)]):
        y = 190 + j * 130
        d.text((x0 - 20, y + 20), name, fill=TEXT, font=font(20), anchor="rm")
        start = back - 24  # the 24 newest chunks when the turn reaches A
        d.rectangle((x0, y, x0 + total * unit, y + 40), fill="#f3f3f3")
        d.rectangle((x0 + start * unit, y, x0 + back * unit, y + 40), fill=BLUE_L if color == BLUE else ORANGE_L)
        d.text((x0 + (back - 0.5) * unit, y + 20), "24 chunks kept", fill=TEXT, font=font(18), anchor="rm")
        d.rectangle((x0 + 13 * unit, y - 8, x0 + 15 * unit, y + 48), outline=TEXT, width=3)
        d.text((x0 + 14 * unit, y - 14), "A: kept" if color == BLUE else "A: already dropped", fill=TEXT, font=font(17), anchor="ms")
        d.text((x0 + total * unit + 12, y + 20), verdict, fill=TEXT, font=font(21), anchor="lm")
    d.line((60, 455, 1540, 455), fill=GRID, width=2)
    d.text((60, 475), "In the demo (20 chunks kept per user): 31 chunks written, 6 different ones read on the way back", fill=TEXT, font=font(22))
    for c in range(3, 34):
        x = 60 + (c - 3) * 47
        used = c in (13, 15, 16, 17, 18, 19)
        d.rounded_rectangle((x, 530, x + 41, 590), 5, fill=BLUE if used else "#e3e3e3")
        d.text((x + 20, 560), str(c + 1), fill=SURFACE if used else MUTED, font=font(16), anchor="mm")
    for i, (color, label) in enumerate([(BLUE, "read back while turning back"), ("#e3e3e3", "written, never read on the way back")]):
        d.rectangle((60 + i * 420, 618, 84 + i * 420, 636), fill=color)
        d.text((96 + i * 420, 627), label, fill=TEXT, font=font(18), anchor="lm")
    img.save(out / "fig-memory-life.png")


def more_history(out):
    img, d = canvas(1600, 560, "3x the retrieved history: little average gain, larger heading errors",
                    "9 paired runs. 3 retrieved frames vs 9 retrieved frames (paid for with 6 fewer start frames).",
                    "Stonehenge, alley and Great Wall, 9 pairs, evidence 05 sec. 23. Two things change at once (more retrieved, fewer "
                    "start frames), so the cause is not separated.")
    panels = [("attention on retrieved history", "%", 32, 47, "30-33%", "46-49%", 60),
              ("relative match when back at A", "x", 1.00, 1.03, "1.00", "1.03", 1.4),
              ("heading error when back at A", "deg", 3.5, 7.0, "3.5 deg", "7.0 deg", 9)]
    for i, (name, _, a, b, la, lb, top) in enumerate(panels):
        x = 60 + i * 510
        d.text((x, 150), name, fill=TEXT, font=font(21))
        for j, (v, text, color, who) in enumerate([(a, la, BLUE, "3 frames (used)"), (b, lb, ORANGE, "9 frames")]):
            y = 200 + j * 110
            bar(d, x, y, v / top * 380, 50, color)
            d.text((x + v / top * 380 + 12, y + 25), text, fill=TEXT, font=font(22), anchor="lm")
            d.text((x, y + 60), who, fill=MUTED, font=font(18))
    img.save(out / "fig-more-history.png")


def tail(out):
    host = []
    for path in sorted(glob.glob("/data/wk_runs/*/report.json")):
        if Path(path).parent.name.startswith(("ch-", "cur-", "s3-", "lse-", "cap-")):
            chunks = json.loads(Path(path).read_text())["chunks"]
            key = "seconds" if "seconds" in chunks[0] else next(k for k in chunks[0] if k.endswith("_s"))
            host += [c[key] for c in chunks][1:]
    pool = []
    names = ["demo-smoke-a3", "demo-umbp-7", "demo-umbp-8", "pair-umbp-7-196825", "pair-umbp-7-197099"]
    for path in [f"/demo/runs/{n}/report.json" for n in names] + sorted(glob.glob("/demo/runs/screen-197091/*/report.json")):
        events = json.loads(Path(path).read_text())["events"]
        pool += [e["seconds"] - e.get("park_s", 0) - e.get("restore_s", 0) for e in events][1:]
    img, d = canvas(1600, 620, "Similar medians, very different tails",
                    "Time per chunk with long-term memory on (one dot = one chunk, log scale). Not a paired test: different days and scenes.",
                    "First chunk of each run and park / restore time excluded. Allocating plain host memory up front does the same (evidence 02).")
    lo, hi, x0, x1 = math.log(0.9), math.log(70), 420, 1200
    px = lambda s: x0 + (math.log(s) - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    for s in (1, 2, 5, 10, 20, 50):
        d.line((px(s), 150, px(s), 480), fill=GRID, width=1)
        d.text((px(s), 490), f"{s} s", fill=MUTED, font=font(18), anchor="ma")
    for j, (name, sub, data, color) in enumerate([
            ("Host memory, allocated as it grows", "19 runs", host, ORANGE), ("UMBP pool, allocated up front", "13 runs", pool, BLUE)]):
        y = 230 + j * 160
        d.text((x0 - 20, y - 12), name, fill=TEXT, font=font(19), anchor="rm")
        d.text((x0 - 20, y + 14), f"{sub}, {len(data):,} chunks", fill=MUTED, font=font(17), anchor="rm")
        for i, s in enumerate(data):
            dy = ((i * 37) % 61) - 30
            d.ellipse((px(s) - 4, y + dy - 4, px(s) + 4, y + dy + 4), fill=color)
        q = sorted(data)[int(0.99 * len(data))]
        d.text((x1 + 30, y), f"median {statistics.median(data):.1f} s\np99 {q:.1f} s\nworst {max(data):.1f} s", fill=TEXT, font=font(21),
               anchor="lm")
        print(name, len(data), round(statistics.median(data), 2), round(q, 2), round(max(data), 2), sum(s > 3 for s in data))
    img.save(out / "fig-tail.png")


def atlas(out):
    img, d = canvas(1600, 800, "Atlas: 12.5x less KV per token, yet each stored GiB saves more compute",
                    "Synthetic benchmark with the Atlas-14B layout and random weights (the real weights are not available), 720p, one MI355X.",
                    "Left: measured, UMBP host DRAM (evidence 01, E5). Right: model from measured forward times, assumes the prefix is "
                    "reused; not an end-to-end test.")
    d.text((60, 140), "Getting the KV of a set of views back", fill=TEXT, font=font(23))
    px = lambda s: s / 62 * 470  # noqa: E731
    for i, (views, gib, re, rd, ratio) in enumerate(
            [(16, 3.5, 2.08, 0.067, 31), (64, 14.1, 16.81, 0.266, 63), (128, 28.1, 60.06, 0.534, 113)]):
        y = 190 + i * 165
        d.text((60, y), f"{views} views, {gib} GiB", fill=TEXT, font=font(20))
        d.text((760, y), f"{ratio}x", fill=TEXT, font=font(28), anchor="ra")
        for j, (s, label, color) in enumerate([(re, f"recompute {re:.1f} s", ORANGE), (rd, f"read back {rd:.2f} s", BLUE)]):
            yy = y + 34 + j * 48
            bar(d, 60, yy, px(s), 34, color)
            d.text((60 + max(px(s), 3) + 10, yy + 17), label, fill=TEXT, font=font(18), anchor="lm")
    d.line((800, 140, 800, 730), fill=GRID, width=2)
    d.text((840, 140), "Estimated request time", fill=TEXT, font=font(23))
    d.text((840, 190), "64 input views, render 8 new views", fill=TEXT, font=font(20))
    qx = lambda s: s / 50 * 560  # noqa: E731
    for j, (pre, label) in enumerate([(16.8, "recompute the views: 48.4 s"), (0.27, "read them back: 31.9 s")]):
        y = 226 + j * 82
        bar(d, 840, y, qx(pre), 40, ORANGE if j == 0 else BLUE)
        bar(d, 842 + qx(pre), y, qx(31.6), 40, NEUTRAL)
        d.text((840, y + 48), label, fill=TEXT, font=font(18))
    d.text((1540, 206), "1.5x", fill=TEXT, font=font(28), anchor="ra")
    d.text((840, 420), "961-frame video, 16 keyframes", fill=TEXT, font=font(20))
    bar(d, 840, 456, 560, 40, NEUTRAL)
    d.rectangle((840, 456, 843, 496), fill=ORANGE)
    d.text((840, 504), "49 min in total, 2.5 s of it is the keyframe prefix", fill=TEXT, font=font(18))
    d.text((1540, 436), "0.1%", fill=TEXT, font=font(28), anchor="ra")
    for i, (color, label) in enumerate([(ORANGE, "recompute"), (BLUE, "read back"), (NEUTRAL, "render new views")]):
        d.rectangle((840 + i * 220, 600, 864 + i * 220, 618), fill=color)
        d.text((876 + i * 220, 609), label, fill=TEXT, font=font(18), anchor="lm")
    img.save(out / "fig-atlas.png")


def hardware(out):
    img, d = canvas(1600, 700, "What this workload asks of the hardware",
                    "LingBot-World 14B, 480p. About 53 GiB is used once per GPU; every user kept in memory adds about 23 GiB.",
                    "Left: (nominal memory - 53) / 23, from a one-GPU test with 1-3 sessions; 1 today = current engine. Right: 17.85 GiB; "
                    "Fabric 578 GB/s, engineering sample.")
    d.text((60, 140), "Users one GPU could keep in memory (estimate)", fill=TEXT, font=font(23))
    for i, (name, n, label, color) in enumerate([
            ("H200, 141 GB", 3.8, "3-4", NEUTRAL), ("B200, 180 GB", 5, "5", NEUTRAL), ("B300, 288 GB", 10, "10", NEUTRAL),
            ("MI355X, 288 GB", 10, "10  (1 today)", BLUE), ("MI455X, 432 GB", 16, "16", BLUE)]):
        y = 190 + i * 84
        d.text((250, y + 24), name, fill=TEXT, font=font(19), anchor="rm")
        bar(d, 265, y, n * 26, 48, color)
        d.text((265 + n * 26 + 12, y + 24), label, fill=TEXT, font=font(21), anchor="lm")
    d.line((820, 140, 820, 620), fill=GRID, width=2)
    d.text((860, 140), "Getting one user's window back onto a GPU", fill=TEXT, font=font(23))
    for i, (value, name, note, color) in enumerate([
            ("27 s", "generate 18 chunks of history again", "measured on MI355X, grows with history", ORANGE),
            ("0.37 s", "read it from host memory over PCIe 5.0", "measured on MI355X, constant", BLUE),
            ("~0.03 s", "copy it from another MI455X over Fabric", "copy time only, estimated from MORI-IO bandwidth", MUTED)]):
        y = 200 + i * 140
        d.text((860, y), value, fill=color, font=font(46))
        d.text((1080, y + 6), name, fill=TEXT, font=font(20))
        d.text((1080, y + 38), note, fill=MUTED, font=font(17))
    img.save(out / "fig-hardware.png")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for figure in (use_history, late_memory, memory_life, more_history, tail, atlas, hardware):
        figure(out)


if __name__ == "__main__":
    main()
