#!/usr/bin/env python3
"""Evidence 06 charts (PIL only): return waits per user and a breakdown of the median return in each arm.

usage: python3 demo_chart.py <umbp run dir> <none run dir> <out dir>
Writes wait-chart.png (user A highlighted, other users faint) and wait-breakdown.png.
Only returns after an eviction count (UMBP restores the session, native replays its history).
Palette: dataviz reference categorical slots 1-2 (light) plus lighter steps of the same hues for the other users;
text in text inks; one y-axis from 0.
"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, "/data/wk_runs")
from wk_videos import font  # noqa: E402

ARMS = {"umbp": ("#257de0", "#b9d4f5", "KV store in UMBP"), "none": ("#f47230", "#fbcdb5", "No KV store (native)")}
TEXT, MUTED, GRID, SURFACE, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#ffffff", "#b5b5b5"


def load(run: Path):
    report = json.loads((run / "report.json").read_text())
    events = report["events"]
    restored = {(e["user"], e["round"], e["chunk"]) for e in events if e.get("restored")}
    returns = {}
    for t in report["schedule"]:
        if t["first"] > 0 and (t["replayed"] or (t["user"], t["round"], t["first"]) in restored):
            returns.setdefault(t["user"], []).append(t)
    return report, returns


def median_return(report, returns):
    turns = sorted((t for ts in returns.values() for t in ts), key=lambda t: t["first_new_chunk_s"])
    t = turns[len(turns) // 2]
    ticks = [e for e in report["events"] if e["user"] == t["user"] and e["round"] == t["round"]]
    first = next(e for e in ticks if not e["replay"] and e["chunk"] == t["first"])
    return t, sum(e["seconds"] for e in ticks if e["replay"]), first


def wait_chart(data, out: Path) -> None:
    W, H, L, R, T, B = 1600, 900, 110, 360, 170, 120
    ymax = max(t["first_new_chunk_s"] for _, ret in data.values() for ts in ret.values() for t in ts)
    ytop = 10 * (int(ymax // 10) + 1)
    px = lambda x: L + x / 36 * (W - L - R)  # noqa: E731
    py = lambda y: H - B - y / ytop * (H - T - B)  # noqa: E731
    img = Image.new("RGB", (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((L, 40), "Wait for the next new chunk after being evicted", fill=TEXT, font=font(30))
    d.text((L, 82), "7 users share one MI355X, each gets 3 chunks per turn. Counted from the user's turn to its first new",
           fill=MUTED, font=font(19))
    d.text((L, 108), "latent chunk (not the queue before the turn, not video decoding). LingBot-World 14B, 480p.",
           fill=MUTED, font=font(19))
    for y in range(0, ytop + 1, 10):
        d.line((L, py(y), W - R, py(y)), fill=GRID, width=1)
        d.text((L - 14, py(y)), f"{y}", fill=MUTED, font=font(18), anchor="rm")
    for x in range(0, 37, 3):
        d.text((px(x), H - B + 14), f"{x}", fill=MUTED, font=font(18), anchor="ma")
    d.line((L, H - B, W - R, H - B), fill=MUTED, width=2)
    d.text(((L + W - R) / 2, H - 50), "history length when the user gets the GPU back (chunks)", fill=TEXT, font=font(20),
           anchor="mm")
    d.text((L - 14, T - 22), "seconds", fill=TEXT, font=font(20), anchor="rs")
    for arm, (_, returns) in data.items():  # other users first, faint
        _, faint, _ = ARMS[arm]
        for user, ts in returns.items():
            if user != "A":
                d.line([(px(t["first"]), py(t["first_new_chunk_s"])) for t in ts], fill=faint, width=2)
    for arm, (_, returns) in data.items():  # user A on top
        color, _, _ = ARMS[arm]
        pts = [(px(t["first"]), py(t["first_new_chunk_s"])) for t in returns["A"]]
        d.line(pts, fill=color, width=4)
        for x, y in pts:
            d.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color, outline=SURFACE, width=3)
        back = next(t for t in returns["A"] if t["first"] == 21)
        d.text((px(21) + 16, py(back["first_new_chunk_s"]) + (10 if arm == "none" else -30)),
               f"A after 3 idle rounds: {back['first_new_chunk_s']:.1f} s", fill=TEXT, font=font(18))
    for i, (arm, (color, faint, name)) in enumerate(ARMS.items()):
        ly = T + 10 + i * 110
        d.line((W - R + 30, ly + 12, W - R + 70, ly + 12), fill=color, width=4)
        d.text((W - R + 82, ly), f"{name}\nuser A", fill=TEXT, font=font(19))
        d.line((W - R + 30, ly + 72, W - R + 70, ly + 72), fill=faint, width=2)
        d.text((W - R + 82, ly + 62), "other 6 users", fill=MUTED, font=font(18))
    img.save(out)


def breakdown_chart(data, out: Path) -> None:
    W, H, L, R = 1600, 520, 330, 80
    umbp_t, _, umbp_first = median_return(*data["umbp"])
    none_t, replay_s, none_first = median_return(*data["none"])
    xmax = 10 * (int(none_t["first_new_chunk_s"] // 10) + 1)
    px = lambda x: L + x / xmax * (W - L - R)  # noqa: E731
    img = Image.new("RGB", (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((60, 40), "Where the wait goes: the median return in each run (real events, not sums of medians)", fill=TEXT,
           font=font(28))
    park, restore = umbp_first["park_s"], umbp_first["restore_s"]
    rows = [
        ("umbp", f"KV store in UMBP\nuser {umbp_t['user']}, chunk {umbp_t['first']}", umbp_t["first_new_chunk_s"],
         [(park, "park previous user"), (restore, "restore from UMBP"),
          (umbp_t["first_new_chunk_s"] - park - restore, "generate first chunk + overhead")]),
        ("none", f"No KV store (native)\nuser {none_t['user']}, chunk {none_t['first']}", none_t["first_new_chunk_s"],
         [(replay_s, f"replay {none_t['replayed']} chunks of history"),
          (none_t["first_new_chunk_s"] - replay_s, "generate first chunk + overhead")]),
    ]
    for x in range(0, xmax + 1, 5):
        d.line((px(x), 130, px(x), 430), fill=GRID, width=1)
        d.text((px(x), 440), f"{x} s", fill=MUTED, font=font(18), anchor="ma")
    for i, (arm, name, total, parts) in enumerate(rows):
        color, faint, _ = ARMS[arm]
        y0 = 150 + i * 140
        d.text((L - 20, y0 + 30), name, fill=TEXT, font=font(20), anchor="rm", align="right")
        x = 0.0
        for j, (sec, what) in enumerate(parts):
            # Storage work in the arm's colours (park dark, restore light; replay dark); generation in neutral grey.
            fill = NEUTRAL if what.startswith("generate") else (color if j == 0 else faint)
            d.rounded_rectangle((px(x) + (1 if x else 0), y0, px(x + sec) - 1, y0 + 60), 4, fill=fill)
            x += sec
        d.text((px(total) + 12, y0 + 30), f"{total:.2f} s", fill=TEXT, font=font(22), anchor="lm")
        legend = "   +   ".join(f"{what} {sec:.2f} s" for sec, what in parts)
        d.text((L, y0 + 72), legend, fill=MUTED, font=font(18))
    img.save(out)


def main() -> None:
    data = {"umbp": load(Path(sys.argv[1])), "none": load(Path(sys.argv[2]))}
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    wait_chart(data, out / "wait-chart.png")
    breakdown_chart(data, out / "wait-breakdown.png")


if __name__ == "__main__":
    main()
