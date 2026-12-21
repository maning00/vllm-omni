#!/usr/bin/env python3
"""Evidence 06: static chart of user A's wait for its next new chunk on each return, UMBP vs no KV store (PIL only).

usage: python3 demo_chart.py <umbp run dir> <none run dir> <out.png>
Palette: dataviz reference categorical slots 1-2 (light), validated defaults; text in text inks; one y-axis from 0.
"""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, "/data/wk_runs")
from wk_videos import font  # noqa: E402

SERIES = {"umbp": ("#257de0", "KV store in UMBP"), "none": ("#f47230", "No KV store (native)")}
TEXT, MUTED, GRID, BAND, SURFACE = "#191919", "#666666", "#e6e6e6", "#f4f4f4", "#ffffff"
W, H = 1600, 880
L, R, T, B = 110, 330, 160, 120  # plot margins


def turns(run: Path, user: str = "A"):
    report = json.loads((run / "report.json").read_text())
    rows = [t for t in report["schedule"] if t["user"] == user and t["first"] > 0]
    # A return "needs recovery" when A was evicted since its last turn: UMBP restores it, native replays history.
    restored = {(e["round"], e["chunk"]) for e in report["events"] if e["user"] == user and e.get("restored") == user}
    return [{"x": t["first"], "y": t["first_new_chunk_s"], "replayed": t["replayed"],
             "shared": t["replayed"] > 0 or (t["round"], t["first"]) in restored} for t in rows]


def main() -> None:
    data = {"umbp": turns(Path(sys.argv[1])), "none": turns(Path(sys.argv[2]))}
    out = Path(sys.argv[3])
    ymax = max(r["y"] for rows in data.values() for r in rows)
    step = 10 if ymax > 40 else 5
    ytop = step * (int(ymax // step) + 1)
    x0, x1 = 0, 36
    px = lambda x: L + (x - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    py = lambda y: H - B - y / ytop * (H - T - B)  # noqa: E731
    img = Image.new("RGB", (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((L, 40), "User A: wait for its next new chunk each time it gets the GPU back", fill=TEXT, font=font(30))
    d.text((L, 80), "7 users share one MI355X (1 resident session with WorldKV, 2 without). LingBot-World 14B, 480p.",
           fill=MUTED, font=font(20))
    solo = [r["x"] for r in data["umbp"] if not r["shared"]]
    if solo:
        d.rectangle((px(min(solo) - 1.5), T, px(max(solo) + 1.5), H - B), fill=BAND)
    for y in range(0, ytop + 1, step):
        d.line((L, py(y), W - R, py(y)), fill=GRID, width=1)
        d.text((L - 14, py(y)), f"{y}", fill=MUTED, font=font(18), anchor="rm")
    if solo:
        cx, top = px((min(solo) + max(solo)) / 2), py(ytop * 0.42)
        d.rectangle((cx - 72, top - 6, cx + 72, top + 72), fill=BAND)
        d.text((cx, top), "A was not\nevicted since\nits last turn", fill=MUTED, font=font(18), anchor="ma", align="center")
    for x in range(0, x1 + 1, 3):
        d.text((px(x), H - B + 14), f"{x}", fill=MUTED, font=font(18), anchor="ma")
    d.line((L, H - B, W - R, H - B), fill=MUTED, width=2)
    d.text(((L + W - R) / 2, H - 50), "A's history length when it gets the GPU back (chunks)", fill=TEXT, font=font(20),
           anchor="mm")
    d.text((L - 14, T - 22), "seconds", fill=TEXT, font=font(20), anchor="rs")
    xr = px(21)
    for yy in range(T, H - B, 12):
        d.line((xr, yy, xr, yy + 6), fill=MUTED, width=2)
    d.text((xr + 10, py(ytop * 0.55)), "A returns after\n3 inactive rounds", fill=MUTED, font=font(18))
    for arm, rows in data.items():
        color, name = SERIES[arm]
        pts = [(px(r["x"]), py(r["y"])) for r in rows]
        d.line(pts, fill=color, width=3, joint="curve")
        for x, y in pts:
            d.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color, outline=SURFACE, width=3)
        ys = [r["y"] for r in rows if r["shared"]]
        label = f"{name}\n{min(ys):.1f}-{max(ys):.1f} s" if arm == "umbp" else f"{name}\nup to {max(ys):.0f} s"
        ly = T + 20 + (0 if arm == "umbp" else 90)
        d.line((W - R + 30, ly + 12, W - R + 70, ly + 12), fill=color, width=3)
        d.ellipse((W - R + 42, ly + 4, W - R + 58, ly + 20), fill=color, outline=SURFACE, width=3)
        d.text((W - R + 82, ly), label, fill=TEXT, font=font(19))
        if arm == "none":
            peak = max(rows, key=lambda r: r["y"])
            d.text((px(peak["x"]), py(peak["y"]) - 16), f"replays {peak['replayed']} chunks first", fill=MUTED,
                   font=font(18), anchor="md")
    img.save(out)
    print(json.dumps(data))


if __name__ == "__main__":
    main()
