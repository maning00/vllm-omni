#!/usr/bin/env python3
"""Evidence 06: revisit consistency and wait times for the UMBP demo runs (demo_e2e.py output).

Per user and arm, from the decoded video.mp4 (same frame indexing as evidence 05): SIFT + RANSAC inliers of the
revisit chunks 30-33 (last frame) against the first visit (chunk 14 last frame), the ceiling (chunk 13 vs 14), and the
largest adjacent-frame change while standing still at the revisit (chunks 31-33, from 4 frames after the stop) as a
pop-in check. Also renders the A side-by-side (UMBP | none) and an 8-user grid per arm.
usage: python3 demo_analyze.py <umbp run dir> <none run dir> <out dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "/data/wk_runs")
import revisit_analyze as ra  # noqa: E402
from wk_videos import FPS, font  # noqa: E402

PHASES = [(0, 7, "still at start"), (8, 12, "turning right to place A"), (13, 14, "first visit at A"),
          (15, 19, "turning right to B"), (20, 25, "looking at B"), (26, 30, "turning back to A"), (31, 33, "BACK AT A")]
ARMS = {"umbp": "KV store in UMBP (WorldKV + session park)", "none": "No KV store (native LingBot)"}
fr = lambda c: 9 + 12 * c - 1  # noqa: E731  last video frame of chunk c
f0 = lambda c: 9 + 12 * (c - 1)  # noqa: E731  first video frame of chunk c


def chunk_of(f: int) -> int:
    return 0 if f < 9 else (f - 9) // 12 + 1


def phase(c: int) -> str:
    return next(name for lo, hi, name in PHASES if lo <= c <= hi)


def small(x):
    return cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (208, 120), interpolation=cv2.INTER_AREA).astype(np.float32)


def measure(v: np.ndarray) -> dict:
    g = [small(x) for x in v]
    d = np.array([0.0] + [float(np.abs(g[i] - g[i - 1]).mean()) for i in range(1, len(g))])
    still = list(range(f0(31) + 4, fr(33) + 1))
    return {
        "revisit_vs_14": [ra.compare(v[fr(14)], v[fr(c)])["inliers"] for c in (30, 31, 32, 33)],
        "ceiling_13_vs_14": ra.compare(v[fr(14)], v[fr(13)])["inliers"],
        "revisit_still_max_diff": round(float(d[still].max()), 2),
        "first_visit_still_max_diff": round(float(d[f0(13) + 4:fr(14) + 1].max()), 2),
    }


def label(frame: np.ndarray, title: str, sub: str, highlight: bool, size: int = 18) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, img.width, size * 2 + 14), fill=(0, 0, 0))
    draw.text((8, 4), title, fill="white", font=font(size))
    draw.text((8, size + 8), sub, fill=(255, 220, 0) if highlight else (200, 200, 200), font=font(size - 2))
    return np.asarray(img)


def side_by_side(out: Path, vids: dict, user: str, scene: str) -> None:
    n = min(len(v) for v in vids.values())
    writer = imageio.get_writer(out / f"{user}-umbp-vs-none.mp4", fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    for f in range(n):
        c = chunk_of(f)
        sub = f"user {user} ({scene})   chunk {c}   {phase(c)}"
        tiles = [label(vids[arm][f], ARMS[arm], sub, c >= 31) for arm in ("umbp", "none")]
        writer.append_data(np.concatenate([tiles[0], np.zeros((tiles[0].shape[0], 8, 3), np.uint8), tiles[1]], 1))
    writer.close()


def grid(out: Path, arm: str, vids: dict, scenes: dict) -> None:
    users = list(vids)
    n = min(len(v) for v in vids.values())
    writer = imageio.get_writer(out / f"grid-{arm}.mp4", fps=FPS, codec="libx264", quality=7, macro_block_size=8)
    for f in range(n):
        c = chunk_of(f)
        tiles = [label(cv2.resize(vids[u][f], (416, 240), interpolation=cv2.INTER_AREA), f"user {u} ({scenes[u]})",
                       f"chunk {c}  {phase(c)}", c >= 31, size=13) for u in users]
        rows = [np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)]
        writer.append_data(np.concatenate(rows, 0))
    writer.close()


def main() -> None:
    runs = {"umbp": Path(sys.argv[1]), "none": Path(sys.argv[2])}
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    reports = {arm: json.loads((d / "report.json").read_text()) for arm, d in runs.items() if (d / "report.json").exists()}
    users = reports["umbp"]["inputs"]["users"]
    name = lambda u: Path(u["image"]).stem if Path(u["image"]).parent.name == "scenes" else Path(u["image"]).parent.name  # noqa: E731
    scenes = {u["id"]: f"{name(u)} s{u['seed']}" for u in users}
    result = {"summary": {arm: r.get("summary") for arm, r in reports.items()}, "users": {}}
    vids = {arm: {} for arm in reports}
    for u in users:
        uid = u["id"]
        result["users"][uid] = {"scene": scenes[uid]}
        for arm in reports:
            path = runs[arm] / uid / "video.mp4"
            if not path.exists():
                continue
            vids[arm][uid] = np.stack(imageio.mimread(path, memtest=False))
            result["users"][uid][arm] = measure(vids[arm][uid])
            turns = [t for t in reports[arm]["schedule"] if t["user"] == uid and t["first"] > 0]
            result["users"][uid][arm]["return_first_new_chunk_s"] = [round(t["first_new_chunk_s"], 2) for t in turns]
        print(uid, json.dumps(result["users"][uid]), flush=True)
    (out / "demo.json").write_text(json.dumps(result, indent=1) + "\n")
    for arm, v in vids.items():
        if len(v) == len(users):
            grid(out, arm, v, scenes)
    if all("A" in vids.get(arm, {}) for arm in ("umbp", "none")):
        side_by_side(out, {arm: vids[arm]["A"] for arm in ("umbp", "none")}, "A", scenes["A"])


if __name__ == "__main__":
    main()
