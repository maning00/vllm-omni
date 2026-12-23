#!/usr/bin/env python3
"""Compare G16 latent digests and measure each decoded video from demo_e2e.py.

Report first-visit and revisit SIFT inliers, still-frame changes, and adjacent-frame
differences at and within chunks 26-33. Return times come from the schedule.
Usage: python3 demo_analyze.py <umbp run dir> <nostore run dir> <out dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from demo_render import leading_identical_chunks

sys.path.insert(0, "/data/wk_runs")
import revisit_analyze as ra  # noqa: E402

fr = lambda c: 9 + 12 * c - 1  # noqa: E731  last video frame of chunk c
f0 = lambda c: 9 + 12 * (c - 1)  # noqa: E731  first video frame of chunk c


def small(x):
    return cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (208, 120), interpolation=cv2.INTER_AREA).astype(np.float32)


def measure(v: np.ndarray) -> dict:
    g = [small(x) for x in v]
    d = np.array([0.0] + [float(np.abs(g[i] - g[i - 1]).mean()) for i in range(1, len(g))])
    still = list(range(f0(31) + 4, fr(33) + 1))
    diffs = d[f0(26) : fr(33) + 1].reshape(8, 12)
    return {
        "boundary_diffs_26_33": diffs[:, 0].round(2).tolist(),
        "within_chunk_max_26_33": round(float(diffs[:, 1:].max()), 2),
        "revisit_vs_14": [ra.compare(v[fr(14)], v[fr(c)])["inliers"] for c in (30, 31, 32, 33)],
        "ceiling_13_vs_14": ra.compare(v[fr(14)], v[fr(13)])["inliers"],
        "revisit_still_max_diff": round(float(d[still].max()), 2),
        "first_visit_still_max_diff": round(float(d[f0(13) + 4:fr(14) + 1].max()), 2),
    }


def main() -> None:
    runs = {"umbp": Path(sys.argv[1]), "nostore": Path(sys.argv[2])}
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    reports = {arm: json.loads((d / "report.json").read_text()) for arm, d in runs.items()}
    users = reports["umbp"]["inputs"]["users"]
    result = {"summary": {arm: r.get("summary") for arm, r in reports.items()}, "users": {}}
    for u in users:
        uid = u["id"]
        image = Path(u["image"])
        name = image.stem if image.parent.name == "scenes" else image.parent.name
        result["users"][uid] = {
            "scene": f"{name} s{u['seed']}",
            "leading_identical_chunks": leading_identical_chunks(
                reports["umbp"]["events"], reports["nostore"]["events"], uid
            ),
        }
        for arm in reports:
            path = runs[arm] / uid / "video.mp4"
            if not path.exists():
                continue
            result["users"][uid][arm] = measure(np.stack(imageio.mimread(path, memtest=False)))
            turns = [t for t in reports[arm]["schedule"] if t["user"] == uid and t["first"] > 0]
            result["users"][uid][arm]["return_first_new_chunk_s"] = [round(t["first_new_chunk_s"], 2) for t in turns]
        print(uid, json.dumps(result["users"][uid]), flush=True)
    (out / "demo.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
