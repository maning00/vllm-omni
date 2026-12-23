#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Render G16 videos and return waits from demo_e2e.py runs, without running inference."""

from __future__ import annotations

import argparse
import json
import math
import sys
from bisect import bisect_right
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

FPS = 16
CHUNKS = 34
FRAMES = 9 + 12 * (CHUNKS - 1)
SIZE = (1664, 720)
TITLES = {"umbp": "With KV store (UMBP)", "nostore": "Without KV store"}
BG, PANEL, WHITE, MUTED = "#0b1220", "#142238", "#f4f8ff", "#afc2da"
MINT, AMBER, BLUE = "#65efd0", "#ffca73", "#85bdff"
ACCENT = {"umbp": MINT, "nostore": AMBER}


def leading_identical_chunks(left, right, user):
    a, b = ([e["digest"] for e in events if e["user"] == user and not e["replay"]] for events in (left, right))
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def chunk_of(frame):
    return 0 if frame < 9 else 1 + (frame - 9) // 12


def phase(chunk):
    for last, label in (
        (7, "Stationary at start"),
        (12, "Turning right to A"),
        (14, "First visit to A"),
        (19, "Turning right to B"),
        (25, "Looking at B"),
        (30, "Turning back to A"),
        (33, "Back at A"),
    ):
        if chunk <= last:
            return label


@dataclass
class State:
    user: str
    action: str
    replay: int = 0


class Timeline:
    """Piecewise GPU activity and the earliest display time of each user's frames."""

    def __init__(self, root, arm):
        self.root = root
        self.arm = arm
        report = json.loads((root / "report.json").read_text())
        if report["mode"] != arm:
            raise ValueError(f"expected mode {arm}, got {report['mode']}")
        self.users = {s["id"]: s for s in report["inputs"]["users"]}
        self.schedule = report["schedule"]
        self.summary = report["summary"]
        self.frames = {u: [] for u in self.users}
        self.ends = []
        self.states = []
        self.finished = {}
        self.events = report["events"]
        self.build(report["events"])

    def build(self, events):
        t = raw = 0.0
        pos = 0

        def until(end, action, replay=0):
            nonlocal t
            if end > t:
                self.states.append(State(user, action, replay))
                self.ends.append(end)
                t = end

        for turn in self.schedule:
            user, rnd = turn["user"], turn["round"]
            if user == "A" and turn["first"] == 21:
                self.pause = (away_start, t)
            start = t
            reset = turn.get("reset_s", 0)
            raw += reset
            until(t + reset, "Preparing to replay old chunks")
            first, count = turn["first"], turn["replayed"]
            for i in range(count + turn["new"]):
                e = events[pos]
                pos += 1
                chunk = first - count + i
                if (e["user"], e["round"], e["chunk"], e["replay"]) != (user, rnd, chunk, i < count):
                    raise ValueError(f"schedule mismatch at event {pos}")
                seconds = e["seconds"]
                raw += seconds
                end = t + seconds
                # next_chunk() excludes event submission. Anchor the first return to the turn timer.
                if i == count:
                    end = max(end, start + turn["first_new_chunk_s"])
                # The runner parks the victim, then restores the incoming session inside this tick.
                if e.get("parked"):
                    until(min(end, t + e["park_s"]), f"Moving user {e['parked']}'s KV to UMBP")
                if e.get("restored"):
                    until(min(end, t + e["restore_s"]), f"Restoring {user}'s KV from UMBP")
                if e["replay"]:
                    until(end, f"Replaying old chunk {i + 1} of {count}, no new video yet", i + 1)
                    continue
                until(end, f"Generating chunk {chunk + 1} of {CHUNKS}")
                if chunk == CHUNKS - 1:
                    self.finished[user] = end
                times = self.frames[user]
                if len(times) != (0 if chunk == 0 else 9 + 12 * (chunk - 1)):
                    raise ValueError(f"unexpected chunk {chunk} for {user}")
                # A stall consumes no future playback time. Never skip ahead after waiting.
                play = max(end, times[-1] + 1 / FPS) if times else end
                times.extend(play + j / FPS for j in range(9 if chunk == 0 else 12))
            until(start + turn["seconds"], "Saving the new chunk")
            if user == "A" and first + turn["new"] == 21:
                away_start = t

        if pos != len(events) or not self.frames or any(len(v) != FRAMES for v in self.frames.values()):
            raise ValueError("incomplete G16 schedule or events")
        wall = self.summary["main_wall_s"]
        self.duration = max(wall, t, max(v[-1] + 1 / FPS for v in self.frames.values()))
        print(
            f"{self.arm}: ticks + resets {raw:.3f}s, turns {t:.3f}s, main_wall_s {wall:.3f}s (gap {wall - raw:+.3f}s)"
        )
        if abs(wall - raw) > max(1, wall * 0.01):
            print(f"Warning: {self.arm} tick total differs from main_wall_s by more than expected")

    def playback(self, user, t, previous):
        frame = bisect_right(self.frames[user], t) - 1
        # "live" keeps the picture bright: new frames are on screen, or this user's next chunk is being generated.
        live = frame > previous
        if t >= self.finished[user]:
            minutes, seconds = divmod(round(self.finished[user]), 60)
            return frame, True, f"Finished at {minutes:02d}:{seconds:02d}", 0
        if user == "A" and self.pause[0] <= t < self.pause[1]:
            return frame, live, "User A is away", 0
        i = bisect_right(self.ends, t)
        state = self.states[i]
        if state.user != user:
            return frame, live, f"Waiting for its turn: GPU is serving user {state.user}", 0
        if state.action.startswith(("Generating", "Saving")):
            live = True
        replay = 0
        if state.replay:
            replay = state.replay - (self.ends[i] - t) / (self.ends[i] - self.ends[i - 1])
        return frame, live, state.action, replay

    def waits(self):
        users = {u: [] for u in self.users}
        values = []
        # Count only returns after an eviction: UMBP restores the session, nostore replays its history.
        # Turns where the user stayed resident (the tail, once everyone else finished) are excluded.
        restored = {(e["user"], e["round"], e["chunk"]) for e in self.events if e.get("restored")}
        for turn in self.schedule:
            if turn["first"] > 0 and (turn["replayed"] or (turn["user"], turn["round"], turn["first"]) in restored):
                users[turn["user"]].append({k: turn[k] for k in ("round", "first", "first_new_chunk_s", "replayed")})
                values.append(turn["first_new_chunk_s"])
        median, p95 = np.percentile(values, [50, 95])
        return {
            "users": users,
            "summary": {"n": len(values), "median_s": float(median), "p95_s": float(p95), "max_s": max(values)},
        }


@cache
def face(size):
    from wk_videos import font

    return font(size)


def label(draw, x, y, text, size, color=WHITE, anchor="lm", width=None):
    while width and draw.textlength(text, font=face(size)) > width and size > 10:
        size -= 1
    draw.text((x, y), text, font=face(size), fill=color, anchor=anchor)


def credits(runs, user):
    sources = {}
    examples = False
    for run in runs:
        script = run.users[user]
        path = Path(script.get("source_image") or script["image"])
        if str(path).startswith(("/data/repo/examples/", "/data/wk_scenes/04/")):
            examples = True
        else:
            sources[path.stem] = None
    if sources:
        catalog = json.loads(Path("/demo/scenes/sources.json").read_text())
        sources = {key: catalog[key] for key in sources}
    image = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(image)
    label(draw, 54, 54, "Scene credits", 34, MINT)
    n = len(runs[0].users)
    left, right = (run.summary["resident_capacity"] for run in runs)
    resident = str(left) if left == right else f"{TITLES['umbp']} {left}, {TITLES['nostore']} {right}"
    label(draw, 54, 110, f"LingBot-World 14B, 480p, one MI355X GPU   /   {n} users   /   Resident sessions {resident}",
          24, width=1556)
    y = 176
    if examples:
        label(draw, 54, y, "LingBot-World examples", 24)
        y += 54
    for key, src in sources.items():
        label(draw, 54, y, f"{key.title()}   /   {src['artist']}   /   {src['license']}", 24)
        label(draw, 54, y + 32, src["page"], 20, MUTED, width=1556)
        y += 78
    if sources:
        label(draw, 54, 528, "Scene photos adapted into generated video with LingBot-World.", 20, MINT)
        licenses = sorted({src["license"].split()[-1] for src in sources.values() if "BY-SA" in src["license"]})
        label(draw, 54, 565, "     ".join(f"https://creativecommons.org/licenses/by-sa/{v}/" for v in licenses), 19)
    return image


def header(draw, x, arm, line, highlight=False):
    draw.rectangle((x, 0, x + 831, 4), ACCENT[arm])
    label(draw, x + 20, 27, TITLES[arm], 25, ACCENT[arm])
    label(draw, x + 20, 60, line, 22, MINT if highlight else WHITE)


def consistency(runs, videos, user):
    identical = leading_identical_chunks(runs[0].events, runs[1].events, user)
    refs = {}
    for f in range(FRAMES):
        canvas = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(canvas)
        c = chunk_of(f)
        for x, run in zip((0, 832), runs):
            frame = videos[run.arm](f)
            header(draw, x, run.arm, f"User {user}    /    Chunk {c + 1} of {CHUNKS}    /    {phase(c)}", c >= 31)
            canvas.paste(frame, (x, 80))
            if f == 9 + 12 * 14 - 1:
                refs[run.arm] = frame.resize((260, 150))
            if 26 <= c <= 33:
                left = x + 556
                draw.rectangle((left - 2, 94, left + 261, 278), BG, outline=ACCENT[run.arm], width=2)
                canvas.paste(refs[run.arm], (left, 96))
                label(draw, left + 130, 261, "first visit to A", 17, WHITE, "mm", width=250)
        if c < identical:
            label(draw, 832, 620, "Both runs are identical up to here (same seed, same pipeline)", 29, WHITE, "mm")
        else:
            label(draw, 416, 620, "Reads the KV of this view back from UMBP", 26, WHITE, "mm", width=792)
            label(draw, 1248, 620, "This view has left the GPU window; nothing to read back",
                  26, WHITE, "mm", width=792)
        label(draw, 832, 686, "Frames aligned by generation progress, not wall-clock time", 19, MUTED, "mm")
        yield canvas


def clock(t, speed):
    minutes, seconds = divmod(round(t, 1), 60)
    return f"{int(minutes):02d}:{seconds:04.1f}   /   {speed:g}×"


def wallclock_times(runs, speed, speed_after):
    """Wall-clock sample times: `speed` until the first arm finishes, then `speed_after` (if given)."""
    duration = max(run.duration for run in runs)
    switch = min(run.duration for run in runs) if speed_after else duration
    t = 0.0
    while t < duration:
        current = speed if t < switch else speed_after
        yield t, current
        t += current / FPS
    yield duration, speed_after or speed


def wallclock(runs, videos, user, speed, speed_after=None):
    previous = {run.arm: -1 for run in runs}
    for t, current in wallclock_times(runs, speed, speed_after):
        canvas = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(canvas)
        for x, run in zip((0, 832), runs):
            f, live, status, replay = run.playback(user, t, previous[run.arm])
            previous[run.arm] = f
            header(draw, x, run.arm, f"User {user}")
            label(draw, x + 812, 60, clock(min(t, run.duration), current), 22, WHITE, "rm")
            if f < 0:
                draw.rectangle((x, 80, x + 831, 559), PANEL)
                label(draw, x + 416, 320, "No frames yet", 26, MUTED, "mm")
            else:
                frame = videos[run.arm](f)
                if not live:
                    frame = ImageEnhance.Brightness(frame).enhance(0.45)
                canvas.paste(frame, (x, 80))
                if not live:
                    label(draw, x + 20, 531, "last frame", 23)

            label(draw, x + 20, 600, status, 30, AMBER if replay else WHITE, width=792)
            done = chunk_of(f) + 1 if f >= 0 else 0
            label(draw, x + 812, 649, f"{done} / {CHUNKS} chunks", 21, WHITE, "rm")
            bar = x + 20
            draw.rectangle((bar, 641, bar + 590, 657), PANEL)
            if done:
                draw.rectangle((bar, 641, bar + 590 * done / CHUNKS, 657), BLUE)
            if replay:
                draw.rectangle((bar, 641, bar + 590 * replay / CHUNKS, 657), AMBER)
        note = "" if current == speed else "    (sped up after the left run finished)"
        label(draw, 832, 691, f"Wall clock    /    {clock(t, current)}{note}", 20, MUTED, "mm")
        yield canvas


def open_video(stack, path):
    import imageio.v2 as imageio

    reader = stack.enter_context(
        imageio.get_reader(
            str(path),
            "ffmpeg",
            size=(832, 480),
            input_params=["-threads", "2"],
            output_params=["-threads", "1"],
        )
    )

    @lru_cache(maxsize=1)
    def frame_at(index):
        return Image.fromarray(reader.get_data(index))

    return frame_at


def render(path, kind, runs, user, speed, speed_after=None):
    paths = {run.arm: run.root / user / "video.mp4" for run in runs}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        print(f"Skipping {path.name}, missing {', '.join(missing)}")
        return

    import imageio.v2 as imageio

    print(f"Rendering {path}", flush=True)
    tmp = path.with_suffix(".part.mp4")
    try:
        card = credits(runs, user)
        with ExitStack() as stack:
            videos = {key: open_video(stack, p) for key, p in paths.items()}
            frames = (
                consistency(runs, videos, user)
                if kind == "consistency"
                else wallclock(runs, videos, user, speed, speed_after)
            )
            with imageio.get_writer(
                str(tmp), fps=FPS, codec="libx264", quality=8, output_params=["-preset", "veryfast"]
            ) as writer:
                for canvas in frames:
                    writer.append_data(np.asarray(canvas))
                for _ in range(3 * FPS):
                    writer.append_data(np.asarray(card))
        tmp.replace(path)
    except (OSError, IndexError, KeyError, ValueError, RuntimeError) as exc:
        print(f"Skipping {path.name}: {exc}", file=sys.stderr)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--umbp", type=Path, required=True)
    parser.add_argument("--nostore", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--user", default="A")
    parser.add_argument("--speed", type=float, default=8)
    parser.add_argument("--speed-after", type=float, help="wall-clock speed after the faster arm finishes")
    parser.add_argument("--only", choices=("consistency", "wallclock", "waits"))
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")
    sys.path.insert(0, "/data/wk_runs")
    args.out.mkdir(parents=True, exist_ok=True)
    runs = []
    for arm, root in (("umbp", args.umbp), ("nostore", args.nostore)):
        try:
            runs.append(Timeline(root, arm))
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            print(f"Skipping {arm}, missing or incomplete report at {root}: {exc}")
    if not runs:
        return
    if args.only in (None, "waits"):
        waits = {run.arm: run.waits() for run in runs}
        path = args.out / "waits.json"
        path.write_text(json.dumps(waits, indent=2) + "\n")
        print(f"Wrote {path}")
    if args.only in (None, "consistency", "wallclock"):
        if len(runs) < 2 or any(args.user not in run.users for run in runs):
            print(f"Skipping comparison, need both runs for user {args.user}")
        else:
            for kind, name in (("consistency", f"{args.user}-consistency"), ("wallclock", f"wallclock-{args.user}")):
                if args.only in (None, kind):
                    render(args.out / f"{name}.mp4", kind, runs, args.user, args.speed, args.speed_after)


if __name__ == "__main__":
    main()
