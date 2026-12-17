# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay natural WorldKV retrieval on CPU with the repository's Python environment.

Run from the repository root with ``python -m tools_wk.replay_retrieval --segments ...``.
Each JSONL row covers one chunk. Selections use chunk indices, and ``top``
entries use latent-frame starts, scores and yaw, as in the retrieval log.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import torch

from vllm_omni.diffusion.models.lingbot_world.actions import (
    LingBotCameraActionScript,
    integrate_lingbot_camera_actions,
    parse_lingbot_camera_action_script,
)
from vllm_omni.experimental.ar_diffusion import worldkv

CHUNK_FRAMES = 3


def parse_segments(segments: object) -> LingBotCameraActionScript:
    if not isinstance(segments, list):
        raise ValueError("segments must be a list of [chunk_count, per_frame_keys] pairs")
    chunks = []
    for segment in segments:
        if not isinstance(segment, list) or len(segment) != 2:
            raise ValueError("each segment must be a [chunk_count, per_frame_keys] pair")
        count, frames = segment
        if type(count) is not int or count < 0:
            raise ValueError("chunk_count must be a non-negative integer")
        if not isinstance(frames, list) or not all(isinstance(keys, (str, list)) for keys in frames):
            raise ValueError("per_frame_keys must be a list of held-key strings or lists")
        chunks.extend([[list(keys) for keys in frames]] * count)
    return parse_lingbot_camera_action_script(chunks, frames_per_chunk=CHUNK_FRAMES)


def chunk_poses(chunks: LingBotCameraActionScript) -> list[torch.Tensor]:
    poses = []
    tail, pitch = None, 0.0
    for actions in chunks:
        trajectory, pitch = integrate_lingbot_camera_actions(
            actions, width=832, height=480, initial_pose=tail, initial_pitch=pitch
        )
        poses.append(trajectory.poses)
        tail = trajectory.poses[-1].clone()
    return poses


def replay(poses: list[torch.Tensor], *, fixed: bool, chunk: bool = False) -> list[dict[str, Any]]:
    # One row per latent frame and one layer preserve the budget in frame units.
    rows = torch.zeros((1, CHUNK_FRAMES, 1, 1), device="cpu")
    pose_bytes = poses[0][CHUNK_FRAMES // 2].double().nbytes
    chunk_bytes = 2 * rows.nbytes + pose_bytes * (1 + (CHUNK_FRAMES if chunk else 0))
    config = worldkv.WorldKVConfig(
        window_frames=18, sink_frames=9, retrieval_frames=3, bank_bytes=len(poses) * chunk_bytes
    )
    with TemporaryDirectory() as directory:
        path = Path(directory) / "retrieval.jsonl"
        # The real retrieval log supplies the ranking and selected chunks.
        with patch.multiple(
            worldkv,
            _FIXED_POSE_SCORE=fixed,
            CHUNK_POSE_SCORE=chunk,
            _RETRIEVAL_LOG=path,
            _FORCE_RETRIEVE=(),
            _TIME_REMAP_FROM=None,
            _ATTN_PROBE=None,
            _ATTN_PROBE_LAYERS=frozenset(),
        ):
            memory = worldkv.WorldKV(config, num_layers=1, tokens_per_frame=1)
            try:
                for index, frame_poses in enumerate(poses):
                    memory.set_pose(frame_poses[CHUNK_FRAMES // 2], frame_poses=frame_poses if chunk else None)
                    with memory.forward(index * CHUNK_FRAMES, CHUNK_FRAMES, commit=True):
                        memory.assemble(0, rows, rows, rows)
            finally:
                memory.close()
        return [json.loads(line) for line in path.read_text().splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", required=True, help='JSON such as [[2,["","","wl"]]]')
    parser.add_argument(
        "--top", type=int, choices=(3, 6), default=3, help="use 6 to compare the full recorded top field"
    )
    args = parser.parse_args()
    try:
        poses = chunk_poses(parse_segments(json.loads(args.segments)))
    except ValueError as exc:
        parser.error(str(exc))
    results = (
        replay(poses, fixed=False),
        replay(poses, fixed=True),
        replay(poses, fixed=False, chunk=True),
    )
    for index, (old, fixed, chunk) in enumerate(zip(*results, strict=True)):
        record = {"chunk": index, "next_frame": old["next_frame"], "candidates": old["candidates"]}
        for name, result in (("old", old), ("fixed", fixed), ("chunk_score", chunk)):
            selected = result["selected"]
            record[name] = {
                "selected_chunk": selected[0] // CHUNK_FRAMES if selected else None,
                "top": result["top"][: args.top],
            }
        print(json.dumps(record))


if __name__ == "__main__":
    main()
