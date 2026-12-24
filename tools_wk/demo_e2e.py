#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""LingBot G16 demo. One engine, one session manager per user, sequential ticks."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
from contextlib import AsyncExitStack
from pathlib import Path

MODEL = "/data/models/lingbot-world-v2-14b-causal-fast-diffusers"
CAMERA_SCHEMA = "lingbot.camera_actions.v1"
GIB = 1 << 30
RECIPE = {
    "WORLDKV_POSE_SCORE": "chunk",
    "WORLDKV_TIME_REMAP_FROM": "78",
    "WORLDKV_RETRIEVED_LOGIT_BIAS": "1.3862943611198906",
    # Same frame as the time remap / boost: no retrieval before the turn back, so the first visit matches native.
    "WORLDKV_RETRIEVE_FROM": "78",
}


def deploy_config(mode: str, n: int, normal_pages: bool) -> dict:
    kv = {"gpu_memory_fraction": 0.6, "warmup_cudagraph": False}
    model = {"ar_diffusion_height": 480, "ar_diffusion_width": 832, "ar_diffusion_kv_config": kv}
    if mode != "none":
        # nostore: the same WorldKV pipeline and window, but no KV outside the GPU (nothing banked, retrieved or parked).
        model["worldkv"] = {"window_frames": 18, "sink_frames": 9, "reuse_attention_kv": True}
    if mode == "umbp":
        model["worldkv"].update(
            {
                "storage": "umbp",
                "retrieval_frames": 3,
                "bank_bytes": 72 * GIB,
                "world_keep_ratio": 1.0,
                "prefetch_kv": False,
                "prefetch_bank_allocation": False,
                "layerwise_bank_copy": False,
            }
        )
        kv["session_park"] = {
            "enabled": True,
            "backend": "umbp",
            "max_bytes": 20 * max(n - 1, 1) * GIB,
            "umbp": {
                "dram_bytes": max(128, 100 * n + 20) * GIB,
                "page_size": 2**21,
                "use_hugepages": not normal_pages,
            },
        }
    stage = {
        "stage_id": 0,
        "devices": "0",
        "max_num_seqs": 1,
        "enforce_eager": True,
        "model_class_name": "LingBotWorldCausalDMDPipeline",
        "diffusion_model_runner_cls": "vllm_omni.experimental.ar_diffusion.runner.ARDiffusionModelRunner",
        "step_execution": False,
        "streaming_output": False,
        "default_sampling_params": {
            "num_inference_steps": 4,
            "output_type": "latent",
            "extra_args": {"flow_shift": 5.0},
        },
        "model_config": model,
    }
    return {
        "pipeline": "lingbot_world",
        "async_chunk": False,
        "distributed_executor_backend": "mp",
        "dtype": "bfloat16",
        "stages": [stage],
    }


def latent_digest(t) -> dict:
    import torch

    t = t.detach().contiguous().cpu()
    raw = t.view(torch.uint8) if t.dtype != torch.uint8 else t
    return {"dtype": str(t.dtype), "shape": list(t.shape), "sha256": hashlib.sha256(raw.numpy().tobytes()).hexdigest()}


class User:
    def __init__(self, engine, script: dict, actions: list) -> None:
        from vllm_omni.diffusion.models.lingbot_world.actions import LingBotCameraControlReducer
        from vllm_omni.experimental.ar_diffusion.consumer import ARDiffusionOmniTickConsumer
        from vllm_omni.experimental.ar_diffusion.session import ARDiffusionSessionManager, ARDiffusionWorkerLifecycle
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams

        self.sid = script["id"]
        self.script = script
        self.actions = actions
        self.next_event = 1
        self.next_chunk = 0  # New chunks only. Replay never advances this cursor.
        self.session = None
        sampling = OmniDiffusionSamplingParams(
            height=480,
            width=832,
            num_frames=9,
            max_sequence_length=512,
            seed=script["seed"],
            output_type="latent",
            extra_args={"flow_shift": 5.0, "worldkv_demo_stats": True},
        )
        self.extra_args = sampling.extra_args  # Read again for every tick.
        consumer = ARDiffusionOmniTickConsumer(
            engine,
            prompt_provider=lambda tick: {"prompt": tick.prompt, "multi_modal_data": {"image": script["image"]}},
            sampling_params_list=[sampling],
            diffusion_stage_id=0,
        )
        self.manager = ARDiffusionSessionManager(
            tick_consumer=consumer,
            lifecycle=ARDiffusionWorkerLifecycle(engine, stage_ids=[0], timeout=600.0),
            max_pending_events=32,
            control_reducer_factory=LingBotCameraControlReducer,
        )

    async def open(self):
        self.session = await self.manager.create_session(self.sid)

    async def reset(self):
        await self.session.reset()  # Keep event IDs increasing across resets.

    async def tick(self, c: int):
        from vllm_omni.experimental.ar_diffusion.session import ARDiffusionSessionEvent
        from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionControlInput

        control = ARDiffusionControlInput(
            track="camera", schema=CAMERA_SCHEMA, data={"mode": "script", "frames": self.actions[c]}
        )
        event = ARDiffusionSessionEvent(
            event_id=self.next_event, prompt=self.script["prompt"] if c == 0 else None, controls=(control,)
        )
        await self.session.accept_event(event)
        self.next_event += 1
        start = time.perf_counter()
        result = await self.session.next_chunk()
        latent = result.images[0]
        end = time.perf_counter()
        metadata = result.multimodal_output["metadata"]
        stats = dict(metadata["worldkv_demo"])
        if "worldkv_demo_rebuild" in metadata:
            stats["rebuild"] = metadata["worldkv_demo_rebuild"]
        return latent, end, {"event_id": event.event_id, "seconds": end - start, **stats}


async def run_schedule(users: list[User], out: Path, report: dict) -> None:
    import torch

    park = report["mode"] == "umbp"
    events = report["events"]
    lru = []
    capacity = None
    a_wait = None
    rnd = 0
    skip = 0
    started = time.perf_counter()
    while any(u.next_chunk < len(u.actions) for u in users):
        for user in users:
            sid, first = user.sid, user.next_chunk
            if first == len(user.actions):
                continue
            if sid == "A" and skip:
                skip -= 1
                continue
            stop = min(first + 3, len(user.actions))
            missed = first > 0 and sid not in lru
            replay = first if missed and not park else 0
            turn = {"round": rnd, "user": sid, "first": first, "new": stop - first, "replayed": replay}
            report["schedule"].append(turn)
            t0 = time.perf_counter()
            if replay:
                await user.reset()
                turn["reset_s"] = time.perf_counter() - t0
            for c in range(first - replay, stop):
                resident = sid in lru
                latent, returned, stats = await user.tick(c)
                if c == first:
                    turn["first_new_chunk_s"] = returned - t0
                    if sid == "A" and first == 21 and len(users) > 1:
                        a_wait = returned - t0
                event = {
                    "round": rnd,
                    "user": sid,
                    "chunk": c,
                    "replay": c < first,
                    "resident_before": resident,
                    **stats,
                }
                events.append(event)
                # Use the runner's startup resident_capacity, available from the first tick.
                if capacity is None:
                    capacity = stats["resident_capacity"]
                if resident:
                    lru.remove(sid)
                victim = lru.pop(0) if len(lru) >= capacity else None
                lru.append(sid)
                restored = sid if park and missed and c == first else None
                if (
                    stats["resident_capacity"] != capacity
                    or stats.get("evicted") != victim
                    or stats.get("parked") != (victim if park else None)
                    or stats.get("restored") != restored
                ):
                    raise RuntimeError(
                        f"Unexpected session transition: {event}, expected victim={victim}, restore={restored}"
                    )
                if c >= first:
                    lat = latent.detach().contiguous().cpu()
                    event["digest"] = latent_digest(lat)
                    torch.save(lat, out / sid / "latents" / f"chunk_{c:03d}.pt")
                    user.next_chunk += 1
            if sid == "A" and stop == 21 and len(users) > 1:
                skip = 3
            turn["seconds"] = time.perf_counter() - t0
            print(json.dumps(turn), flush=True)
        rnd += 1
    elapsed = time.perf_counter() - started
    new = sum(u.next_chunk for u in users)
    report["summary"] = {
        "resident_capacity": capacity,
        "main_wall_s": elapsed,
        "new_chunks": new,
        "new_chunks_per_s": new / elapsed,
        "replayed_chunks": len(events) - new,
        "a_return_wait_s": a_wait,
        "umbp_peak_bytes": max(e["umbp_peak_bytes"] for e in events),
        "park_s": sum(e.get("park_s", 0) for e in events),
        "restore_s": sum(e.get("restore_s", 0) for e in events),
        **{key: sum(key in e for e in events) for key in ("evicted", "parked", "restored")},
    }


def check_references(report: dict) -> None:
    import torch

    mismatches = []
    for script in report["inputs"]["users"]:
        reference = script.get(report["mode"])
        if not reference:
            continue
        for event in report["events"]:
            if event["user"] != script["id"] or event["replay"]:
                continue
            path = Path(reference) / "latents" / f"chunk_{event['chunk']:03d}.pt"
            expected = latent_digest(torch.load(path, map_location="cpu", weights_only=True))
            event["match"] = expected == event["digest"]
            if not event["match"]:
                mismatches.append([script["id"], event["chunk"]])
    report["summary"]["reference_mismatches"] = mismatches
    if mismatches:
        raise RuntimeError(f"Reference latent mismatch (user, chunk): {mismatches}")


def decode(out: Path, report: dict) -> None:
    # Same causal pass and encoding as kit/wk_videos.py, after engine shutdown.
    import imageio.v2 as imageio
    import torch
    from diffusers import AutoencoderKLWan

    with torch.no_grad():
        vae = (
            AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
            .to("cuda")
            .eval()
        )
        mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device="cuda").view(1, -1, 1, 1, 1)
        for script in report["inputs"]["users"]:
            folder = out / script["id"]
            latents = []
            for c in range(len(report["inputs"][script["actions"]])):
                z = torch.load(folder / "latents" / f"chunk_{c:03d}.pt", map_location="cpu", weights_only=True).float()
                latents.append(z[0] if z.ndim == 5 else z)
            z = torch.cat(latents, dim=1).unsqueeze(0).to("cuda") * std + mean
            x = vae.decode(z).sample[0]
            video = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
            imageio.mimwrite(folder / "video.mp4", video, fps=16, codec="libx264", quality=8, macro_block_size=8)
            del video, x


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("umbp", "nostore", "none"), required=True,
                        help="umbp / nostore: the same WorldKV pipeline with / without a KV store; none: native LingBot")
    parser.add_argument("--users", type=Path, default=Path(__file__).with_name("demo_users.json"))
    parser.add_argument("--limit", type=int, help="Use the first N users (1 for smoke)")
    parser.add_argument("--normal-pages", action="store_true")
    parser.add_argument("--retrieve-from", type=int, default=int(RECIPE["WORLDKV_RETRIEVE_FROM"]),
                        help="umbp mode: latent frame where retrieval starts (a large value = never retrieve)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--decode-only", action="store_true")
    args = parser.parse_args()
    out = args.out
    report_path = out / "report.json"
    if args.decode_only:
        decode(out, json.loads(report_path.read_text()))
        return
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    inputs = json.loads(args.users.read_text())
    scripts = inputs["users"] = inputs["users"][: args.limit]
    if not scripts or scripts[0]["id"] != "A" or len({s["id"] for s in scripts}) != len(scripts):
        parser.error("Expected distinct users starting with A")
    for script in scripts:
        if not script["id"].isalnum() or not Path(script["image"]).is_file():
            parser.error(f"Invalid user or missing image: {script['id']} {script['image']}")
        actions = inputs[script["actions"]]
        if len(actions) != 34 or any(len(frames) != 3 for frames in actions):
            parser.error("G16 requires 34 chunks of three frames")
    for name in (
        *RECIPE,
        "WORLDKV_ATTN_PROBE",
        "WORLDKV_TIME_REMAP_ZERO",
        "WORLDKV_RETRIEVED_REPEAT",
        "WORLDKV_FORCE_RETRIEVE",
        "WORLDKV_RETRIEVAL_LOG",
    ):
        os.environ.pop(name, None)
    if args.mode == "umbp":
        os.environ.update(RECIPE)
        os.environ["WORLDKV_RETRIEVE_FROM"] = str(args.retrieve_from)
    from PIL import Image

    from vllm_omni.entrypoints.async_omni import AsyncOmni

    out.mkdir(parents=True, exist_ok=True)
    for script in scripts:
        folder = out / script["id"]
        (folder / "latents").mkdir(parents=True)
        # Official 04 is 5472x3648, above LingBot's 4096**2 source pixel limit.
        # Keep the full composition, distinct from the cropped wk_scenes/04.
        with Image.open(script["image"]) as image:
            if image.width * image.height > 4096**2:
                image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                path = folder / "input.png"
                image.convert("RGB").save(path)
                script["source_image"] = script["image"]
                script["image"] = str(path.resolve())
    deploy = deploy_config(args.mode, len(scripts), args.normal_pages)
    deploy_path = out / "deploy.yaml"
    deploy_path.write_text(json.dumps(deploy, indent=2) + "\n")
    report = {
        "mode": args.mode,
        "inputs": inputs,
        "recipe": {**RECIPE, "WORLDKV_RETRIEVE_FROM": str(args.retrieve_from)} if args.mode == "umbp" else {},
        "events": [],
        "schedule": [],
    }
    engine = AsyncOmni(
        model=MODEL,
        deploy_config=str(deploy_path),
        engine_backend="vllm_omni.experimental.ar_diffusion.engine.ARDiffusionEngine",
        max_num_seqs=1,
    )
    try:
        try:
            async with AsyncExitStack() as stack:
                users = [User(engine, s, inputs[s["actions"]]) for s in scripts]
                for user in users:
                    await user.open()
                    stack.push_async_callback(user.manager.close_session, user.sid)
                await run_schedule(users, out, report)
        finally:
            engine.shutdown()
        check_references(report)
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"]), flush=True)
    if not args.no_video:
        decode(out, report)


if __name__ == "__main__":
    asyncio.run(main())
