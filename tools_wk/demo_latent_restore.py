#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""How long does an evicted user wait when only the clean latents were kept? One user, no KV store.

The user generates 27 blocks once. Then, for each pause point and arm, another session evicts them and they
return to that point: ``replay`` regenerates everything, ``full`` rebuilds the KV of every past block from its
latents, ``window`` rebuilds only the blocks still in the window. Three new blocks follow and are compared with
the uninterrupted run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from contextlib import AsyncExitStack
from pathlib import Path

from demo_e2e import MODEL, RECIPE, User, deploy_config, latent_digest

LAST = 27
PAUSES = (18, 24)
ARMS = ("replay", "full", "window")


async def run(user: User, other: User, params: dict, out: Path, repeats: int, report: dict) -> None:
    import torch

    def save(latent, name: str):
        latent = latent.detach().contiguous().cpu()
        torch.save(latent, out / f"{name}.pt")
        return latent

    params["worldkv_demo_log"] = True
    reference = []
    for c in range(LAST):
        latent, _, stats = await user.tick(c)
        reference.append(save(latent, f"ref_{c:03d}"))
        report["reference"].append({"chunk": c, "digest": latent_digest(reference[-1]), "seconds": stats["seconds"]})
    params["worldkv_demo_log"] = False

    # Five past blocks are exactly the window, so here "window" must reproduce the original bytes.
    plan = [(0, 5, "window")] + [(r, k, arm) for r in range(repeats) for k in PAUSES for arm in ARMS]
    for repeat, k, arm in plan:
        await other.reset()
        _, _, stats = await other.tick(0)
        if stats.get("evicted") != user.sid:
            raise RuntimeError(f"Expected {user.sid} to be evicted: {stats}")
        start = time.perf_counter()
        first = k
        if arm == "replay":
            await user.reset()
            first = 0
        else:
            user.session._chunk_index = k  # Rewind the client cursor; the worker restores its state from the log.
            params["worldkv_demo_rebuild"] = arm
        row = {"repeat": repeat, "pause": k, "arm": arm, "chunks": []}
        for c in range(first, k + 3):
            latent, end, stats = await user.tick(c)
            params["worldkv_demo_rebuild"] = None
            if c == k:
                row["wait_s"] = end - start
                row["first_block_tick_s"] = stats["seconds"]
                row["rebuild"] = stats.get("rebuild")
            if c >= k:
                latent = save(latent, f"{arm}_{k}_{repeat}_{c:03d}")
                delta = (latent - reference[c]).double()
                row["chunks"].append(
                    {
                        "chunk": c,
                        "seconds": stats["seconds"],
                        "identical": latent_digest(latent) == report["reference"][c]["digest"],
                        "relative_l2": (delta.norm() / reference[c].double().norm()).item(),
                    }
                )
        report["returns"].append(row)
        print(json.dumps(row), flush=True)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    inputs = json.loads(args.users.read_text())
    script = inputs["users"][0]
    actions = inputs[script["actions"]]
    for name in RECIPE:
        os.environ.pop(name, None)
    args.out.mkdir(parents=True)
    deploy = args.out / "deploy.yaml"
    deploy.write_text(json.dumps(deploy_config("nostore", 1, False), indent=2) + "\n")
    report = {"user": script, "reference": [], "returns": []}

    from vllm_omni.entrypoints.async_omni import AsyncOmni

    engine = AsyncOmni(
        model=MODEL,
        deploy_config=str(deploy),
        engine_backend="vllm_omni.experimental.ar_diffusion.engine.ARDiffusionEngine",
        max_num_seqs=1,
    )
    try:
        async with AsyncExitStack() as stack:
            user, other = (User(engine, {**script, "id": sid}, actions) for sid in ("A", "X"))
            for u in (user, other):
                await u.open()
                stack.push_async_callback(u.manager.close_session, u.sid)
            await run(user, other, user.extra_args, args.out, args.repeats, report)
    finally:
        engine.shutdown()
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for k in PAUSES:
        for arm in ARMS:
            rows = [r for r in report["returns"] if (r["pause"], r["arm"]) == (k, arm)]
            waits = [round(r["wait_s"], 2) for r in rows]
            same = sum(c["identical"] for r in rows for c in r["chunks"])
            print(k, arm, "median", statistics.median(waits), waits, f"identical {same}/{3 * len(rows)}")


if __name__ == "__main__":
    asyncio.run(main())
