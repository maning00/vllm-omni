#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Decode the blocks after a window-only rebuild next to the uninterrupted run. usage: demo_latent_compare.py RUN"""

import json
import sys
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan
from PIL import Image, ImageDraw

from demo_e2e import MODEL

run = Path(sys.argv[1])


def load(names):
    return torch.cat([torch.load(run / f"{n}.pt", weights_only=True).float()[0] for n in names], dim=1)


@torch.no_grad()
def decode(z):
    x = vae.decode(z.unsqueeze(0).to("cuda") * std + mean).sample[0]
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu()


vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
vae = vae.to("cuda").eval()
mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, -1, 1, 1, 1)
std = torch.tensor(vae.config.latents_std, device="cuda").view(1, -1, 1, 1, 1)
out = {}
for k in (18, 24):
    past = [f"ref_{c:03d}" for c in range(k)]
    new = range(k, k + 3)
    ref = decode(load(past + [f"ref_{c:03d}" for c in new]))[-36:]
    win = decode(load(past + [f"window_{k}_0_{c:03d}" for c in new]))[-36:]
    mse = ((ref.float() - win.float()) ** 2).mean(dim=(1, 2, 3))
    step = ((ref[1:].float() - ref[:-1].float()) ** 2).mean(dim=(1, 2, 3))  # Scale: normal frame-to-frame change.
    psnr = lambda m: (10 * torch.log10(255**2 / m.clamp_min(1e-9))).tolist()
    out[k] = {"psnr": psnr(mse), "adjacent_frame_psnr": psnr(step)}
    picks = (0, 11, 23, 35)
    sheet = Image.new("RGB", (416 * len(picks), 2 * 264), "white")
    for row, (name, video) in enumerate((("uninterrupted", ref), ("window-only rebuild", win))):
        for col, f in enumerate(picks):
            sheet.paste(Image.fromarray(video[f].numpy()).resize((416, 240)), (416 * col, 264 * row + 24))
            label = f"{name}, block {k} + frame {f}"
            ImageDraw.Draw(sheet).text((416 * col + 4, 264 * row + 6), label, fill="black")
    sheet.save(run / f"window_{k}.png")
(run / "compare.json").write_text(json.dumps(out, indent=2) + "\n")
for k, v in out.items():
    print(k, {n: [round(x, 1) for x in p[::5]] for n, p in v.items()})
