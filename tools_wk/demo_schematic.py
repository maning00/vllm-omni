#!/usr/bin/env python3
"""Evidence 06: one-slide schematic of where WorldKV keeps KV in the demo (PIL only).

usage: python3 demo_schematic.py <out.png>
Numbers are from the 7-user runs (evidence 06): chunk 3,833,856,000 B (3.57 GiB), window 5 chunks (17.85 GiB),
long-term memory FIFO 20 chunks (about 71 GiB) per user, UMBP peak 625 GiB, park 0.37 s, restore 0.36 s.
"""

import sys

from PIL import Image, ImageDraw

sys.path.insert(0, "/data/wk_runs")
from wk_videos import font  # noqa: E402

TEXT, MUTED, SURFACE, LINE = "#191919", "#666666", "#ffffff", "#9c9c9c"
BLUE, BLUE_L, ORANGE_L, GREY_L = "#257de0", "#dce9fa", "#fde3d6", "#f2f2f2"


def box(d, xy, fill, title, lines, outline=LINE):
    d.rounded_rectangle(xy, 14, fill=fill, outline=outline, width=2)
    x0, y0 = xy[0] + 22, xy[1] + 18
    d.text((x0, y0), title, fill=TEXT, font=font(24))
    for i, line in enumerate(lines):
        d.text((x0, y0 + 40 + i * 30), line, fill=MUTED, font=font(19))


def arrow(d, a, b, label, above=True):
    d.line((*a, *b), fill=BLUE, width=4)
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = max(1.0, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / n, dy / n
    tip = [b, (b[0] - 16 * ux + 9 * uy, b[1] - 16 * uy - 9 * ux), (b[0] - 16 * ux - 9 * uy, b[1] - 16 * uy + 9 * ux)]
    d.polygon(tip, fill=BLUE)
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    d.text((mx, my + (-14 if above else 14)), label, fill=TEXT, font=font(18), anchor="md" if above else "ma")


def main() -> None:
    img = Image.new("RGB", (1600, 900), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((60, 40), "Where the KV lives: GPU holds only the session being generated, UMBP holds the rest", fill=TEXT,
           font=font(30))
    d.text((60, 84), "LingBot-World 14B, 480p, one MI355X. One chunk = 3 latent frames (0.75 s of video) = 3.57 GiB of KV "
           "across 40 layers.", fill=MUTED, font=font(19))
    box(d, (40, 150, 600, 520), BLUE_L, "GPU (HBM): the active user",
        ["18-frame attention window:",
         "  9 start + 6 recent + 3 current; on the way back",
         "  3 retrieved replace the 3 oldest recent ones",
         "window kept between chunks:",
         "  5 chunks = 17.85 GiB",
         "staging buffer: 1 chunk = 3.57 GiB",
         "resident sessions: 1 (same without the store)"], outline=BLUE)
    box(d, (1000, 150, 1560, 400), GREY_L, "UMBP: long-term memory",
        ["per user: each new chunk, FIFO of 20",
         "  chunks (about 71 GiB)",
         "poses and frame ranges stay in Python",
         "host DRAM, 2 MB pages; 7-user peak 625 GiB"])
    box(d, (1000, 440, 1560, 670), ORANGE_L, "UMBP: windows of evicted users",
        ["5 chunk objects per user = 17.85 GiB",
         "small model state (RNG, VAE condition)",
         "  stays in host memory (existing hook)"])
    arrow(d, (600, 215), (1000, 215), "commit: put each new chunk")
    arrow(d, (1000, 320), (600, 320), "retrieve 1 chunk by pose (~0.07 s est.)", above=False)
    arrow(d, (600, 450), (1000, 500), "evict: park window 0.37 s")
    arrow(d, (1000, 610), (600, 500), "", above=False)
    d.text((800, 640), "user returns: restore 0.37 s", fill=TEXT, font=font(18), anchor="ma")
    d.text((40, 720), "Without a KV store (same pipeline): an evicted user's window is dropped, so on return all of its history is "
           "replayed", fill=TEXT, font=font(20))
    d.text((40, 750), "(18 chunks took 27 s in the median return), and nothing older than the window is remembered, so "
           "revisiting an earlier", fill=TEXT, font=font(20))
    d.text((40, 780), "place draws a different scene.", fill=TEXT, font=font(20))
    d.text((40, 830), "Full history would grow by about 286 GiB per minute of video per user; this demo keeps a fixed "
           "20-chunk budget per user.", fill=MUTED, font=font(18))
    d.text((40, 858), "Single-node DRAM only: here UMBP is as fast as plain pinned host memory; SSD tiering, cross-node "
           "and restart survival are next steps.", fill=MUTED, font=font(18))
    img.save(sys.argv[1])


if __name__ == "__main__":
    main()
