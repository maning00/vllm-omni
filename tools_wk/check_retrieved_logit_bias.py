# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run on one ROCm GPU with PYTHONPATH=. python tools_wk/check_retrieved_logit_bias.py."""

import math

import torch
from aiter import flash_attn_func

from vllm_omni.experimental.ar_diffusion.worldkv import attention_with_retrieved_bias


@torch.inference_mode()
def main() -> None:
    generator = torch.Generator(device="cuda").manual_seed(42)
    kwargs = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
    query = torch.randn(1, 4680, 40, 128, **kwargs)
    key = torch.randn(1, 28080, 40, 128, **kwargs)
    value = torch.randn(key.shape, **kwargs)
    start, end = 14040, 18720  # Sink: 9 frames. Retrieved: 3 frames. Recent + current: 6 frames.
    scale = query.shape[-1] ** -0.5
    actual = attention_with_retrieved_bias(query, key, value, (start, end, math.log(4)), softmax_scale=scale)

    def repeat_retrieved(rows: torch.Tensor) -> torch.Tensor:
        return torch.cat((rows[:, :start], *([rows[:, start:end]] * 4), rows[:, end:]), dim=1)

    expected = flash_attn_func(
        query, repeat_retrieved(key), repeat_retrieved(value), softmax_scale=scale, causal=False, dropout_p=0.0
    )
    if isinstance(expected, tuple):
        expected = expected[0]
    diff = actual.float() - expected.float()
    print(f"max abs error {diff.abs().max().item():.6g}, RMS error {diff.square().mean().sqrt().item():.6g}")
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=5e-4)


if __name__ == "__main__":
    main()
