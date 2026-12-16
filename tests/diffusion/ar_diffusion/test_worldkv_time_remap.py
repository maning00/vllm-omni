# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from unittest.mock import patch

import pytest
import torch

from tests.diffusion.ar_diffusion.test_worldkv import absolute_keys, raw, worldkv
from tests.diffusion.ar_diffusion.test_worldkv_retrieval import append, pose
from tests.diffusion.models.lingbot_world.test_lingbot_world_attention import _load_module

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def lingbot_rope(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.models.lingbot_world.transformer", _load_module())


def test_differential_rotation_matches_direct_bf16():
    generator = torch.Generator().manual_seed(7)
    key = torch.randn(1, 6, 2, 128, generator=generator, dtype=torch.bfloat16)
    old = torch.arange(39, 42).repeat_interleave(2)
    new = torch.arange(87, 90).repeat_interleave(2)
    stored = absolute_keys(key, old, temporal_dim=44)
    remapped = worldkv._rotate_retrieved_time(stored, 48)
    torch.testing.assert_close(remapped, absolute_keys(key, new, temporal_dim=44), atol=0.016, rtol=0.008)
    assert torch.equal(remapped[..., 44:], stored[..., 44:])


def test_zero_delta_preserves_bits():
    stored = raw(2, dtype=torch.bfloat16)
    stored[0, 0, 0, 0] = -0.0
    remapped = worldkv._rotate_retrieved_time(stored, 0)
    assert torch.equal(remapped.view(torch.int16), stored.view(torch.int16))


@pytest.mark.parametrize("old_start", [0, 2], ids=["host-bank", "resident"])
def test_remap_preserves_storage_and_rotates_once_with_reuse(monkeypatch, old_start):
    monkeypatch.setattr(worldkv, "_TIME_REMAP_FROM", 8)
    monkeypatch.setattr(worldkv, "_TIME_REMAP_ZERO", False)
    memory = worldkv.WorldKV(
        worldkv.WorldKVConfig(window_frames=6, retrieval_frames=2, bank_bytes=1 << 20, reuse_attention_kv=True),
        num_layers=2,
        tokens_per_frame=2,
    )
    for start in range(0, 8, 2):
        append(memory, start)
    memory.set_pose(pose(old_start))
    stored = list(memory.history) + [rows for chunk in memory.bank.values() for rows in chunk.layers]
    originals = [(rows.key.clone(), rows.value.clone()) for rows in stored]
    retrieved_tokens = slice(0, 4)
    # Window 6 = retrieval 2 + recent 2 (frames 6-7) + current 2, so the retrieved chunk moves to frames 4-5.
    new_positions = torch.arange(4, 6).repeat_interleave(2)
    with patch.object(worldkv, "_rotate_retrieved_time", wraps=worldkv._rotate_retrieved_time) as rotate:
        for step in range(3):
            current = raw(8) + step
            with memory.forward(8, 2, commit=False):
                assert [chunk.start for chunk in memory._retrieved] == [old_start]
                for layer in range(memory.num_layers):
                    key, value = memory.assemble(layer, current, current, current * 2)
                    expected = absolute_keys(raw(old_start) + layer, new_positions)
                    torch.testing.assert_close(key[:, retrieved_tokens], expected, atol=1e-12, rtol=1e-12)
                    assert torch.equal(value[:, retrieved_tokens], raw(old_start) * 2)
                    assert torch.equal(key[:, -current.shape[1] :], current)
        assert [call.args[1] for call in rotate.call_args_list] == [4 - old_start] * memory.num_layers
    for rows, (key, value) in zip(stored, originals):
        assert torch.equal(rows.key, key)
        assert torch.equal(rows.value, value)
    memory.close()
