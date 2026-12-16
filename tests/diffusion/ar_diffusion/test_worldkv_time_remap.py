# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import math
import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tests.diffusion.ar_diffusion.test_worldkv import absolute_keys, load_worldkv, raw, worldkv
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


@pytest.mark.parametrize("repeat,bias", [(4, None), (1, math.log(4))], ids=["repeat", "bias"])
def test_retrieved_layout_storage_and_reuse(monkeypatch, repeat, bias):
    monkeypatch.setattr(worldkv, "_TIME_REMAP_FROM", 10)
    monkeypatch.setattr(worldkv, "_TIME_REMAP_ZERO", False)
    monkeypatch.setattr(worldkv, "_RETRIEVED_REPEAT", repeat)
    monkeypatch.setattr(worldkv, "_RETRIEVED_LOGIT_BIAS", bias)
    memory = worldkv.WorldKV(
        worldkv.WorldKVConfig(
            window_frames=10, sink_frames=2, retrieval_frames=4, bank_bytes=1 << 20, reuse_attention_kv=True
        ),
        num_layers=2,
        tokens_per_frame=2,
    )
    for start in range(0, 10, 2):
        append(memory, start)
    memory.set_pose(pose(2))
    stored = list(memory.history) + [rows for chunk in memory.bank.values() for rows in chunk.layers]
    originals = [(rows.key.clone(), rows.value.clone()) for rows in stored]
    assemblies = {}
    for commit in (False, True):
        current = raw(10) + int(commit)
        with memory.forward(10, 2, commit=commit):
            assert [chunk.start for chunk in memory._retrieved] == [2, 4]
            for layer in range(memory.num_layers):
                assembled = memory.assemble(layer, current, current, current * 2)
                key, value = assembled
                expected_keys = [
                    absolute_keys(raw(start) + layer, torch.arange(target, target + 2).repeat_interleave(2))
                    for start, target in ((0, 0), (2, 4), (4, 6), (8, 8))
                ]
                sink, first, second, recent = expected_keys
                torch.testing.assert_close(key, torch.cat([sink, *([first, second] * repeat), recent, current], 1))
                expected_values = [raw(start) * 2 for start in (0, 2, 4, 8)]
                sink, first, second, recent = expected_values
                assert torch.equal(value, torch.cat([sink, *([first, second] * repeat), recent, current * 2], 1))
                assert memory.retrieved_attention_bias == ((4, 12, bias) if bias is not None else None)
                copies = key[:, 4:-8].chunk(repeat, dim=1)
                assert all(torch.equal(copy, copies[0]) for copy in copies)
                cached = memory._device_retrieved[layer]
                assert len(cached) == 2
                for start, rows in zip((2, 4), cached):
                    assert torch.equal(rows.key, memory.bank[start].layers[layer].key)
                    assert torch.equal(rows.value, memory.bank[start].layers[layer].value)
                if commit:
                    assert assembled is assemblies[layer]
                    assert torch.equal(memory._pending[layer].key, current)
                    assert torch.equal(memory._pending[layer].value, current * 2)
                else:
                    assemblies[layer] = assembled
        assert memory.retrieved_attention_bias is None
    for rows, (key, value) in zip(stored, originals):
        assert torch.equal(rows.key, key)
        assert torch.equal(rows.value, value)
    for history, bank in zip(memory.history, memory.bank[10].layers):
        assert history.tokens == 12
        assert torch.equal(bank.key, current)
        assert torch.equal(bank.value, current * 2)
    memory.close()


@pytest.mark.parametrize("start,end,kv_len", [(2, 5, 9), (0, 5, 9), (2, 9, 9), (4, 4, 9), (0, 9, 9), (0, 0, 0)])
def test_segment_merge_matches_full_additive_mask(start, end, kv_len):
    generator = torch.Generator().manual_seed(31)
    query = torch.randn(2, 5, 3, 8, generator=generator, dtype=torch.float64)
    key = torch.randn(2, kv_len, 3, 8, generator=generator, dtype=torch.float64)
    value = torch.randn(2, kv_len, 3, 8, generator=generator, dtype=torch.float64)
    bias, scale = -1.75, 0.23
    mask = torch.zeros(kv_len, dtype=query.dtype)
    mask[start:end] = bias
    expected = F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=mask[None], scale=scale
    ).transpose(1, 2)
    actual = worldkv.attention_with_retrieved_bias(query, key, value, (start, end, bias), softmax_scale=scale)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_repeated_kv_matches_logit_bias():
    generator = torch.Generator().manual_seed(17)
    query = torch.randn(1, 2, 3, 8, generator=generator, dtype=torch.float64)
    key = torch.randn(1, 2, 9, 8, generator=generator, dtype=torch.float64)
    value = torch.randn(1, 2, 9, 8, generator=generator, dtype=torch.float64)
    indices = [0, 1, *([2, 3, 4] * 4), 5, 6, 7, 8]
    repeated = F.scaled_dot_product_attention(query, key[:, :, indices], value[:, :, indices])
    biased = worldkv.attention_with_retrieved_bias(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        (2, 5, math.log(4)),
        softmax_scale=query.shape[-1] ** -0.5,
    )
    torch.testing.assert_close(repeated.transpose(1, 2), biased, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("remap_from,repeat,match", [(None, "1", "requires"), ("8", "4", "cannot be combined")])
def test_retrieved_logit_bias_rejects_incompatible_env(monkeypatch, remap_from, repeat, match):
    monkeypatch.setenv("WORLDKV_RETRIEVED_LOGIT_BIAS", "1.3862943611198906")
    monkeypatch.setenv("WORLDKV_RETRIEVED_REPEAT", repeat)
    if remap_from is None:
        monkeypatch.delenv("WORLDKV_TIME_REMAP_FROM", raising=False)
    else:
        monkeypatch.setenv("WORLDKV_TIME_REMAP_FROM", remap_from)
    with pytest.raises(ValueError, match=f"WORLDKV_RETRIEVED_LOGIT_BIAS {match}"):
        load_worldkv()


@pytest.mark.parametrize("frame,remap_from,expected_mass", [(0, 0, 0.0), (8, 10, 0.25), (8, 8, 16 / 28)])
def test_probe_reports_effective_retrieved_bias(monkeypatch, tmp_path, frame, remap_from, expected_mass):
    bias = math.log(4)
    monkeypatch.setattr(worldkv, "_TIME_REMAP_FROM", remap_from)
    monkeypatch.setattr(worldkv, "_RETRIEVED_LOGIT_BIAS", bias)
    memory = worldkv.WorldKV(
        worldkv.WorldKVConfig(window_frames=8, sink_frames=2, retrieval_frames=2, bank_bytes=1 << 20),
        num_layers=2,
        tokens_per_frame=2,
    )
    for start in range(0, frame, 2):
        append(memory, start)
    memory.set_pose(pose(2))
    probe_path = tmp_path / "probe.jsonl"
    monkeypatch.setattr(worldkv, "_ATTN_PROBE", probe_path)
    monkeypatch.setattr(worldkv, "_ATTN_PROBE_GRID", (1, 2))
    monkeypatch.setattr(worldkv, "_ATTN_PROBE_LAYERS", {0})
    active = frame == remap_from == 8
    current = raw(frame)
    with memory.forward(frame, 2, commit=False):
        assert bool(memory._retrieved) == bool(frame)
        for layer in range(memory.num_layers):
            memory.assemble(layer, torch.zeros_like(current), current, current * 2)
            assert memory.retrieved_attention_bias == ((4, 8, bias) if active else None)
    record = json.loads(probe_path.read_text())
    assert record["retrieved_logit_bias"] == (bias if active else 0.0)
    # Zero Q gives uniform logits within each segment. Only the retrieved mass gets a factor of four.
    assert record["mean_mass"]["retrieved"] == pytest.approx(expected_mass)
    memory.close()


def test_retrieved_spatial_mass_at_matching_positions():
    height, width = 2, 4
    tokens = height * width
    # Two heads and two retrieved frames, with unit total mass at each query's grid position.
    logits = torch.eye(tokens).repeat(2, 1, 2).log()
    stats = worldkv._retrieved_spatial_mass(logits, torch.arange(tokens, 2 * tokens), height, width)
    assert stats["corr_mass"][0] == 1
    assert stats["control_mass"][0] == 0
    assert stats["uniform_fraction"][0] == 1 / tokens
    assert stats["uniform_fraction"][1] == 0.625


def test_forced_retrieval_overrides_pose_ranking(monkeypatch):
    monkeypatch.setattr(worldkv, "_FORCE_RETRIEVE", [(8, 8, 0)])
    memory = worldkv.WorldKV(
        worldkv.WorldKVConfig(window_frames=6, retrieval_frames=2, bank_bytes=1 << 20), num_layers=2, tokens_per_frame=2
    )
    for start in range(0, 8, 2):
        append(memory, start)
    memory.set_pose(pose(2))
    with memory.forward(8, 2, commit=False):
        assert [chunk.start for chunk in memory._retrieved] == [0]
        for layer in range(memory.num_layers):
            memory.assemble(layer, raw(8), raw(8), raw(8))
    memory.set_pose(pose(4))  # a new pose clears the cached retrieval
    monkeypatch.setattr(worldkv, "_FORCE_RETRIEVE", [(8, 8, 6)])
    with pytest.raises(ValueError, match="not a candidate"):
        with memory.forward(8, 2, commit=False):
            pass
    memory.close()
