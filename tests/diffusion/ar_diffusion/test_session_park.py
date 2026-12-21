# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
import torch
from vllm.v1.attention.backend import MultipleOf

from tests.diffusion.ar_diffusion.test_capability_runner import BLOCK, CapablePipeline, make_runner, tiny_spec
from tests.diffusion.ar_diffusion.test_paged_attention import _model_block_indices
from tests.diffusion.ar_diffusion.test_segmented_kv import make_cache as make_segmented_cache
from tests.diffusion.ar_diffusion.test_segmented_kv import make_state as make_segmented_state
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.experimental.ar_diffusion.kv_cache.config import SessionParkConfig, UMBPParkConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.paged import visible_window_blocks
from vllm_omni.experimental.ar_diffusion.kv_cache.park import HostParkBackend, UMBPParkBackend
from vllm_omni.experimental.ar_diffusion.runner import paging_block_size
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest
from vllm_omni.experimental.ar_diffusion.worldkv import WorldKV, WorldKVConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

MAIN = "main"


class _ParkablePipeline(CapablePipeline):
    def __init__(self, spec):
        super().__init__(spec)
        self.sessions = {}

    def park_ar_diffusion_session(self, session_id):
        return self.sessions[session_id], 8

    def restore_ar_diffusion_session(self, session_id, payload):
        self.sessions[session_id] = payload

    def reset_ar_diffusion_session(self, session_id):
        super().reset_ar_diffusion_session(session_id)
        self.sessions.pop(session_id, None)

    def close_ar_diffusion_session(self, session_id):
        super().close_ar_diffusion_session(session_id)
        self.sessions.pop(session_id, None)


def _runner(*, frame=BLOCK, capacity=1, enabled=True, max_bytes=1 << 20, available_bytes=1 << 20, window=None, sink=0):
    spec = replace(tiny_spec(capacity=capacity), tokens_per_frame=frame)
    runner = make_runner(_ParkablePipeline(spec), preallocate=False, gpu_memory_fraction=1.0)
    runner.od_config.parallel_config = SimpleNamespace(tensor_parallel_size=1, ulysses_degree=1, world_size=1)
    runner.ar_diffusion_kv_config.session_park = SessionParkConfig(enabled=enabled, max_bytes=max_bytes)
    runner.ar_diffusion_kv_config.window_chunks = window
    runner.ar_diffusion_kv_config.sink_chunks = sink
    runner._preallocate_kv_cache(available_bytes=available_bytes)
    return runner


def _write_tick(state):
    kv = state.kv_cache
    start = state.adapter(MAIN).absolute_num_computed_tokens
    count = 3 * kv.spec.chunk_size
    ctx = state.get_kv_caches(MAIN, seq_len=count, commit_current=True)[0].forward_ctx
    ctx.ensure_video_slots(kv.device)
    positions = torch.arange(start + 1, start + count + 1, dtype=kv.dtype)
    slots = ctx.current_video_slot_mapping
    kv.key_cache(0).view(-1)[slots] = positions
    kv.value_cache(0).view(-1)[slots] = -positions
    state.commit_paged_context(MAIN)


@pytest.mark.parametrize("width", [832, 800])
def test_park_replays_ragged_pages_and_continues(width, monkeypatch):
    frame = (width // 16) * (480 // 16)
    block = paging_block_size(frame, [MultipleOf(16)])
    monkeypatch.setattr("vllm_omni.experimental.ar_diffusion.runner.paging_block_size", lambda _: block)
    runner = _runner(frame=frame, capacity=2, available_bytes=1 << 21, window=9, sink=9)
    kv = runner.kv_cache
    reference = runner._new_session_state("reference")
    restored = runner._new_session_state("restored")
    backend, staging = runner._park_backend, runner._park_staging
    assert len(staging) == visible_window_blocks(
        chunk_size=frame, block_size=block, sink_tokens=9 * frame, window_tokens=9 * frame
    )
    for tick in range(1, 34):
        _write_tick(reference)
        _write_tick(restored)
        if tick <= 30:
            keys = []
            branches = restored.snapshot_history(backend, staging, prefix="test", keys=keys)
            restored.close()
            restored = runner._new_session_state("restored")
            restored.restore_history(branches, backend, staging, prefix="test")
            backend.drop(keys)
        a, b = reference.adapter(MAIN), restored.adapter(MAIN)
        assert a.completed_chunks == b.completed_chunks == tick * 3
        assert a.compacted_tokens == b.compacted_tokens
        assert a.num_computed_tokens == b.num_computed_tokens
        assert reference._committed == restored._committed
        assert [page == kv.null_block_id for page in kv.block_table(a)] == [
            page == kv.null_block_id for page in kv.block_table(b)
        ]
        model_pages = _model_block_indices(kv, b)
        page_ids = kv.window_block_ids(b)
        assert len(page_ids) == len(kv.window_block_ids(a))
        assert set(page_ids).isdisjoint(kv.window_block_ids(a))
        positions = torch.tensor([model_pages[page] for page in page_ids])[:, None] * block + torch.arange(block)
        valid = positions < b.absolute_num_computed_tokens
        torch.testing.assert_close(kv.key_cache(0)[page_ids, :, 0, 0][valid], (positions[valid] + 1).float())
        torch.testing.assert_close(kv.value_cache(0)[page_ids, :, 0, 0][valid], -(positions[valid] + 1).float())


@pytest.mark.parametrize("history", ["host_worldkv", "segmented"])
def test_snapshot_rejects_unsupported_history(history):
    if history == "segmented":
        state = make_segmented_state(make_segmented_cache())
        state.segmented(MAIN)
    else:
        state = _runner()._new_session_state("world")
        state.worldkv(MAIN, WorldKVConfig(), tokens_per_frame=BLOCK)

    assert not state.can_park
    with pytest.raises(RuntimeError, match="Cannot park AR-Diffusion KV"):
        state.snapshot_history(HostParkBackend(1, 1, pin_memory=False), torch.empty(0), prefix="test", keys=[])
    state.close()


@pytest.fixture
def tick(monkeypatch):
    monkeypatch.setattr("vllm_omni.experimental.ar_diffusion.runner.current_omni_platform.synchronize", lambda: None)

    def execute(self, req, **kwargs):
        state = self.pipeline.bound_state
        tick = ARDiffusionTickRequest.from_extra_args(req.sampling_params.extra_args)
        index = self.pipeline.sessions.setdefault(state.session_id, 0)
        assert index == tick.chunk_index
        if index == 0:
            text = torch.ones(1, 2, 1, 1)
            state.populate_cross_attention(MAIN, "text", [(text, text)])
        _write_tick(state)
        self.pipeline.sessions[state.session_id] += 1
        return DiffusionOutput()

    monkeypatch.setattr(DiffusionModelRunner, "execute_model", execute)

    def submit(runner, session_id, index=0, *, reset=False):
        request_id = f"{session_id}-{index}"
        tick = ARDiffusionTickRequest(session_id=session_id, request_id=request_id, chunk_index=index, reset=reset)
        req = SimpleNamespace(request_id=request_id, sampling_params=SimpleNamespace(extra_args=tick.to_extra_args()))
        return runner.execute_model(req)

    return submit


def test_restore_keeps_its_record_during_eviction_and_rejects_lost_history(tick, monkeypatch):
    slot_bytes = 6 * BLOCK * torch.float32.itemsize
    record_bytes = 2 * slot_bytes + 8
    runner = _runner(max_bytes=record_bytes)
    assert runner._park_backend._pool.shape == (4, slot_bytes)
    messages = []
    monkeypatch.setattr(
        "vllm_omni.experimental.ar_diffusion.runner.logger.info", lambda fmt, *args: messages.append(fmt % args)
    )
    assert tick(runner, "lost").error is None
    assert tick(runner, "c").error is None
    assert tick(runner, "a").error is None
    assert list(runner._parked_sessions) == ["c"]
    assert runner._parked_bytes == record_bytes
    resident = runner._sessions["a"]
    rejection = tick(runner, "lost", 1)
    assert rejection.error_status_code == 400 and "history lost" in rejection.error
    assert runner._sessions["a"] is resident
    assert tick(runner, "c", 1).error is None
    assert list(runner._parked_sessions) == ["a"]
    assert runner._sessions["c"].adapter(MAIN).completed_chunks == 6
    assert not runner.kv_cache._cross_sessions
    assert runner.pipeline.sessions == {"c": 2}
    for event in ("parked", "restored"):
        assert (
            sum(
                message.startswith(f"AR-Diffusion {event} session=c bytes={record_bytes} seconds=")
                for message in messages
            )
            == 1
        )


@pytest.mark.parametrize("action", ["reset", "close", "admission_reset", "undo", "shutdown"])
def test_discard_parked_session(tick, action):
    runner = _runner()
    assert tick(runner, "old").error is None
    assert tick(runner, "active").error is None
    backend = runner._park_backend
    assert runner.undo_last_segment("old", 1) is None
    assert "old" in runner._parked_sessions
    if action == "reset":
        runner.reset_session("old")
    elif action == "close":
        runner.close_session("old")
    elif action == "admission_reset":
        runner.close_session("active")
        assert tick(runner, "old", reset=True).error is None
        assert runner._sessions["old"].adapter(MAIN).completed_chunks == 3
    elif action == "undo":
        runner.pipeline.undo_last_ar_diffusion_segment = lambda *args: 0
        assert runner.undo_last_segment("old", 1) == 0
    else:
        runner.close_session_parking()
        assert runner._park_backend is runner._park_staging is None
        assert backend._pool is None
    assert not runner._parked_sessions and runner._parked_bytes == 0
    assert not backend._tensors


@pytest.mark.parametrize("failure", ["host_pool_full", "get", "model_restore"])
def test_park_restore_failure_releases_all_state(tick, monkeypatch, failure):
    runner = _runner()
    kv = runner.kv_cache
    free = kv.manager.block_pool.get_num_free_blocks()
    assert tick(runner, "victim").error is None
    if failure == "host_pool_full":
        # The first write fits; the second must fail and return the first slot.
        slot_bytes = runner._park_staging.nbytes
        runner._park_backend = HostParkBackend(slot_bytes, slot_bytes, pin_memory=False)
    backend = runner._park_backend

    def fail(*args):
        raise RuntimeError("injected failure")

    with monkeypatch.context() as patch:
        assert tick(runner, "other").error is None
        assert "victim" not in kv._cross_sessions
        assert "ar::victim::main" not in kv._adapters
        runner.close_session("other")
        if failure != "host_pool_full":
            if failure == "get":
                patch.setattr(backend, "get_tensor", fail)
            else:

                def restore(session_id, payload):
                    runner.pipeline.sessions[session_id] = payload
                    fail()

                patch.setattr(runner.pipeline, "restore_ar_diffusion_session", restore)
            with pytest.raises(RuntimeError, match="injected failure"):
                tick(runner, "victim", 1)
    assert not runner._sessions and not runner._parked_sessions
    assert not backend._tensors and runner._parked_bytes == 0
    assert len(backend._free_slots) == len(backend._pool)
    assert not kv._adapters and not kv._cross_sessions and not runner.pipeline.sessions
    assert kv.manager.block_pool.get_num_free_blocks() == free
    assert tick(runner, "victim", reset=True).error is None


def test_parking_disabled_uses_existing_lru(tick):
    runner = _runner(enabled=False)
    assert tick(runner, "old").error is None and tick(runner, "new").error is None
    assert list(runner._sessions) == ["new"]
    assert runner.pipeline.closes == ["old"]
    assert not runner._parked_sessions and runner._park_backend is runner._park_staging is None


def test_enabled_host_parking_requires_positive_budget():
    with pytest.raises(ValueError, match="positive max_bytes"):
        SessionParkConfig(enabled=True)


@pytest.fixture
def umbp(monkeypatch):
    staging = torch.zeros(16, dtype=torch.float32)
    data = staging.view(torch.uint8)
    objects = {}
    registered = []
    client = SimpleNamespace(objects=objects, registered=registered, remove_limit=100)

    def register(ptr, size, loc, device):
        assert (ptr, size, loc, device) == (staging.data_ptr(), staging.nbytes, "gpu", 0)
        registered.append(ptr)
        return True

    def put(key, ptr, size):
        assert ptr in registered
        objects[key] = data[:size].clone()
        return True

    def get(key, ptr, size):
        assert ptr in registered
        source = objects.get(key)
        if source is None or source.nbytes != size:
            return False
        data[:size].copy_(source)
        return True

    def remove(keys):
        matches = [key for key in keys if key in objects][: client.remove_limit]
        for key in matches:
            del objects[key]
        return len(matches)

    def config():
        return SimpleNamespace(dram=SimpleNamespace(low_watermark=0.9), ssd=SimpleNamespace(), sim=SimpleNamespace())

    client.register_memory = register
    client.put_from_ptr = put
    client.exists = objects.__contains__
    client.get_into_ptr = get
    client.batch_remove = remove
    client.deregister_memory = registered.remove
    cpp = ModuleType("mori.cpp")
    cpp.UMBPClient = lambda cfg: client
    cpp.UMBPConfig = config
    cpp.MemoryLocationType = SimpleNamespace(GPU="gpu")
    monkeypatch.setitem(sys.modules, "mori.cpp", cpp)
    park = SessionParkConfig(enabled=True, backend="umbp", max_bytes=16000, umbp=UMBPParkConfig(50000, False, 128))
    return UMBPParkBackend(park, staging, 16000), staging, client


@pytest.mark.parametrize("backend_name", ["host", "umbp"])
def test_backend_roundtrip_item_validation_and_drop(backend_name, request):
    if backend_name == "host":
        staging, client = torch.zeros(16), None
        backend = HostParkBackend(staging.nbytes, staging.nbytes, pin_memory=False)
    else:
        backend, staging, client = request.getfixturevalue("umbp")
    src = staging[:8]
    expected = torch.arange(8, dtype=src.dtype)
    src.copy_(expected)
    backend.put_tensor("object", src)
    if client is None:
        with pytest.raises(RuntimeError, match="pool exhausted"):
            backend.put_tensor("another", src)
    src.zero_()
    backend.get_tensor("object", src)
    assert torch.equal(src, expected)
    with pytest.raises(ValueError, match="shape or dtype"):
        backend.get_tensor("object", src.view(torch.int32))
    with pytest.raises(ValueError, match="shape or dtype"):
        backend.get_tensor("object", staging[:4])
    if client is not None:
        del client.objects["object"]
        with pytest.raises(RuntimeError, match="failed to load"):
            backend.get_tensor("object", src)
    backend.drop(["object"])
    with pytest.raises(KeyError):
        backend.get_tensor("object", src)
    if client is None:
        backend.put_tensor("another", staging)
        staging.zero_()
        backend.get_tensor("another", staging)
        assert torch.equal(staging[:8], expected)
    backend.close()
    if client is not None:
        assert client.registered == []


def test_umbp_partial_drop_returns_budget_once(umbp):
    backend, staging, client = umbp
    keys = [f"session/1/{n}" for n in range(80)]
    for key in keys:
        backend.put_tensor(key, staging)
    client.remove_limit = 79
    backend.drop(keys)
    assert len(client.objects) == 1 and backend._bytes == 80 * 128
    backend.drop(keys)
    assert not client.objects and backend._bytes == 0
    backend.drop(keys)
    assert backend._bytes == 0
    backend.close()


def _worldkv_tick(memory, start):
    memory.set_pose(torch.eye(4))
    x = torch.arange(8, dtype=torch.float32).view(1, 2, 1, 4) + 10 * start
    with memory.forward(start, 1, commit=True):
        return memory.assemble(0, x, x, -x)


def _worldkv_runner(umbp):
    backend, staging, _ = umbp
    runner = _runner()
    runner._park_backend = backend
    runner._park_staging = staging.view(1, 2, 1, 2, 1, 4)
    runner.ar_diffusion_kv_config.session_park = backend._config
    runner.pipeline.sessions["a"] = 0
    config = WorldKVConfig(
        storage="umbp", window_frames=4, sink_frames=1, retrieval_frames=1, bank_bytes=3 * (128 + 64)
    )
    state = runner._get_or_create_session("a")
    return runner, state.worldkv(MAIN, config, tokens_per_frame=2)


def test_worldkv_umbp_retrieval_and_fifo(umbp):
    backend, _, client = umbp
    runner, memory = _worldkv_runner(umbp)
    reference = WorldKV(replace(memory.config, storage="host"), num_layers=1, tokens_per_frame=2)
    # Equal poses select the oldest candidate. Frame 1 has left the window by frame 4.
    for start in range(6):
        expected = _worldkv_tick(reference, start)
        actual = _worldkv_tick(memory, start)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
        assert list(memory.bank) == list(reference.bank)
        assert memory.bank_nbytes == reference.bank_nbytes
        assert all(not chunk.layers for chunk in memory.bank.values())
        assert set(client.objects) == {chunk.umbp_key for chunk in memory.bank.values()}
        assert backend.used_bytes == len(memory.bank) * 128
    assert list(memory.bank) == [3, 4, 5] and memory._release_bank is None
    runner.close_session("a")
    reference.close()
    assert not client.objects and backend.used_bytes == 0


def test_worldkv_resume_matches_uninterrupted(umbp):
    backend, _, client = umbp
    runner, memory = _worldkv_runner(umbp)
    reference = WorldKV(replace(memory.config, storage="host"), num_layers=1, tokens_per_frame=2)
    for start in range(4):
        _worldkv_tick(reference, start)
        _worldkv_tick(memory, start)
    bank_keys = set(client.objects)
    assert runner._sessions["a"].can_park
    runner._get_or_create_session("b")
    assert memory.history == [None] and runner._parked_bytes == 3 * 128 + 8
    assert len(client.objects) == len(bank_keys) + 3
    runner.close_session("b")
    state = runner._get_or_create_session("a")
    assert state.worldkv(MAIN, memory.config, tokens_per_frame=2) is memory
    assert set(client.objects) == bank_keys and runner._parked_bytes == 0
    for start in range(4, 7):
        actual, expected = _worldkv_tick(memory, start), _worldkv_tick(reference, start)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    runner._park_session("a")
    runner.reset_session("a")
    reference.close()
    assert not client.objects and runner._parked_bytes == backend.used_bytes == 0


def test_worldkv_partial_window_failure_keeps_resident(umbp, monkeypatch):
    backend, _, client = umbp
    runner, memory = _worldkv_runner(umbp)
    for start in range(3):
        _worldkv_tick(memory, start)
    bank_keys = set(client.objects)
    put = client.put_from_ptr

    def fail_second(key, ptr, size):
        return put(key, ptr, size) and not key.endswith("/window/2")

    monkeypatch.setattr(client, "put_from_ptr", fail_second)
    with pytest.raises(RuntimeError, match="failed to store"):
        runner._get_or_create_session("b")
    assert set(client.objects) == bank_keys and backend.used_bytes == len(bank_keys) * 128
    assert not runner._parked_sessions and runner._parked_bytes == 0
    assert runner._sessions["a"]._worldkv_memories[MAIN] is memory
    _worldkv_tick(memory, 3)
    runner.close_session("a")
    assert not client.objects and backend.used_bytes == 0
