# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from collections.abc import Sequence
from typing import Protocol

import torch
from vllm.logger import init_logger

from vllm_omni.experimental.ar_diffusion.kv_cache.config import SessionParkConfig

logger = init_logger(__name__)


class ARDiffusionParkBackend(Protocol):
    def put_tensor(self, key: str, src: torch.Tensor) -> None: ...
    def get_tensor(self, key: str, dst: torch.Tensor) -> None: ...
    def drop(self, keys: Sequence[str]) -> None: ...
    def close(self) -> None: ...


class HostParkBackend:
    def __init__(self, slot_bytes: int, pool_bytes: int, *, pin_memory: bool) -> None:
        num_slots = pool_bytes // slot_bytes
        self._slot_bytes = slot_bytes
        self._pool: torch.Tensor | None = torch.empty(
            (num_slots, slot_bytes), dtype=torch.uint8, device="cpu", pin_memory=pin_memory
        )
        self._free_slots = list(range(num_slots - 1, -1, -1))
        self._tensors: dict[str, tuple[int, torch.Tensor]] = {}

    def put_tensor(self, key: str, src: torch.Tensor) -> None:
        if src.nbytes > self._slot_bytes:
            raise ValueError(f"Parked tensor {key!r} exceeds the host slot size")
        if not self._free_slots:
            raise RuntimeError("Host session park pool exhausted")
        assert self._pool is not None
        slot = self._free_slots[-1]
        host = self._pool[slot, : src.nbytes].view(src.dtype).view(src.shape)
        host.copy_(src)
        self._free_slots.pop()
        self.drop((key,))
        self._tensors[key] = (slot, host)

    def get_tensor(self, key: str, dst: torch.Tensor) -> None:
        _, src = self._tensors[key]
        if src.shape != dst.shape or src.dtype != dst.dtype:
            raise ValueError(f"Parked tensor {key!r} has incompatible shape or dtype")
        dst.copy_(src)

    def drop(self, keys: Sequence[str]) -> None:
        for key in keys:
            entry = self._tensors.pop(key, None)
            if entry is not None:
                self._free_slots.append(entry[0])

    def close(self) -> None:
        self._tensors.clear()
        self._free_slots.clear()
        self._pool = None


class UMBPParkBackend:
    def __init__(
        self, config: SessionParkConfig, staging: torch.Tensor, max_session_bytes: int, *, worldkv: bool = False
    ) -> None:
        try:
            from mori.cpp import MemoryLocationType, UMBPClient, UMBPConfig
        except (ImportError, OSError) as exc:
            raise ImportError("backend='umbp' for session_park requires mori.cpp with UMBP support") from exc

        cfg = UMBPConfig()
        cfg.distributed = None
        cfg.standalone_process = None
        cfg.backend_policy_path = ""
        cfg.sim.enabled = False
        cfg.ssd.enabled = False
        cfg.dram.use_shared_memory = False
        cfg.dram.capacity_bytes = config.umbp.dram_bytes
        cfg.dram.use_hugepages = config.umbp.use_hugepages
        cfg.page_size = config.umbp.page_size
        watermark = int(cfg.dram.capacity_bytes * cfg.dram.low_watermark)
        required = config.max_bytes + max_session_bytes
        if worldkv:
            # Allow one transactional publication in addition to the incoming/outgoing windows.
            required += config.object_bytes(staging.nbytes)
        if required > watermark:
            raise ValueError("UMBP session_park budget plus transient objects must fit below the DRAM low watermark")
        # Long-term banks share the pool up to the low watermark. Their per-session
        # FIFO limit is independent of the runner's parked-record budget.
        self._limit = watermark if worldkv else required

        self._config = config
        self._bytes = 0
        self.peak_bytes = 0
        self._objects: dict[str, tuple[torch.Size, torch.dtype, int]] = {}
        self._pending_drops: dict[tuple[str, ...], tuple[int, int]] = {}
        self._staging = staging
        self._ptr = staging.data_ptr()
        client = UMBPClient(cfg)
        if not client.register_memory(self._ptr, staging.nbytes, MemoryLocationType.GPU, staging.device.index or 0):
            raise RuntimeError("UMBP failed to register the AR-Diffusion session park buffer")
        self._client = client

    @property
    def used_bytes(self) -> int:
        return self._bytes

    def _check_buffer(self, tensor: torch.Tensor) -> None:
        if tensor.data_ptr() != self._ptr or not tensor.is_contiguous() or tensor.nbytes > self._staging.nbytes:
            raise ValueError("UMBP session park requires a view of its registered staging buffer")

    def put_tensor(self, key: str, src: torch.Tensor) -> None:
        self._check_buffer(src)
        charge = self._config.object_bytes(src.nbytes)
        if self._pending_drops:
            self.drop(())
        if key in self._objects or any(key in batch for batch in self._pending_drops):
            raise RuntimeError(f"UMBP key still in use: {key!r}")
        if self._bytes + charge > self._limit:
            raise RuntimeError("UMBP session park byte budget exhausted")
        self._objects[key] = (src.shape, src.dtype, charge)
        self._bytes += charge
        try:
            if not self._client.put_from_ptr(key, self._ptr, src.nbytes):
                raise RuntimeError(f"UMBP failed to store parked tensor {key!r}")
        except BaseException:
            # A failed call may have published before reporting the error.
            self.drop((key,))
            raise
        self.peak_bytes = max(self.peak_bytes, self._bytes)

    def get_tensor(self, key: str, dst: torch.Tensor) -> None:
        self._check_buffer(dst)
        shape, dtype, _ = self._objects[key]
        if shape != dst.shape or dtype != dst.dtype:
            raise ValueError(f"Parked tensor {key!r} has incompatible shape or dtype")
        if not self._client.get_into_ptr(key, self._ptr, dst.nbytes):
            raise RuntimeError(f"UMBP failed to load parked tensor {key!r}")

    def _reconcile_drop(self, batch: tuple[str, ...]) -> None:
        # Only probe uncertain writes/removals. A normal exists() can renew
        # a read lease and prevent the very deletion we are retrying.
        try:
            remaining = sum(self._client.exists(key) for key in batch)
        except Exception:
            logger.exception("UMBP failed to check pending deletions")
            return
        _, charge = self._pending_drops[batch]
        if remaining:
            self._pending_drops[batch] = (remaining, charge)
        else:
            del self._pending_drops[batch]
            self._bytes -= charge

    def drop(self, keys: Sequence[str]) -> None:
        # Each call hands over one generation. Only a fully removed generation
        # returns its charge, including when removal takes several attempts.
        live = tuple(key for key in keys if key in self._objects)
        if live:
            self._pending_drops[live] = (len(live), sum(self._objects.pop(key)[2] for key in live))
        for batch, (remaining, charge) in list(self._pending_drops.items()):
            try:
                removed = self._client.batch_remove(list(batch))
            except Exception:  # noqa: BLE001 - retain the charge and retry at the next drop
                logger.exception("UMBP failed to drop parked tensors")
                self._reconcile_drop(batch)
                continue
            if removed == remaining:
                del self._pending_drops[batch]
                self._bytes -= charge
            elif 0 <= removed < remaining:
                self._pending_drops[batch] = (remaining - removed, charge)
                # A failed put or missing key may already be absent.
                # Check once, never on repeated zero-count retries.
                if batch == live:
                    self._reconcile_drop(batch)
            else:
                logger.warning("UMBP returned an invalid removal count for parked tensors: %d", removed)

    def close(self) -> None:
        client = self._client
        if client is not None:
            for key in tuple(self._objects):
                self.drop((key,))
            if self._pending_drops:
                self.drop(())
            if self._bytes:
                logger.warning("UMBP shutting down with %d bytes pending removal", self._bytes)
            client.deregister_memory(self._ptr)
            # This is an embedded, private DRAM pool. Its lifetime ends here.
            self._client = None
            self._pending_drops.clear()
            self._bytes = 0
