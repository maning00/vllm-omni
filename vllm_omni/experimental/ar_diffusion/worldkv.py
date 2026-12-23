# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""WorldKV pose retrieval and compressed KV history for eager LingBot inference.

WorldKV pose retrieval and bank compression are independent opt-in policies.
Stored keys retain their original RoPE positions. Retrieval keeps those
positions by default, and native sink retention is preserved.
"""

from __future__ import annotations

import json
import math
import os
import threading
import weakref
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4

import psutil
import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm_omni.experimental.ar_diffusion.kv_cache.park import ARDiffusionParkBackend

logger = init_logger(__name__)

# Experiment switches (evidence 05).
_RETRIEVAL_LOG = os.environ.get("WORLDKV_RETRIEVAL_LOG")
_FIXED_POSE_SCORE = os.environ.get("WORLDKV_POSE_SCORE") == "fixed"
CHUNK_POSE_SCORE = os.environ.get("WORLDKV_POSE_SCORE") == "chunk"
_remap_from_env = os.environ.get("WORLDKV_TIME_REMAP_FROM")
_TIME_REMAP_FROM = int(_remap_from_env) if _remap_from_env is not None else None
_TIME_REMAP_ZERO = os.environ.get("WORLDKV_TIME_REMAP_ZERO") == "1"
_RETRIEVED_REPEAT = int(os.environ.get("WORLDKV_RETRIEVED_REPEAT", "1"))
if _RETRIEVED_REPEAT < 1:
    raise ValueError("WORLDKV_RETRIEVED_REPEAT must be at least 1")
if _RETRIEVED_REPEAT > 1 and _TIME_REMAP_FROM is None:
    raise ValueError("WORLDKV_RETRIEVED_REPEAT > 1 requires WORLDKV_TIME_REMAP_FROM")
_bias_from_env = os.environ.get("WORLDKV_RETRIEVED_LOGIT_BIAS")
_RETRIEVED_LOGIT_BIAS = float(_bias_from_env) if _bias_from_env is not None else None
if _RETRIEVED_LOGIT_BIAS is not None:
    if _TIME_REMAP_FROM is None:
        raise ValueError("WORLDKV_RETRIEVED_LOGIT_BIAS requires WORLDKV_TIME_REMAP_FROM")
    if _RETRIEVED_REPEAT > 1:
        raise ValueError("WORLDKV_RETRIEVED_LOGIT_BIAS cannot be combined with WORLDKV_RETRIEVED_REPEAT > 1")
    if not math.isfinite(_RETRIEVED_LOGIT_BIAS):
        raise ValueError("WORLDKV_RETRIEVED_LOGIT_BIAS must be finite")
# "lo-hi:start,...": forwards whose start frame is in [lo, hi] retrieve exactly the banked chunk at `start`.
_FORCE_RETRIEVE = [
    (int(frames.split("-")[0]), int(frames.split("-")[1]), int(start))
    for frames, start in (item.split(":") for item in os.environ.get("WORLDKV_FORCE_RETRIEVE", "").split(",") if item)
]
# Demo (evidence 06): before this latent frame WorldKV retrieves nothing and attends exactly like the native
# window (sink + every recent frame it keeps), so the output matches native LingBot until the revisit starts.
_retrieve_from_env = os.environ.get("WORLDKV_RETRIEVE_FROM")
_RETRIEVE_FROM = int(_retrieve_from_env) if _retrieve_from_env is not None else None
_ATTN_PROBE = os.environ.get("WORLDKV_ATTN_PROBE")
_ATTN_PROBE_GRID = (
    tuple(map(int, os.environ.get("WORLDKV_ATTN_PROBE_GRID", "30x52").split("x"))) if _ATTN_PROBE else (30, 52)
)
_ATTN_PROBE_LAYERS = (
    frozenset(int(layer) for layer in os.environ.get("WORLDKV_ATTN_PROBE_LAYERS", "0,10,20,30,39").split(","))
    if _ATTN_PROBE
    else frozenset()
)


def attention_with_retrieved_bias(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    retrieved_bias: tuple[int, int, float],
    *,
    softmax_scale: float,
) -> torch.Tensor:
    """Non-causal BSND attention with a uniform logit bias on the retrieved span."""
    start, end, bias = retrieved_bias
    accum_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    if query.device.type == "cpu":
        q = query.transpose(1, 2).to(accum_dtype)
    elif query.device.type == "cuda":
        from vllm_omni.diffusion.attention.backends.utils.fa import IS_AITER, flash_attn_func

        if not IS_AITER or flash_attn_func is None:
            raise RuntimeError("WorldKV retrieved logit bias requires AITER FlashAttention on GPU")
    else:
        raise RuntimeError("WorldKV retrieved logit bias supports CPU and ROCm AITER FlashAttention")

    outputs, lses = [], []
    for lo, hi, segment_bias in ((0, start, 0.0), (start, end, bias), (end, key.shape[1], 0.0)):
        if lo == hi:
            continue
        k, v = key[:, lo:hi], value[:, lo:hi]
        if query.device.type == "cpu":
            logits = (q @ k.permute(0, 2, 3, 1).to(accum_dtype)) * softmax_scale
            lse = logits.logsumexp(dim=-1)
            out = (logits.softmax(dim=-1) @ v.transpose(1, 2).to(accum_dtype)).transpose(1, 2)
        else:
            out, lse = flash_attn_func(
                query, k, v, dropout_p=0.0, softmax_scale=softmax_scale, causal=False, return_lse=True
            )
        outputs.append(out)
        lses.append(lse[..., : query.shape[1]].to(accum_dtype) + segment_bias)

    if not outputs:
        return torch.zeros_like(query)
    # Each LSE is [B, H, Sq]. Normalize across segments and align with BSND output.
    weights = torch.stack(lses).softmax(dim=0).transpose(-1, -2).unsqueeze(-1)
    output = outputs[0] * weights[0]
    for out, weight in zip(outputs[1:], weights[1:]):
        output.addcmul_(out, weight)
    return output.to(query.dtype)


def _rotate_retrieved_time(key: torch.Tensor, delta: int) -> torch.Tensor:
    from vllm_omni.diffusion.models.lingbot_world.transformer import _rope_axis

    head_dim = key.shape[-1]
    temporal_dim = head_dim - 4 * (head_dim // 6)
    cosine, sine = _rope_axis(1, temporal_dim, start=delta)
    # LingBot concatenates temporal, height and width tables in that order.
    temporal = key[..., :temporal_dim]
    pairs = temporal.double().unflatten(-1, (-1, 2)).contiguous()
    phase = torch.complex(cosine, sine).to(key.device)
    rotated = torch.view_as_real(torch.view_as_complex(pairs) * phase).flatten(-2).to(key.dtype)
    # Exercise the rotation at zero while preserving signed zeros and NaN payloads.
    return torch.cat((temporal if delta == 0 else rotated, key[..., temporal_dim:]), dim=-1)


def _retrieved_spatial_mass(
    logits: torch.Tensor, query_indices: torch.Tensor, height: int, width: int
) -> dict[str, dict[int, float]]:
    tokens_per_frame = height * width
    # Normalize within one copy of retrieval, then sum across frames and average over heads.
    mass = logits.softmax(dim=-1).mean(dim=0).unflatten(-1, (-1, tokens_per_frame)).sum(dim=-2)
    query_positions = query_indices[:, None] % tokens_per_frame
    positions = torch.arange(tokens_per_frame, device=logits.device)
    dy = (positions // width - query_positions // width).abs()
    x, qx = positions % width, query_positions % width
    dx = (x - qx).abs()
    # Translate the clipped window on the circular x axis to preserve its area.
    control_dx = ((x - width // 2) % width - qx).abs()
    radii = (0, 1, 2, 4, 8)
    stats = []
    for radius in radii:
        window = (dy <= radius) & (dx <= radius)
        control = (dy <= radius) & (control_dx <= radius)
        corr_mass = (mass * window).sum(-1).mean()
        control_mass = (mass * control).sum(-1).mean()
        stats.append(torch.stack((corr_mass, control_mass, window.float().mean())))
    return {
        name: dict(zip(radii, values))
        for name, values in zip(("corr_mass", "control_mass", "uniform_fraction"), torch.stack(stats, dim=1).tolist())
    }


def _yaw_deg(pose: torch.Tensor) -> float:
    return round(math.degrees(math.atan2(float(pose[0, 2]), float(pose[2, 2]))), 2)


def _log_retrieval(
    memory: WorldKV, recent_start: int, candidates: list, distances, ranked: list, selected, forced: int | None = None
) -> None:
    if not _RETRIEVAL_LOG:
        return
    record = {
        "next_frame": memory.next_frame,
        "recent_start": recent_start,
        "yaw_deg": _yaw_deg(memory.pose),
        "position": [round(float(x), 4) for x in memory.pose[:3, 3]],
        "bank_chunks": len(memory.bank),
        "evicted_chunks": memory.evicted_chunks,
        "candidates": len(candidates),
        "top": [[candidates[i].start, round(float(distances[i]), 4), _yaw_deg(candidates[i].pose)] for i in ranked[:6]],
        "selected": [chunk.start for chunk in selected],
    }
    if forced is not None:
        record["forced"] = forced
    with open(_RETRIEVAL_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")


# type() instead of isinstance() below: bool is a subclass of int, and YAML
# values such as `true` must not pass as 1.
def _require_int(name: str, value: object, *, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"worldkv.{name} must be an integer >= {minimum}, got {value!r}")


def _require_bool(name: str, value: object) -> None:
    if type(value) is not bool:
        raise ValueError(f"worldkv.{name} must be a boolean, got {value!r}")


def _require_ratio(name: str, value: object) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
        raise ValueError(f"worldkv.{name} must be a number in [0, 1], got {value!r}")


@dataclass(frozen=True)
class WorldKVConfig:
    window_frames: int = 18
    sink_frames: int = 0
    retrieval_frames: int = 0
    bank_bytes: int = 0
    world_keep_ratio: float = 1.0
    world_score: str = "pairwise_mean"
    reuse_attention_kv: bool = False
    prefetch_kv: bool = False
    prefetch_bank_allocation: bool = False
    layerwise_bank_copy: bool = False
    # Process-wide cap on the bank_bytes reserved by live memories; None uses
    # the host's physical memory.
    host_bank_limit_bytes: int | None = None
    storage: str = "host"

    def __post_init__(self) -> None:
        # Values come from untyped YAML, so check each field's type first and
        # the rules that relate fields afterwards.
        _require_int("window_frames", self.window_frames, minimum=0)
        _require_int("sink_frames", self.sink_frames, minimum=0)
        _require_int("retrieval_frames", self.retrieval_frames, minimum=0)
        _require_int("bank_bytes", self.bank_bytes, minimum=0)
        _require_bool("reuse_attention_kv", self.reuse_attention_kv)
        _require_bool("prefetch_kv", self.prefetch_kv)
        _require_bool("prefetch_bank_allocation", self.prefetch_bank_allocation)
        _require_bool("layerwise_bank_copy", self.layerwise_bank_copy)
        _require_ratio("world_keep_ratio", self.world_keep_ratio)
        if self.host_bank_limit_bytes is not None:
            _require_int("host_bank_limit_bytes", self.host_bank_limit_bytes, minimum=1)

        if self.storage not in ("host", "umbp"):
            raise ValueError("worldkv.storage must be host or umbp")
        if self.storage == "umbp":
            if not self.retrieval_frames or self.world_keep_ratio != 1:
                raise ValueError("WorldKV UMBP requires uncompressed retrieval")
            if self.prefetch_kv or self.prefetch_bank_allocation or self.layerwise_bank_copy:
                raise ValueError("WorldKV UMBP does not support host bank transfer options")
        if self.window_frames <= self.sink_frames:
            raise ValueError("worldkv.window_frames must exceed sink_frames")
        if self.world_score not in ("pairwise_mean", "centroid"):
            raise ValueError("worldkv.world_score must be pairwise_mean or centroid")
        if self.world_keep_ratio != 1 and not self.retrieval_frames:
            raise ValueError("World compression requires retrieval")
        if self.retrieval_frames and not self.bank_bytes:
            raise ValueError("worldkv retrieval requires a positive bank_bytes limit")
        if self.sink_frames + self.retrieval_frames >= self.window_frames:
            raise ValueError("worldkv window must leave room for current frames")
        if self.host_bank_limit_bytes is not None:
            if not self.retrieval_frames:
                raise ValueError("worldkv.host_bank_limit_bytes requires retrieval")
            if self.host_bank_limit_bytes < self.bank_bytes:
                raise ValueError("worldkv.host_bank_limit_bytes must be at least bank_bytes")

    @classmethod
    def parse(
        cls,
        value: Mapping[str, object] | None,
        *,
        window_frames: int,
        sink_frames: int,
        chunk_frames: int,
    ) -> WorldKVConfig | None:
        """Parse the model_config mapping against the model's native geometry.

        Omitted window and sink sizes inherit the model's native values, so
        enabling WorldKV never silently drops the attention sink.
        """
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ValueError("model_config.worldkv must be a mapping")
        # Dataclass construction rejects unknown keys; __post_init__ validates
        # each untyped configuration value before it reaches model execution.
        config = cls(**{"window_frames": window_frames, "sink_frames": sink_frames, **value})  # type: ignore[arg-type]
        config.validate_chunk_frames(chunk_frames)
        return config

    def validate_chunk_frames(self, chunk_frames: int) -> None:
        """Reject chunk geometry that would fail or silently lose history at run time."""
        if self.storage == "umbp" and (self.retrieval_frames != chunk_frames or self.window_frames % chunk_frames):
            raise ValueError("WorldKV UMBP requires one retrieval chunk and a chunk-aligned window")
        if self.sink_frames + self.retrieval_frames + chunk_frames > self.window_frames:
            raise ValueError("WorldKV must fit sink, retrieval and the complete current chunk")
        if not self.retrieval_frames:
            return
        if self.sink_frames % chunk_frames:
            # Only chunks starting after the sink are banked, so the non-sink
            # frames of a chunk straddling the sink could never be retrieved.
            raise ValueError("worldkv.sink_frames must be a multiple of the chunk size when retrieval is enabled")
        # Token rounding cannot exceed this frame bound: the budget is a whole
        # number of frames and the compressed count is rounded up only once.
        if 1 + (chunk_frames - 1) * self.world_keep_ratio > self.retrieval_frames:
            raise ValueError("worldkv.retrieval_frames cannot fit one compressed chunk")

    def validate_bank_capacity(
        self,
        layers: int,
        tokens_per_frame: int,
        heads: int,
        dim: int,
        itemsize: int,
        chunk_frames: int,
        *,
        frame_pose_bytes: int = 0,
    ) -> None:
        if not self.retrieval_frames:
            return
        tokens = tokens_per_frame + math.ceil((chunk_frames - 1) * tokens_per_frame * self.world_keep_ratio)
        required = 128 + frame_pose_bytes + layers * tokens * 2 * heads * dim * itemsize
        if self.bank_bytes < required:
            raise ValueError(f"worldkv.bank_bytes={self.bank_bytes} cannot fit one compressed chunk ({required} bytes)")

    def reservation_bytes(
        self,
        layers: int,
        tokens_per_frame: int,
        heads: int,
        dim: int,
        itemsize: int,
        *,
        chunk_frames: int | None = None,
    ) -> int:
        # All-layer owners: canonical + transactional replacement + pending,
        # retrieved device rows. Attention assembly, selection and scoring
        # scratch exist one layer at
        # a time; do not multiply those views by the transformer layer count.
        chunk = (
            chunk_frames if chunk_frames is not None else self.window_frames - self.sink_frames - self.retrieval_frames
        )
        self.validate_bank_capacity(layers, tokens_per_frame, heads, dim, itemsize, chunk)
        capacity = self.window_frames - self.retrieval_frames
        history = capacity
        publication = 2 * capacity
        row = 2 * heads * dim * itemsize
        noisy_or_clean = layers * tokens_per_frame * (history + chunk + self.retrieval_frames) * row
        publishing = layers * tokens_per_frame * publication * row
        if self.layerwise_bank_copy and self.retrieval_frames and self.world_keep_ratio == 1:
            # Early D2H borrows pending clones rather than the replacement tail.
            # Their storage may remain in flight while both histories are live.
            publishing += layers * tokens_per_frame * chunk * row
        if self.retrieval_frames and self.world_keep_ratio != 1:
            # Uncompressed D2H borrows canonical history. Compressed rows own
            # separate storage until the single in-flight copy completes.
            compressed = tokens_per_frame + math.ceil((chunk - 1) * tokens_per_frame * self.world_keep_ratio)
            noisy_or_clean += layers * compressed * row
            publishing += layers * compressed * row
        resident = max(noisy_or_clean, publishing)
        # Four full-width fp32/fp64 K/V windows bound one layer's gathered
        # rows, scoring intermediates and concatenated attention view.
        # Model activations/backend workspace are charged by the runner.
        scratch = 4 * self.window_frames * tokens_per_frame * 2 * heads * dim * max(4, itemsize)
        if self.reuse_attention_kv:
            resident += layers * self.window_frames * tokens_per_frame * row
        return resident + scratch


@dataclass(frozen=True)
class MemoryRows:
    """Attention payload only. Keys already carry their RoPE positions, and
    frame boundaries of history and bank chunks are known on the host."""

    key: torch.Tensor
    value: torch.Tensor

    @property
    def tokens(self) -> int:
        return self.key.shape[1]

    def select(self, indices: torch.Tensor) -> MemoryRows:
        return MemoryRows(self.key[:, indices], self.value[:, indices])

    def to_kv_device(self, device: torch.device) -> MemoryRows:
        return MemoryRows(self.key.to(device, non_blocking=True), self.value.to(device, non_blocking=True))

    def slice(self, start: int, end: int | None = None) -> MemoryRows:
        return MemoryRows(self.key[:, start:end], self.value[:, start:end])


def world_compress(rows: MemoryRows, tokens_per_frame: int, keep_ratio: float, score: str) -> MemoryRows:
    """Anchor + pooled non-anchor selection, independently for each layer.

    pairwise_mean exactly factors mean cosine similarity as normalized keys
    dotted with the mean *normalized* anchor. centroid reproduces the released
    code's normalized raw-anchor centroid. Neither materializes T x T scores.
    """
    count = rows.tokens
    if count <= tokens_per_frame or keep_ratio == 1:
        return rows
    dtype = torch.float64 if rows.key.dtype == torch.float64 else torch.float32
    flat = rows.key[0].to(dtype).flatten(1)

    def normalize(x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(x, dim=-1)

    anchor, candidates = flat[:tokens_per_frame], flat[tokens_per_frame:]
    center = normalize(anchor).mean(0) if score == "pairwise_mean" else normalize(anchor.mean(0))
    scores = normalize(candidates) @ center
    keep = math.ceil((count - tokens_per_frame) * keep_ratio)
    selected = torch.argsort(scores, stable=True)[:keep].sort().values + tokens_per_frame
    indices = torch.cat((torch.arange(tokens_per_frame, device=flat.device), selected))
    return rows.select(indices)


@dataclass(frozen=True)
class BankChunk:
    start: int
    frames: int
    pose: torch.Tensor
    layers: tuple[MemoryRows, ...]
    ready: torch.Event | None = None
    frame_poses: torch.Tensor | None = None

    umbp_key: str | None = None
    kv_bytes: int = 0
    tokens: int = 0

    def __post_init__(self) -> None:
        if self.layers:
            object.__setattr__(self, "tokens", max(rows.tokens for rows in self.layers))
            object.__setattr__(self, "kv_bytes", sum(row.key.nbytes + row.value.nbytes for row in self.layers))

    @property
    def nbytes(self) -> int:
        frame_pose_bytes = self.frame_poses.nbytes if self.frame_poses is not None else 0
        return self.pose.nbytes + frame_pose_bytes + self.kv_bytes


def _pose_distance_components(current: torch.Tensor, candidates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    translation = (candidates[..., :3, 3] - current[..., :3, 3]).square().sum(-1)
    relative = candidates[..., :3, :3].transpose(-1, -2) @ current[..., :3, :3]
    rotation = torch.acos(((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))
    return translation, rotation


def _is_stationary(current: torch.Tensor, previous_pose: torch.Tensor) -> bool:
    if (current[:3, 3] - previous_pose[:3, 3]).norm() < 1e-5:
        # For rigid rotations, the Frobenius difference is sqrt(8) * sin(theta / 2).
        # Compare it directly to avoid loss of precision near zero in acos(trace).
        rotation_delta = (current[:3, :3] - previous_pose[:3, :3]).norm()
        return bool(rotation_delta < math.sqrt(8) * math.sin(math.radians(1e-3) / 2))
    return False


def _fixed_pose_distances(translation: torch.Tensor, rotation: torch.Tensor, *, stationary: bool) -> torch.Tensor:
    radius = 0.30
    distance = translation.sqrt()
    if stationary:
        distance = (distance - radius).clamp_min(0)
    theta_deg = (rotation.rad2deg() * 1e4).round() / 1e4
    return theta_deg + 3.0 * (distance / radius).square()


def camera_distances(
    current: torch.Tensor, candidates: torch.Tensor, *, previous_pose: torch.Tensor | None = None
) -> torch.Tensor:
    """WorldKV translation/rotation ranking, with finite zero-distance handling."""
    translation, rotation = _pose_distance_components(current, candidates)
    if (_FIXED_POSE_SCORE or CHUNK_POSE_SCORE) and translation.max() > 0:
        return _fixed_pose_distances(
            translation, rotation, stationary=previous_pose is not None and _is_stationary(current, previous_pose)
        )
    return translation / translation.max().clamp_min(1e-12) + rotation / rotation.max().clamp_min(1e-12)


def _chunk_pose_distance(current: torch.Tensor, candidate: torch.Tensor, *, stationary: bool) -> torch.Tensor:
    # Broadcast to [current frames, candidate frames].
    translation, rotation = _pose_distance_components(current[:, None], candidate[None])
    pairs = _fixed_pose_distances(translation, rotation, stationary=stationary)
    return pairs.amin(dim=1).mean() + pairs.amin(dim=0).mean()


class _HostBankLedger:
    """Worst-case CPU bank bytes reserved by all live memories in this process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reserved = 0

    def reserve(self, nbytes: int, limit: int) -> None:
        with self._lock:
            if self.reserved + nbytes > limit:
                raise RuntimeError(
                    f"WorldKV bank reservation of {nbytes} bytes exceeds the host limit of {limit} bytes "
                    f"({self.reserved} bytes already reserved); close idle sessions or lower worldkv.bank_bytes"
                )
            self.reserved += nbytes

    def release(self, nbytes: int) -> None:
        with self._lock:
            self.reserved -= nbytes


_HOST_BANKS = _HostBankLedger()


def _allocate_pinned_bank(sizes: dict[torch.dtype, int], device: torch.device) -> dict[torch.dtype, torch.Tensor]:
    # The worker owns no request or GPU tensor references. Select the producer's
    # device explicitly because accelerator current-device state is thread-local.
    with torch.accelerator.device_index(device.index):
        return {dtype: torch.empty(size, dtype=dtype, device="cpu", pin_memory=True) for dtype, size in sizes.items()}


class WorldKV:
    """One request/branch's clean history, published only after all layers succeed.

    Single-sequence eager execution is intentional. Per-layer selections are
    shared across heads; head-sharded execution requires a distributed scoring
    reduction before enabling compression.
    """

    def __init__(
        self,
        config: WorldKVConfig,
        *,
        num_layers: int,
        tokens_per_frame: int,
        backend: ARDiffusionParkBackend | None = None,
        staging: torch.Tensor | None = None,
        session_id: str = "",
    ):
        self._backend = backend if config.storage == "umbp" else None
        self._staging = staging if config.storage == "umbp" else None
        if config.storage == "umbp":
            if backend is None or staging is None or not session_id:
                raise ValueError("WorldKV UMBP requires runner-owned session_park storage")
            config.validate_chunk_frames(config.retrieval_frames)
            if staging.ndim != 6 or staging.shape[:4] != (num_layers, 2, 1, tokens_per_frame * config.retrieval_frames):
                raise ValueError("Invalid WorldKV UMBP staging geometry")
            self._prefix = f"worldkv/{session_id}/{uuid4().hex}"
        if num_layers <= 0 or tokens_per_frame <= 0:
            raise ValueError("Invalid WorldKV geometry")
        if _TIME_REMAP_FROM is not None and config.world_keep_ratio != 1.0:
            raise ValueError("WORLDKV_TIME_REMAP_FROM requires world_keep_ratio=1.0 (uncompressed frame rows)")
        if _ATTN_PROBE:
            height, width = _ATTN_PROBE_GRID
            assert height > 0 and width > 0 and height * width == tokens_per_frame, (
                "WORLDKV_ATTN_PROBE_GRID must match tokens_per_frame"
            )
        self.config = config
        self.num_layers = num_layers
        self.tokens_per_frame = tokens_per_frame
        self.history: list[MemoryRows | None] = [None] * num_layers
        self.next_frame = 0
        self.bank: dict[int, BankChunk] = {}
        self.pose: torch.Tensor | None = None
        self._frame_poses: torch.Tensor | None = None
        self._retrieved: tuple[BankChunk, ...] = ()
        self._retrieval_frames = 0
        self._device_retrieved: dict[int, tuple[MemoryRows, ...]] = {}
        self._assembly: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # (start token, exclusive end token, logit bias) for the last assembly in this forward.
        self.retrieved_attention_bias: tuple[int, int, float] | None = None
        self._probe_frame = -1
        self._probe_forward = -1
        self._prefetch_stream: torch.Stream | None = None
        self._prefetch_ready: dict[int, torch.Event] = {}
        self._active = False
        self._closed = False
        self._pending: dict[int, MemoryRows] = {}
        self._seen: set[int] = set()
        self._copy_stream: torch.Stream | None = None
        self._publication: torch.Event | None = None
        self._bank_allocator: ThreadPoolExecutor | None = None
        self._stop_allocator: weakref.finalize | None = None
        self._bank_allocation: Future[dict[torch.dtype, torch.Tensor]] | None = None
        self._bank_allocation_sizes: dict[torch.dtype, int] = {}
        self._staged_bank: tuple[MemoryRows, ...] | None = None
        self.evicted_chunks = 0
        self._release_bank: weakref.finalize | None = None
        if config.retrieval_frames and self._backend is None:
            limit = config.host_bank_limit_bytes or psutil.virtual_memory().total
            _HOST_BANKS.reserve(config.bank_bytes, limit)
            # Request-local caches are dropped rather than closed.
            self._release_bank = weakref.finalize(self, _HOST_BANKS.release, config.bank_bytes)

    def set_pose(self, pose: torch.Tensor, *, frame_poses: torch.Tensor | None = None) -> None:
        """Supply the representative C2W pose and optional per-frame poses in the session coordinate frame."""
        if self._active or self._closed:
            raise RuntimeError("Set camera pose only between WorldKV forwards")
        pose = pose.detach().to(device="cpu", dtype=torch.float64, copy=True)
        if pose.shape != (4, 4) or not torch.isfinite(pose).all():
            raise ValueError("WorldKV requires a finite 4x4 camera pose")
        rotation = pose[:3, :3]
        if (
            not torch.allclose(rotation.T @ rotation, torch.eye(3, dtype=pose.dtype), atol=1e-4)
            or not torch.allclose(torch.linalg.det(rotation), torch.tensor(1.0, dtype=pose.dtype), atol=1e-4)
            or not torch.allclose(pose[3], torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=pose.dtype))
        ):
            raise ValueError("WorldKV camera pose must be a rigid C2W transform")
        if CHUNK_POSE_SCORE and frame_poses is not None:
            frame_poses = frame_poses.detach().to(device="cpu", dtype=torch.float64, copy=True)
            if frame_poses.ndim != 3 or frame_poses.shape[1:] != (4, 4) or not torch.isfinite(frame_poses).all():
                raise ValueError("WorldKV requires finite camera frame poses with shape [frames, 4, 4]")
        else:
            frame_poses = None
        frame_poses_changed = self._frame_poses is not frame_poses and (
            self._frame_poses is None or frame_poses is None or not torch.equal(self._frame_poses, frame_poses)
        )
        if self.pose is None or not torch.equal(self.pose, pose) or frame_poses_changed:
            self._clear_retrieval()
        self.pose = pose
        self._frame_poses = frame_poses

    def _clear_retrieval(self) -> None:
        self._retrieved = ()
        self._retrieval_frames = 0
        if self._prefetch_stream is not None and self._prefetch_ready:
            self._prefetch_stream.synchronize()
        self._prefetch_ready.clear()
        self._device_retrieved.clear()
        self._assembly.clear()

    @property
    def can_park(self) -> bool:
        return self._backend is not None and not (self._active or self._closed or self._retrieval_frames)

    def _sync_staging(self) -> None:
        assert self._staging is not None
        if self._staging.device.type != "cpu":
            torch.accelerator.current_stream(self._staging.device).synchronize()

    def _put_chunk(self, key: str, rows: list[MemoryRows | None], offset: int) -> None:
        staging = self._staging
        assert staging is not None and self._backend is not None
        self._sync_staging()
        for layer, source in enumerate(rows):
            assert source is not None
            part = source.slice(offset, offset + staging.shape[3])
            for dst, src in zip(staging[layer], (part.key, part.value), strict=True):
                if src.shape != dst.shape or src.dtype != dst.dtype:
                    raise ValueError("WorldKV UMBP requires uniform layer shapes and dtype")
                dst.copy_(src)
        self._sync_staging()
        self._backend.put_tensor(key, staging)

    def _get_chunk(self, key: str) -> torch.Tensor:
        assert self._staging is not None and self._backend is not None
        self._sync_staging()
        self._backend.get_tensor(key, self._staging)
        return self._staging

    def _window_tokens(self) -> int:
        return min(self.next_frame, self.config.window_frames - self.config.retrieval_frames) * self.tokens_per_frame

    def snapshot_window(self, prefix: str, keys: list[str]) -> None:
        assert self._staging is not None and self.can_park
        for offset in range(0, self._window_tokens(), self._staging.shape[3]):
            key = f"{prefix}/window/{offset}"
            self._put_chunk(key, self.history, offset)
            keys.append(key)

    def restore_window(self, prefix: str) -> None:
        staging = self._staging
        assert staging is not None
        tokens = self._window_tokens()
        if not tokens:
            return
        # Build an independent window. The next get overwrites the entire staging buffer.
        shape = (1, tokens, *staging.shape[-2:])
        history = [MemoryRows(staging.new_empty(shape), staging.new_empty(shape)) for _ in range(self.num_layers)]
        for offset in range(0, tokens, staging.shape[3]):
            self._get_chunk(f"{prefix}/window/{offset}")
            for layer, rows in enumerate(history):
                part = rows.slice(offset, offset + staging.shape[3])
                part.key.copy_(staging[layer, 0])
                part.value.copy_(staging[layer, 1])
        self._sync_staging()
        self.history = history

    def _retrieved_rows(self, layer: int, device: torch.device) -> tuple[MemoryRows, ...]:
        if layer not in self._device_retrieved:
            rows = []
            for chunk in self._retrieved:
                resident = self._resident_rows(layer, chunk)
                if resident is not None and resident.key.device == device:
                    rows.append(resident)
                    continue
                if chunk.umbp_key is not None:
                    # The single selected chunk stays borrowed through all denoising forwards.
                    assert len(self._retrieved) == 1
                    staging = self._get_chunk(chunk.umbp_key)
                    for i in range(self.num_layers):
                        self._device_retrieved[i] = (MemoryRows(staging[i, 0], staging[i, 1]),)
                    return self._device_retrieved[layer]
                if chunk.ready is not None:
                    if device.type == "cuda":
                        torch.accelerator.current_stream(device).wait_event(chunk.ready)
                    else:
                        chunk.ready.synchronize()
                rows.append(chunk.layers[layer].to_kv_device(device))
            self._device_retrieved[layer] = tuple(rows)
        if layer in self._prefetch_ready:
            stream = torch.accelerator.current_stream(device)
            stream.wait_event(self._prefetch_ready.pop(layer))
            for retrieved in self._device_retrieved[layer]:
                retrieved.key.record_stream(stream)
                retrieved.value.record_stream(stream)
        return self._device_retrieved[layer]

    def _prefetch(self, device: torch.device) -> None:
        if not self.config.prefetch_kv or device.type != "cuda" or not self._retrieved or self._device_retrieved:
            return
        if self._prefetch_stream is None:
            self._prefetch_stream = torch.Stream(device=device)
        stream = self._prefetch_stream
        stream.wait_stream(torch.accelerator.current_stream(device))
        try:
            with stream:
                for layer in range(self.num_layers):
                    self._retrieved_rows(layer, device)
                    self._prefetch_ready[layer] = stream.record_event()
        except BaseException:
            stream.synchronize()
            raise

    def _resident_rows(self, layer: int, chunk: BankChunk) -> MemoryRows | None:
        # History keeps a full window until commit; attention excludes the
        # oldest current-chunk-sized prefix *before* that. Reuse this prefix
        # when pose retrieval selects it, without another GPU cache or copy.
        previous = self.history[layer]
        if previous is None or self.config.world_keep_ratio != 1:
            return None
        sink = min(self.config.sink_frames, self.next_frame) * self.tokens_per_frame
        tail_start = self.next_frame - (previous.tokens - sink) // self.tokens_per_frame
        if chunk.start < tail_start or chunk.start + chunk.frames > self.next_frame:
            return None
        start = sink + (chunk.start - tail_start) * self.tokens_per_frame
        end = start + chunk.frames * self.tokens_per_frame
        return previous.slice(start, end)

    def _wait_publication(self) -> None:
        if self._publication is not None:
            self._publication.synchronize()
            self._publication = None

    @property
    def bank_nbytes(self) -> int:
        return sum(chunk.nbytes for chunk in self.bank.values())

    def _retrieval_active(self) -> bool:
        return bool(self.config.retrieval_frames) and (_RETRIEVE_FROM is None or self.next_frame >= _RETRIEVE_FROM)

    def _retrieve(self, frames: int) -> tuple[BankChunk, ...]:
        if not self._retrieval_active():
            return ()
        if self.pose is None:
            raise ValueError("World retrieval requires an absolute camera pose for every chunk")
        recent_start = max(
            self.config.sink_frames,
            self.next_frame
            + frames
            - self.config.window_frames
            + self.config.sink_frames
            + self.config.retrieval_frames,
        )
        candidates = [
            chunk
            for chunk in self.bank.values()
            if chunk.start >= self.config.sink_frames and chunk.start + chunk.frames <= recent_start
        ]
        if not candidates:
            _log_retrieval(self, recent_start, [], None, [], ())
            return ()
        previous_pose = self.bank[next(reversed(self.bank))].pose if _FIXED_POSE_SCORE or CHUNK_POSE_SCORE else None
        frame_poses = self._frame_poses
        if CHUNK_POSE_SCORE and frame_poses is not None and all(chunk.frame_poses is not None for chunk in candidates):
            assert previous_pose is not None
            stationary = _is_stationary(self.pose, previous_pose)
            scores = []
            for chunk in candidates:
                assert chunk.frame_poses is not None
                scores.append(_chunk_pose_distance(frame_poses, chunk.frame_poses, stationary=stationary))
            distances = torch.stack(scores)
        else:
            distances = camera_distances(
                self.pose, torch.stack([chunk.pose for chunk in candidates]), previous_pose=previous_pose
            )
        ranked = torch.argsort(distances, stable=True).tolist()
        forced = next((start for lo, hi, start in _FORCE_RETRIEVE if lo <= self.next_frame <= hi), None)
        if forced is not None:
            chosen = tuple(chunk for chunk in candidates if chunk.start == forced)
            if not chosen:
                raise ValueError(f"WORLDKV_FORCE_RETRIEVE start {forced} is not a candidate at frame {self.next_frame}")
            _log_retrieval(self, recent_start, candidates, distances, ranked, chosen, forced)
            return chosen
        budget = self.config.retrieval_frames * self.tokens_per_frame
        selected = []
        for index in ranked:
            chunk = candidates[index]
            cost = chunk.tokens
            if cost <= budget:
                selected.append(chunk)
                budget -= cost
        selected = tuple(sorted(selected, key=lambda chunk: chunk.start))
        _log_retrieval(self, recent_start, candidates, distances, ranked, selected)
        return selected

    def _discard_bank_allocation(self) -> None:
        allocation, self._bank_allocation = self._bank_allocation, None
        self._bank_allocation_sizes = {}
        if allocation is not None:
            # Wait for completion without replacing an existing forward error
            # with a background allocation failure. Publication surfaces failures.
            allocation.exception()

    def _prefetch_bank_allocation(self, frames: int) -> None:
        if not self.config.prefetch_bank_allocation:
            return
        if not self.config.retrieval_frames or self.next_frame < self.config.sink_frames:
            return
        first = self.history[0]
        if first is None or first.key.device.type != "cuda":
            return
        count = self.tokens_per_frame + math.ceil((frames - 1) * self.tokens_per_frame * self.config.world_keep_ratio)
        sizes: dict[torch.dtype, int] = {}
        for rows in self.history:
            if rows is None:
                return
            self.config.validate_bank_capacity(
                self.num_layers,
                self.tokens_per_frame,
                rows.key.shape[2],
                rows.key.shape[3],
                rows.key.element_size(),
                frames,
            )
            for tensor in (rows.key, rows.value):
                sizes[tensor.dtype] = sizes.get(tensor.dtype, 0) + count * tensor.shape[2] * tensor.shape[3]
        if self._bank_allocation is not None:
            if sizes == self._bank_allocation_sizes:
                return
            self._discard_bank_allocation()
        if self._bank_allocator is None:
            self._bank_allocator = ThreadPoolExecutor(max_workers=1, thread_name_prefix="worldkv-bank")
            self._stop_allocator = weakref.finalize(self, self._bank_allocator.shutdown, wait=True)
        self._bank_allocation_sizes = sizes
        self._bank_allocation = self._bank_allocator.submit(_allocate_pinned_bank, sizes, first.key.device)

    def _bank_storage(self, sizes: dict[torch.dtype, int], asynchronous: bool) -> dict[torch.dtype, torch.Tensor]:
        if asynchronous and self._bank_allocation is not None and sizes == self._bank_allocation_sizes:
            allocation, self._bank_allocation = self._bank_allocation, None
            self._bank_allocation_sizes = {}
            storage = allocation.result()
        else:
            self._discard_bank_allocation()
            storage = {
                dtype: torch.empty(size, dtype=dtype, device="cpu", pin_memory=asynchronous)
                for dtype, size in sizes.items()
            }
        return storage

    def _prepare_staged_bank(self) -> None:
        if not self._commit or not self.config.layerwise_bank_copy or self.config.world_keep_ratio != 1:
            return
        if not self.config.retrieval_frames or self.next_frame < self.config.sink_frames:
            return
        if any(rows is None or rows.key.device.type != "cuda" for rows in self.history):
            return
        self._wait_publication()
        shapes = []
        sizes: dict[torch.dtype, int] = {}
        for rows in self.history:
            assert rows is not None
            self.config.validate_bank_capacity(
                self.num_layers,
                self.tokens_per_frame,
                rows.key.shape[2],
                rows.key.shape[3],
                rows.key.element_size(),
                self._frames,
            )
            for tensor in (rows.key, rows.value):
                shape = (1, self._frames * self.tokens_per_frame, *tensor.shape[2:])
                shapes.append((tensor.dtype, shape))
                sizes[tensor.dtype] = sizes.get(tensor.dtype, 0) + math.prod(shape)
        storage = self._bank_storage(sizes, True)
        offsets = dict.fromkeys(sizes, 0)
        targets = []
        for dtype, shape in shapes:
            count = math.prod(shape)
            targets.append(storage[dtype].narrow(0, offsets[dtype], count).view(shape))
            offsets[dtype] += count
        self._staged_bank = tuple(
            MemoryRows(targets[2 * layer], targets[2 * layer + 1]) for layer in range(self.num_layers)
        )

    def _stage_bank_layer(self, layer: int, source: MemoryRows) -> None:
        if self._staged_bank is None:
            return
        target = self._staged_bank[layer]
        if any(
            a.shape != b.shape or a.dtype != b.dtype
            for a, b in ((source.key, target.key), (source.value, target.value))
        ):
            # Geometry can change between chunks. Drain partial copies before
            # releasing their storage, then use the ordinary publication path.
            self._wait_publication()
            self._staged_bank = None
            return
        if self._copy_stream is None:
            self._copy_stream = torch.Stream(device=source.key.device)
        stream = self._copy_stream
        stream.wait_stream(torch.accelerator.current_stream(source.key.device))
        try:
            with stream:
                source.key.record_stream(stream)
                source.value.record_stream(stream)
                target.key.copy_(source.key, non_blocking=True)
                target.value.copy_(source.value, non_blocking=True)
                self._publication = stream.record_event()
        except BaseException:
            stream.synchronize()
            raise

    def _bank_with_chunk(self, chunk: BankChunk) -> tuple[dict[int, BankChunk], int]:
        bank = dict(self.bank)
        bank[chunk.start] = chunk
        size = sum(entry.nbytes for entry in bank.values())
        evicted = 0
        while size > self.config.bank_bytes:
            oldest = next(iter(bank))
            size -= bank.pop(oldest).nbytes
            evicted += 1
        return bank, evicted

    def _publish_bank(self, replacement: list[MemoryRows | None]) -> tuple[dict[int, BankChunk], int]:
        if not self.config.retrieval_frames or self.next_frame < self.config.sink_frames:
            return dict(self.bank), 0
        assert self.pose is not None
        if self._backend is not None:
            assert self._staging is not None
            key = f"{self._prefix}/{self.next_frame}"
            chunk = BankChunk(
                self.next_frame,
                self._frames,
                self.pose.clone(),
                (),
                frame_poses=self._frame_poses,
                umbp_key=key,
                kv_bytes=self._staging.nbytes,
                tokens=self._staging.shape[3],
            )
            # Plan FIFO before writing. A failed put leaves the old bank intact.
            result = self._bank_with_chunk(chunk)
            assert replacement[0] is not None
            self._put_chunk(key, replacement, replacement[0].tokens - chunk.tokens)
            return result
        # forward checks that all layers succeeded before publication. A shape
        # fallback discards staged storage, and copy failures abort the forward.
        if self._staged_bank is not None:
            return self._bank_with_chunk(
                BankChunk(
                    self.next_frame,
                    self._frames,
                    self.pose.clone(),
                    self._staged_bank,
                    self._publication,
                    frame_poses=self._frame_poses,
                )
            )
        self._wait_publication()
        sources = []
        for rows in replacement:
            assert rows is not None
            sources.append(
                world_compress(
                    rows.slice(-self._frames * self.tokens_per_frame),
                    self.tokens_per_frame,
                    self.config.world_keep_ratio,
                    self.config.world_score,
                )
            )
        device = sources[0].key.device
        asynchronous = device.type == "cuda"
        # PyTorch's pinned allocator caches freed blocks after FIFO eviction.
        # Never overwrite a live bank entry: publication can still fail below.
        # One allocation per dtype and publication, rather than two per layer.
        # Each bank chunk owns its backing storage; views never overlap or reuse
        # a live entry. Grouping by dtype also permits different layer geometry.
        tensors = [tensor for rows in sources for tensor in (rows.key, rows.value)]
        sizes: dict[torch.dtype, int] = {}
        for tensor in tensors:
            sizes[tensor.dtype] = sizes.get(tensor.dtype, 0) + tensor.numel()
        storage = self._bank_storage(sizes, asynchronous)
        offsets = dict.fromkeys(sizes, 0)
        targets = []
        for tensor in tensors:
            offset = offsets[tensor.dtype]
            targets.append(storage[tensor.dtype].narrow(0, offset, tensor.numel()).view(tensor.shape))
            offsets[tensor.dtype] += tensor.numel()
        layers = tuple(MemoryRows(targets[2 * layer], targets[2 * layer + 1]) for layer in range(len(sources)))
        ready = None
        if asynchronous:
            if self._copy_stream is None:
                self._copy_stream = torch.Stream(device=device)
            stream = self._copy_stream
            stream.wait_stream(torch.accelerator.current_stream(device))
            try:
                with stream:
                    for source, target in zip(sources, layers):
                        # Mark before enqueueing, including the partial-copy
                        # failure path and compressed temporary rows.
                        source.key.record_stream(stream)
                        source.value.record_stream(stream)
                        target.key.copy_(source.key, non_blocking=True)
                        target.value.copy_(source.value, non_blocking=True)
                    ready = stream.record_event()
                self._publication = ready
            except BaseException:
                stream.synchronize()
                raise
        else:
            for source, target in zip(sources, layers):
                target.key.copy_(source.key)
                target.value.copy_(source.value)
        chunk = BankChunk(
            self.next_frame, self._frames, self.pose.clone(), layers, ready, frame_poses=self._frame_poses
        )
        return self._bank_with_chunk(chunk)

    @contextmanager
    def forward(self, start_frame: int, frames: int, *, commit: bool) -> Iterator[None]:
        if self._closed or self._active:
            raise RuntimeError("WorldKV is closed or already in a forward")
        if start_frame != self.next_frame or frames <= 0:
            raise ValueError("WorldKV chunks must be contiguous and nonempty")
        self.config.validate_chunk_frames(frames)
        if self._frame_poses is not None and len(self._frame_poses) != frames:
            raise ValueError("WorldKV requires one camera pose per chunk frame")
        success = False
        if self._retrieval_frames != frames:
            self._clear_retrieval()
            self._retrieved = self._retrieve(frames)
            self._retrieval_frames = frames
        self._active = True
        self._frames = frames
        self._commit = commit
        try:
            if _ATTN_PROBE:
                self._probe_forward = self._probe_forward + 1 if self._probe_frame == self.next_frame else 0
                self._probe_frame = self.next_frame
            self._prefetch_bank_allocation(frames)
            self._prepare_staged_bank()
            yield
            if len(self._seen) != self.num_layers:
                raise RuntimeError("WorldKV forward did not execute all layers")
            if commit:
                # No attention consumer remains after the output head succeeds.
                # Ordinary uncompressed D2H borrows the replacement's tail;
                # layerwise D2H has already queued copies from pending KV.
                # Canonical history/bank are assigned only after both succeed.
                self._clear_retrieval()
                replacement: list[MemoryRows | None] = [
                    self._retained(i, self._pending.pop(i)) for i in range(self.num_layers)
                ]
                bank, evicted = self._publish_bank(replacement)
                previous_bank = self.bank
                self.history, self.bank = replacement, bank
                if evicted and self._backend is not None:
                    self._backend.drop([c.umbp_key for i, c in previous_bank.items() if i not in bank and c.umbp_key])
                self.next_frame += frames
                self.pose = None
                if evicted and not self.evicted_chunks:
                    logger.warning(
                        "WorldKV bank reached bank_bytes=%d at latent frame %d; the oldest chunks are now "
                        "evicted and can no longer be retrieved on revisits. Raise worldkv.bank_bytes to "
                        "cover the full trajectory.",
                        self.config.bank_bytes,
                        self.next_frame,
                    )
                self.evicted_chunks += evicted
            success = True
        finally:
            if not success:
                self._discard_bank_allocation()
                self._wait_publication()
            self._staged_bank = None
            self._pending.clear()
            self._seen.clear()
            self.retrieved_attention_bias = None
            self._active = False
            if not success or commit:
                self._clear_retrieval()

    def _retained(self, layer: int, current: MemoryRows) -> MemoryRows:
        previous = self.history[layer]
        if previous is None:
            return current
        capacity = (self.config.window_frames - self.config.retrieval_frames) * self.tokens_per_frame
        previous_capacity = capacity - current.tokens
        count = previous.tokens
        if count <= previous_capacity:
            slices = [slice(None)]
        else:
            sink = min(self.config.sink_frames * self.tokens_per_frame, count)
            tail = previous_capacity - sink
            slices = [slice(0, sink)]
            if tail:
                slices.append(slice(count - tail, count))
        # Slice before concatenation: never allocate a full old+current window
        # only to copy it again during truncation. All slices are temporary
        # views, and the one concatenation per tensor owns exactly retained KV.
        return MemoryRows(
            torch.cat([*(previous.key[:, part] for part in slices), current.key], 1),
            torch.cat([*(previous.value[:, part] for part in slices), current.value], 1),
        )

    @torch.no_grad()
    def _probe_attention(
        self,
        layer: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        counts: tuple[int, int, int, int],
        *,
        repeat: int = 1,
        bias: float | None = None,
    ) -> None:
        assert _ATTN_PROBE
        sink, retrieved, _, current = counts
        logical_retrieved = retrieved // repeat
        samples = min(64, current)
        indices = torch.arange(samples, device=query.device) * (current - 1) // max(1, samples - 1)
        spatial_mass = {}
        with torch.autocast(query.device.type, enabled=False):
            # Full, non-causal attention for the selected current queries.
            q = query[0, indices].transpose(0, 1).float()
            logits = q @ key[0].permute(1, 2, 0).float()
            logits.mul_(query.shape[-1] ** -0.5)
            if bias is not None:
                logits[..., sink : sink + retrieved].add_(bias)
            weights = logits.softmax(dim=-1)
            per_head = torch.stack([part.sum(-1).mean(-1) for part in weights.split(counts, dim=-1)], dim=-1)
            relative_change = 0.0
            if retrieved:
                v = value[0].transpose(0, 1).float()
                full = weights @ v
                del weights
                # Compressed bank rows lack frame-local grid positions.
                if self.config.world_keep_ratio == 1.0:
                    spatial_mass = _retrieved_spatial_mass(
                        logits[..., sink : sink + logical_retrieved], indices, *_ATTN_PROBE_GRID
                    )
                # Mask scratch logits and recompute softmax for stable renormalization.
                logits[..., sink : sink + retrieved] = -math.inf
                without = logits.softmax(dim=-1) @ v
                relative_change = ((full - without).norm(dim=-1) / full.norm(dim=-1).clamp_min(1e-12)).mean().item()
        segments = ("sink", "retrieved", "recent", "current")
        record = {
            "next_frame": self.next_frame,
            "layer": layer,
            "forward_index": self._probe_forward,
            "commit": self._commit,
            "tokens": dict(zip(segments, counts)),
            "logical_retrieved_tokens": logical_retrieved,
            "mean_mass": dict(zip(segments, per_head.mean(0).tolist())),
            "max_head_retrieved_mass": per_head[:, 1].max().item(),
            "relative_output_change": relative_change,
            **spatial_mass,
        }
        if _RETRIEVED_LOGIT_BIAS is not None:
            record["retrieved_logit_bias"] = bias if bias is not None else 0.0
        with open(_ATTN_PROBE, "a") as f:
            f.write(json.dumps(record) + "\n")

    def assemble(
        self, layer: int, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._active or layer in self._seen or not 0 <= layer < self.num_layers:
            raise RuntimeError("Each WorldKV layer must execute exactly once per forward")
        if key.ndim != 4 or key.shape != value.shape or query.shape != key.shape or key.shape[0] != 1:
            raise ValueError("WorldKV requires matching single-sequence Q/K/V [1,T,H,D]")
        if key.shape[1] != self._frames * self.tokens_per_frame:
            raise ValueError("Current token count does not match WorldKV geometry")
        self.config.validate_bank_capacity(
            self.num_layers,
            self.tokens_per_frame,
            key.shape[2],
            key.shape[3],
            key.element_size(),
            self._frames,
            frame_pose_bytes=self._frame_poses.nbytes if self._frame_poses is not None else 0,
        )
        self._seen.add(layer)
        if self._commit:
            # These slices must own storage: QKV projections otherwise keep Q
            # and the unselected tokens alive after a compression/commit.
            self._pending[layer] = MemoryRows(key.detach().clone(), value.detach().clone())
            self._stage_bank_layer(layer, self._pending[layer])
        previous = self.history[layer]
        current_count = key.shape[1]
        probe = layer in _ATTN_PROBE_LAYERS
        self.retrieved_attention_bias = None
        if previous is None:
            if probe:
                self._probe_attention(layer, query, key, value, (0, 0, 0, current_count))
            return key, value
        self._prefetch(key.device)
        remap = _TIME_REMAP_FROM is not None and self.next_frame >= _TIME_REMAP_FROM and bool(self._retrieved)
        repeat = _RETRIEVED_REPEAT if remap else 1
        bias = _RETRIEVED_LOGIT_BIAS if remap else None
        remap_log = _RETRIEVAL_LOG if remap and len(self._seen) == 1 else None
        assembled = self._assembly.get(layer)
        if assembled is not None:
            assembled_key, assembled_value = assembled
            assembled_key[:, -current_count:].copy_(key)
            assembled_value[:, -current_count:].copy_(value)
            if not (probe or remap_log or bias is not None):
                return assembled
        # Canonical history is an uncompressed sink followed by a contiguous
        # recent suffix. Its boundaries are known on the host, even for short
        # chunks. Avoid a GPU nonzero/scalar read and a gathered copy per layer.
        sink_count = min(self.config.sink_frames, self.next_frame) * self.tokens_per_frame
        # Before retrieval starts, the retrieval slot holds recent frames instead (the native layout).
        reserved = self.config.retrieval_frames if self._retrieval_active() else 0
        tail_start = max(
            self.config.sink_frames,
            self.next_frame + self._frames - self.config.window_frames + self.config.sink_frames + reserved,
        )
        tail_count = min(
            previous.tokens - sink_count,
            max(0, self.next_frame - tail_start) * self.tokens_per_frame,
        )
        remaps = []
        if remap and (assembled is None or remap_log):
            tail_frames = tail_count // self.tokens_per_frame
            retrieved_frames = sum(chunk.frames for chunk in self._retrieved)
            start = self.next_frame - tail_frames - retrieved_frames
            # _retrieve sorts by start, and _retrieved_rows preserves that order.
            for chunk in self._retrieved:
                new_start = chunk.start if _TIME_REMAP_ZERO else start
                remaps.append((chunk.start, new_start, new_start - chunk.start))
                start += chunk.frames
        if assembled is None:
            keys, values = [previous.key[:, :sink_count]], [previous.value[:, :sink_count]]
            for index, retrieved in enumerate(self._retrieved_rows(layer, key.device)):
                keys.append(_rotate_retrieved_time(retrieved.key, remaps[index][2]) if remaps else retrieved.key)
                values.append(retrieved.value)
            if repeat > 1:
                # Repeat tensor references for the whole retrieved segment before concatenation.
                keys[1:] *= repeat
                values[1:] *= repeat
            if tail_count:
                keys.append(previous.key[:, -tail_count:])
                values.append(previous.value[:, -tail_count:])
            keys.append(key)
            values.append(value)
            assembled = torch.cat(keys, 1), torch.cat(values, 1)
            if self.config.reuse_attention_kv:
                self._assembly[layer] = assembled
        if remap_log:
            record = {
                "kind": "remap",
                "next_frame": self.next_frame,
                "chunks": remaps,
                "zero": _TIME_REMAP_ZERO,
                "repeat": repeat,
            }
            with open(remap_log, "a") as f:
                f.write(json.dumps(record) + "\n")
        if probe or bias is not None:
            retrieved_count = assembled[0].shape[1] - sink_count - tail_count - current_count
            if bias is not None:
                self.retrieved_attention_bias = (sink_count, sink_count + retrieved_count, bias)
            if probe:
                counts = (sink_count, retrieved_count, tail_count, current_count)
                self._probe_attention(layer, query, *assembled, counts, repeat=repeat, bias=bias)
        return assembled

    def close(self) -> None:
        self._discard_bank_allocation()
        if self._stop_allocator is not None:
            self._stop_allocator()
        self._bank_allocator = None
        self._wait_publication()
        self._staged_bank = None
        self.history = [None] * self.num_layers
        self._pending.clear()
        self._seen.clear()
        if self._backend is not None:
            self._backend.drop([c.umbp_key for c in self.bank.values() if c.umbp_key])
            self._backend = None
            self._staging = None
        self.bank.clear()
        self.pose = None
        self._frame_poses = None
        self._clear_retrieval()
        self._closed = True
        self._copy_stream = None
        self._prefetch_stream = None
        if self._release_bank is not None:
            self._release_bank()
