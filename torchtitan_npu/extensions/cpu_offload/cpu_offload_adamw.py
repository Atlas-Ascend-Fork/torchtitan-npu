# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""AdamW with CPU canonical tensors and NPU functional updates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.optim._functional
import torch_npu
from torch import Tensor

from torchtitan_npu.extensions.cpu_offload.runtime import (
    GradientClipChannel,
    local_tensor,
    require_cpu_tensor,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from torchtitan_npu.extensions.cpu_offload.staging import CpuStaging

_BATCH_BYTES = 64 * 1024 * 1024


@dataclass(slots=True)
class _AdamWWork:
    parameter: Tensor
    gradient: Tensor
    exp_avg: Tensor
    exp_avg_sq: Tensor


@dataclass(slots=True)
class _AdamWBatchWork:
    entries: tuple[_AdamWEntry, ...]
    works: tuple[_AdamWWork, ...]
    h2d: tuple[Any, ...] = ()
    buffer_keys: tuple[tuple[int, int, torch.dtype], ...] = ()


@dataclass(slots=True)
class _AdamWEntry:
    parameter: Tensor
    group: dict[str, Any]
    state: dict[str, Tensor]
    canonical: tuple[Tensor, Tensor, Tensor, Tensor]


class CpuOffloadAdamW(torch.optim.AdamW):
    """Keep standard AdamW state on CPU and execute each update on NPU."""

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
        foreach: bool | None = None,
        capturable: bool = False,
        differentiable: bool = False,
        fused: bool | None = None,
        staging: CpuStaging,
        clip_channel: GradientClipChannel | None = None,
        offload_states: bool = True,
    ) -> None:
        unsupported = {
            "foreach": bool(foreach),
            "amsgrad": amsgrad,
            "capturable": capturable,
            "differentiable": differentiable,
        }
        if option := next((name for name, enabled in unsupported.items() if enabled), None):
            raise ValueError(f"CPU-offloaded AdamW does not support {option}")

        # Normalize per-group fused overrides before the base optimizer adds
        # its defaults. The CPU bookkeeping optimizer must not retain a group
        # level fused flag: the NPU update path is selected once for all groups.
        param_items = (params,) if isinstance(params, dict) else params
        normalized_params: list[Any] = []
        group_fused: list[bool] = []
        for item in param_items:
            if isinstance(item, dict):
                group = cast("dict[str, Any]", dict(item))
                if "fused" in group:
                    group_fused.append(bool(group.pop("fused")))
                normalized_params.append(group)
            else:
                normalized_params.append(item)
        requested_fused = None if fused is None else bool(fused)
        if len(set(group_fused)) > 1:
            raise ValueError("CPU-offloaded AdamW requires one fused choice across parameter groups")
        if requested_fused is not None and any(value != requested_fused for value in group_fused):
            raise ValueError("CPU-offloaded AdamW fused argument conflicts with a parameter group")
        # The base optimizer tracks CPU tensors; fused updates use NPU work tensors.
        self._npu_fused = requested_fused if requested_fused is not None else (group_fused[0] if group_fused else False)
        self._staging = staging
        self._clip_channel = clip_channel
        self._offload_states = offload_states
        self._compute_device = staging.device  # pyrefly: ignore [read-only]
        # Two ping-pong flat slabs per (kind, dtype), bounded by 2 * _BATCH_BYTES.
        self._work_buffers: dict[tuple[int, int, torch.dtype], Tensor] = {}
        self._d2h_stream: Any = None
        # Fused AdamW increments its singleton state-step tensor in place.
        # Keep one device scalar per parameter so the CPU checkpoint scalar is
        # copied only when the parameter first enters the NPU update path.
        self._step_work_buffers: dict[int, tuple[Tensor, Tensor]] = {}
        super().__init__(
            normalized_params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=False,
            maximize=maximize,
            foreach=False,
            capturable=False,
            differentiable=False,
            fused=False,
        )
        for group in self.param_groups:
            if option := next((name for name in unsupported if group.get(name)), None):
                raise ValueError(f"CPU-offloaded AdamW does not support {option}")

    def materialize_state(self) -> None:
        """Create the standard AdamW state directly on canonical CPU storage.

        Materialization is eager by design: the CPU-offload pipeline stages
        state to the NPU from the first step on, and checkpointing material-
        izes optimizer state the same way (``init_optim_state``), so the
        canonical storage must exist before the first ``step()`` instead of
        being created lazily on the NPU.
        """
        for group in self.param_groups:
            for parameter in group["params"]:
                require_cpu_tensor(parameter, what="AdamW parameters")
                state = self.state[parameter]
                if state:
                    if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                        raise RuntimeError("unexpected AdamW state keys")
                    if not self._offload_states:
                        for key in ("exp_avg", "exp_avg_sq"):
                            if state[key].device.type != self._compute_device.type:
                                state[key] = state[key].to(self._compute_device)
                    continue
                state["step"] = torch.tensor(0.0)
                state["exp_avg"] = self._momentum_like(parameter)
                state["exp_avg_sq"] = self._momentum_like(parameter)

    def _momentum_like(self, parameter: Tensor) -> Tensor:
        """Allocate a moment mirroring the parameter; NPU-resident when the
        optimizer state does not join the CPU-offload plane."""
        moment = torch.zeros_like(parameter, memory_format=torch.preserve_format)
        if not self._offload_states:
            moment = moment.to(self._compute_device)
        return moment

    def _get_d2h_stream(self) -> Any:
        """Return a dedicated D2H stream on NPU so H2D and D2H overlap full-duplex."""
        d2h_stream = getattr(self, "_d2h_stream", None)
        if d2h_stream is not None:
            return d2h_stream
        if self._compute_device.type == "npu":
            d2h_stream = torch_npu.npu.Stream(device=self._compute_device)
            self._d2h_stream = d2h_stream
            return d2h_stream
        return self._staging.stream

    def _step_work_buffer(self, parameter: Tensor, state: dict[str, Tensor]) -> Tensor:
        """Return the persistent NPU step scalar for one parameter.

        The CPU ``step`` tensor remains canonical for checkpointing. The
        fused functional optimizer increments this device scalar in place, so
        only the first use after construction or checkpoint loading performs a
        CPU-to-NPU copy.
        """
        key = id(parameter)
        cached = self._step_work_buffers.get(key)
        if cached is None or cached[0] is not parameter:
            step_work = state["step"].to(self._compute_device, copy=True)
            self._step_work_buffers[key] = (parameter, step_work)
            return step_work
        return cached[1]

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # The loaded CPU step values may differ from the device scalars used by
        # fused AdamW, so force lazy reinitialization on the next step.
        self._step_work_buffers.clear()
        super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.materialize_state()
        compute_stream = torch_npu.npu.current_stream(self._compute_device)
        h2d_stream = self._staging.stream
        d2h_stream = self._get_d2h_stream()
        entries: list[_AdamWEntry] = []
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                local_parameter = local_tensor(parameter)
                local_gradient = local_tensor(parameter.grad)
                state = self.state[parameter]
                local_exp_avg = local_tensor(state["exp_avg"])
                local_exp_avg_sq = local_tensor(state["exp_avg_sq"])
                canonical = (
                    local_parameter,
                    local_gradient,
                    local_exp_avg,
                    local_exp_avg_sq,
                )
                if local_parameter.device.type != "cpu" or local_gradient.device.type != "cpu":
                    raise ValueError("CPU-offloaded AdamW requires CPU parameter and gradient storage")
                expected_state_device = "cpu" if self._offload_states else self._compute_device.type
                if (
                    local_exp_avg.device.type != expected_state_device
                    or local_exp_avg_sq.device.type != expected_state_device
                ):
                    raise ValueError(
                        "CPU-offloaded AdamW optimizer state must be "
                        f"{expected_state_device}-resident, got exp_avg on "
                        f"{local_exp_avg.device} and exp_avg_sq on {local_exp_avg_sq.device}"
                    )
                if any(tensor.is_complex() for tensor in canonical):
                    raise ValueError("CPU-offloaded AdamW does not support complex tensors")

                entries.append(_AdamWEntry(parameter, group, state, canonical))

        batches = tuple(self._iter_entry_batches(tuple(entries)))
        try:
            if batches:
                if self._compute_device.type == "npu":
                    h2d_stream.wait_stream(compute_stream)
                # Pre-size two ping-pong slabs per (kind, dtype) so the loop
                # does zero per-batch allocations and stays bounded by 2 * _BATCH_BYTES.
                self._reserve_work_buffers(batches, h2d_stream)
                slot_d2h: list[tuple[Any, ...]] = [(), ()]
                current = self._enqueue_batch(0, batches[0], compute_stream, prior_d2h=slot_d2h[0])
                for index in range(len(batches)):
                    slot = index % 2
                    next_slot = (index + 1) % 2
                    next_batch = (
                        self._enqueue_batch(
                            next_slot, batches[index + 1], compute_stream, prior_d2h=slot_d2h[next_slot]
                        )
                        if index + 1 < len(batches)
                        else None
                    )
                    for handle in current.h2d:
                        handle.wait_on(compute_stream)
                    with torch_npu.npu.stream(compute_stream):
                        for entry, work in zip(current.entries, current.works, strict=True):
                            if self._clip_channel is not None:
                                self._clip_channel.apply_pending(work.gradient)
                            self._update_one(entry, work)
                            if work.gradient.device.type == "npu":
                                work.gradient.record_stream(compute_stream)
                            torch.autograd.graph.increment_version(entry.parameter)
                        for key in current.buffer_keys:
                            slab = self._work_buffers.get(key)
                            if slab is not None and slab.device.type == "npu":
                                slab.record_stream(compute_stream)
                    slot_d2h[slot] = self._submit_batch_d2h(current, compute_stream, d2h_stream)
                    if next_batch is not None:
                        current = next_batch
        finally:
            self._staging.wait()
        return loss

    def _iter_entry_batches(self, entries: tuple[_AdamWEntry, ...]) -> Iterable[tuple[_AdamWEntry, ...]]:
        batch: list[_AdamWEntry] = []
        batch_bytes = 0
        for entry in entries:
            entry_bytes = sum(
                tensor.numel() * tensor.element_size()
                for tensor in entry.canonical
                if self._offload_states or tensor is entry.canonical[0] or tensor is entry.canonical[1]
            )
            if batch and batch_bytes + entry_bytes > _BATCH_BYTES:
                yield tuple(batch)
                batch = []
                batch_bytes = 0
            batch.append(entry)
            batch_bytes += entry_bytes
        if batch:
            yield tuple(batch)

    @staticmethod
    def _copy_groups(sources: list[Tensor], destinations: list[Tensor]) -> list[tuple[list[Tensor], list[Tensor]]]:
        groups: dict[
            tuple[torch.dtype, torch.dtype, torch.device, torch.device],
            tuple[list[Tensor], list[Tensor]],
        ] = {}
        for source, destination in zip(sources, destinations, strict=True):
            key = (source.dtype, destination.dtype, source.device, destination.device)
            group = groups.setdefault(key, ([], []))
            group[0].append(source)
            group[1].append(destination)
        return list(groups.values())

    def _ensure_slot_slab(self, slot: int, kind: int, dtype: torch.dtype, numel: int, stream: Any) -> Tensor:
        key = (slot, kind, dtype)
        slab = self._work_buffers.get(key)
        if slab is None or slab.numel() < numel:
            if slab is not None and self._compute_device.type == "npu":
                # Drain pending transfers before retiring an undersized slab.
                self._staging.wait()
            if self._compute_device.type == "npu":
                with torch_npu.npu.stream(stream):
                    slab = torch.empty(numel, dtype=dtype, device=self._compute_device)
            else:
                slab = torch.empty(numel, dtype=dtype, device=self._compute_device)
            self._work_buffers[key] = slab
        return slab

    def _reserve_work_buffers(self, batches: Sequence[tuple[_AdamWEntry, ...]], stream: Any) -> None:
        """Pre-warm the two ping-pong slabs so the bucket loop never reallocates."""
        max_numels: dict[tuple[int, int, torch.dtype], int] = {}
        pending = getattr(self._clip_channel, "_pending", None) if self._clip_channel is not None else None
        cached_grad_ids = pending.gradients if pending is not None else ()
        for index, batch_entries in enumerate(batches):
            slot = index % 2
            totals: dict[tuple[int, torch.dtype], int] = {}
            for entry in batch_entries:
                parameter, gradient, exp_avg, exp_avg_sq = entry.canonical
                totals[(0, parameter.dtype)] = totals.get((0, parameter.dtype), 0) + parameter.numel()
                if id(entry.parameter) not in cached_grad_ids:
                    totals[(1, gradient.dtype)] = totals.get((1, gradient.dtype), 0) + gradient.numel()
                if self._offload_states:
                    totals[(2, exp_avg.dtype)] = totals.get((2, exp_avg.dtype), 0) + exp_avg.numel()
                    totals[(3, exp_avg_sq.dtype)] = totals.get((3, exp_avg_sq.dtype), 0) + exp_avg_sq.numel()
            for (kind, dtype), total in totals.items():
                key = (slot, kind, dtype)
                if total > max_numels.get(key, 0):
                    max_numels[key] = total
        for (slot, kind, dtype), numel in max_numels.items():
            self._ensure_slot_slab(slot, kind, dtype, numel, stream)

    def _slot_views(
        self, slot: int, kind: int, tensors: list[Tensor], stream: Any
    ) -> tuple[list[Tensor], list[tuple[int, int, torch.dtype]]]:
        """Carve contiguous non-overlapping views from this slot's flat slab."""
        totals: dict[torch.dtype, int] = {}
        for tensor in tensors:
            totals[tensor.dtype] = totals.get(tensor.dtype, 0) + tensor.numel()
        slabs = {
            dtype: self._ensure_slot_slab(slot, kind, dtype, total_numel, stream)
            for dtype, total_numel in totals.items()
        }
        offsets: dict[torch.dtype, int] = {}
        views: list[Tensor] = []
        for tensor in tensors:
            numel = tensor.numel()
            offset = offsets.get(tensor.dtype, 0)
            end = offset + numel
            offsets[tensor.dtype] = end
            views.append(slabs[tensor.dtype][offset:end].view(tensor.shape))
        keys = [(slot, kind, dtype) for dtype in totals]
        return views, keys

    def _enqueue_batch(
        self, slot: int, entries: tuple[_AdamWEntry, ...], compute_stream: Any, *, prior_d2h: Sequence[Any] = ()
    ) -> _AdamWBatchWork:
        h2d_stream = self._staging.stream
        # Device-side reuse fence: wait for the previous occupant's D2H on this
        # slot before overwriting the slot's slabs, without blocking the host.
        for handle in prior_d2h:
            handle.wait_on(h2d_stream)

        cached_gradients: list[Tensor | None] = []
        uncached_grad_tensors: list[Tensor] = []
        param_tensors: list[Tensor] = []
        exp_avg_tensors: list[Tensor] = []
        exp_avg_sq_tensors: list[Tensor] = []
        for entry in entries:
            parameter, gradient, exp_avg, exp_avg_sq = entry.canonical
            cached_gradient = (
                self._clip_channel.take_gradient(entry.parameter, gradient) if self._clip_channel is not None else None
            )
            if cached_gradient is not None:
                working_gradient = cached_gradient.view_as(gradient)
                if working_gradient.device.type == "npu":
                    working_gradient.record_stream(compute_stream)
                cached_gradients.append(working_gradient)
            else:
                cached_gradients.append(None)
                uncached_grad_tensors.append(gradient)
            param_tensors.append(parameter)
            if self._offload_states:
                exp_avg_tensors.append(exp_avg)
                exp_avg_sq_tensors.append(exp_avg_sq)

        buffer_keys: list[tuple[int, int, torch.dtype]] = []
        grad_views, grad_keys = self._slot_views(slot, 1, uncached_grad_tensors, h2d_stream)
        param_views, param_keys = self._slot_views(slot, 0, param_tensors, h2d_stream)
        buffer_keys.extend(grad_keys)
        buffer_keys.extend(param_keys)
        if self._offload_states:
            exp_avg_views, exp_avg_keys = self._slot_views(slot, 2, exp_avg_tensors, h2d_stream)
            exp_avg_sq_views, exp_avg_sq_keys = self._slot_views(slot, 3, exp_avg_sq_tensors, h2d_stream)
            buffer_keys.extend(exp_avg_keys)
            buffer_keys.extend(exp_avg_sq_keys)
        else:
            exp_avg_views = []
            exp_avg_sq_views = []

        grad_view_iter = iter(grad_views)
        works: list[_AdamWWork] = []
        h2d_sources: list[Tensor] = []
        h2d_destinations: list[Tensor] = []
        for idx, entry in enumerate(entries):
            parameter, gradient, exp_avg, exp_avg_sq = entry.canonical
            cached = cached_gradients[idx]
            if cached is not None:
                working_gradient = cached
            else:
                working_gradient = next(grad_view_iter)
                h2d_sources.append(gradient)
                h2d_destinations.append(working_gradient)
            param_dst = param_views[idx]
            h2d_sources.append(parameter)
            h2d_destinations.append(param_dst)
            if self._offload_states:
                exp_avg_dst = exp_avg_views[idx]
                exp_avg_sq_dst = exp_avg_sq_views[idx]
                h2d_sources.extend((exp_avg, exp_avg_sq))
                h2d_destinations.extend((exp_avg_dst, exp_avg_sq_dst))
                works.append(_AdamWWork(param_dst, working_gradient, exp_avg_dst, exp_avg_sq_dst))
            else:
                works.append(_AdamWWork(param_dst, working_gradient, exp_avg, exp_avg_sq))

        handles = tuple(
            self._staging.submit_h2d_batch(group_sources, group_destinations, stream=h2d_stream)
            for group_sources, group_destinations in self._copy_groups(h2d_sources, h2d_destinations)
        )
        return _AdamWBatchWork(entries, tuple(works), handles, tuple(buffer_keys))

    def _update_one(self, entry: _AdamWEntry, work: _AdamWWork) -> None:
        # Preserve the configured NPU update kernel. Canonical tensors and the
        # checkpoint step remain on the host when optimizer state offload is enabled.
        gradient = -work.gradient if entry.group["maximize"] else work.gradient
        lr = entry.group["lr"]
        beta1, beta2 = entry.group["betas"]
        weight_decay = entry.group["weight_decay"]
        eps = entry.group["eps"]

        if getattr(self, "_npu_fused", False):
            step_work = self._step_work_buffer(entry.parameter, entry.state)
            torch.optim._functional.adamw(
                [work.parameter],
                [gradient],
                [work.exp_avg],
                [work.exp_avg_sq],
                [],
                [step_work],
                foreach=False,
                fused=True,
                capturable=False,
                differentiable=False,
                amsgrad=False,
                beta1=beta1,
                beta2=beta2,
                lr=lr,
                weight_decay=weight_decay,
                eps=eps,
                maximize=False,
            )
            entry.state["step"] += 1
        else:
            entry.state["step"] += 1
            step = int(entry.state["step"].item())
            bias_correction1 = 1 - beta1**step
            bias_correction2 = 1 - beta2**step
            step_size = lr / bias_correction1
            bias_correction2_sqrt = math.sqrt(bias_correction2)
            if weight_decay != 0:
                work.parameter.mul_(1 - lr * weight_decay)
            work.exp_avg.lerp_(gradient, 1 - beta1)
            work.exp_avg_sq.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
            denom = (work.exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)
            work.parameter.addcdiv_(work.exp_avg, denom, value=-step_size)

    def _submit_batch_d2h(self, batch: _AdamWBatchWork, compute_stream: Any, transfer_stream: Any) -> tuple[Any, ...]:
        sources: list[Tensor] = []
        destinations: list[Tensor] = []
        for entry, work in zip(batch.entries, batch.works, strict=True):
            sources.append(work.parameter)
            destinations.append(entry.canonical[0])
            if self._offload_states:
                sources.extend((work.exp_avg, work.exp_avg_sq))
                destinations.extend((entry.canonical[2], entry.canonical[3]))
        return tuple(
            self._staging.submit_d2h_batch(
                group_sources,
                group_destinations,
                producer_stream=compute_stream,
                stream=transfer_stream,
            )
            for group_sources, group_destinations in self._copy_groups(sources, destinations)
        )
