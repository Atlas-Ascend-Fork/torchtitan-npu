# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the BSD-style license found in LICENSE.

"""Adapt upstream healing callbacks to CPU transport and live NPU shards."""

import copy
from contextlib import nullcontext
from datetime import timedelta
from inspect import signature
from threading import Event
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import torch_npu
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_flatten, tree_unflatten
from torchft.manager import Manager

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchft.process_group import ProcessGroup

    from torchtitan_npu.extensions.torchtitan.experiments.torchft.optimizer_recovery import OptimizerRecovery
    from torchtitan_npu.extensions.torchtitan.experiments.torchft.process_group import ProcessGroupHCCLEx


def _snapshot_to_cpu(state):
    leaves, spec = tree_flatten(state)
    copied = []
    for value in leaves:
        if isinstance(value, DTensor):
            value = value.to_local()
        copied.append(
            value.detach().to(device="cpu", copy=True) if isinstance(value, torch.Tensor) else copy.deepcopy(value)
        )
    return tree_unflatten(copied, spec)


def _align_dict_keys(saved, live):
    """Match plain state dicts by key, leaving all other structure checks to TreeSpec."""
    if type(saved) is dict and type(live) is dict and saved.keys() == live.keys():
        return {key: _align_dict_keys(saved[key], value) for key, value in live.items()}
    if type(saved) is type(live) and type(saved) in (list, tuple) and len(saved) == len(live):
        return type(saved)(_align_dict_keys(a, b) for a, b in zip(saved, live, strict=True))
    return saved


@torch.no_grad()
def _restore_tensor_leaves(snapshot, live_state):
    """Copy local shards into existing tensors while preserving DTensor placement."""
    saved_leaves, saved_spec = tree_flatten(snapshot)
    live_leaves, live_spec = tree_flatten(live_state)
    if saved_spec != live_spec:
        # DCP and peer healing can enumerate the same optimizer FQNs in different orders.
        saved_leaves, saved_spec = tree_flatten(_align_dict_keys(snapshot, live_state))
        if saved_spec != live_spec:
            raise ValueError("TorchFT recovery state structure does not match the current model")
    # Validate every leaf before changing any live state.
    for saved, live in zip(saved_leaves, live_leaves, strict=True):
        if isinstance(saved, torch.Tensor) != isinstance(live, torch.Tensor):
            raise ValueError("TorchFT recovery tensor type mismatch")
        if isinstance(live, torch.Tensor):
            target = live.to_local() if isinstance(live, DTensor) else live
            if saved.shape != target.shape or saved.dtype != target.dtype:
                raise ValueError("TorchFT recovery tensor shape or dtype mismatch")
    restored = []
    for saved, live in zip(saved_leaves, live_leaves, strict=True):
        if isinstance(live, torch.Tensor):
            if isinstance(live, DTensor) or live.device.type != "cpu":
                target = live.to_local() if isinstance(live, DTensor) else live
                target.copy_(saved)
                restored.append(live)
            else:
                # Optimizers can take ownership of CPU step counters on load.
                restored.append(saved.clone())
        else:
            restored.append(copy.deepcopy(saved))
    return tree_unflatten(restored, live_spec)


class TorchFTCommitTimeoutError(RuntimeError):
    """A commit result is unknown; torchrun must restart the whole replica."""


class TorchFTQuorumStoppedError(RuntimeError):
    """Terminal saving interrupted CPU quorum before an optimizer vote."""


class ManagerEx(Manager):
    _pg: "ProcessGroup"
    _user_state_dicts: dict[str, Any]
    _quorum_future: Any
    _pending_state_dict: Any
    _recovery_event: Any
    _quorum_id: int
    _group_world_size: int
    _coordinate_load: bool = False
    optimizer_recovery: "OptimizerRecovery | None" = None
    _group_rank: int
    _commit_failures: int
    _checkpoint_transport: Any
    _quorum_timeout: timedelta

    if TYPE_CHECKING:
        # TorchFT is optional in the base CI environment, so its inherited
        # members are not visible to the type checker there.

        def start_quorum(
            self,
            allow_heal: bool = True,
            shrink_only: bool = False,
            timeout: timedelta | None = None,
        ) -> None: ...

        def report_error(self, e: Exception) -> None: ...

        def state_dict(self) -> dict[str, int]: ...

        def load_state_dict(self, state_dict: dict[str, int]) -> None:
            """Restore the upstream manager's training progress."""
            ...

        def participating_rank(self) -> int | None:
            """Return this replica's rank in the participating quorum, if any."""
            ...

        def errored(self) -> Any:
            """Read the error recorded by the upstream manager."""
            ...

        def num_participants(self) -> int:
            """Return the number of replicas participating in the quorum."""
            ...

    def __init__(self, *args, **kwargs):
        arguments = signature(Manager.__init__).bind(self, *args, **kwargs)
        if arguments.arguments.get("use_async_quorum", False):
            raise ValueError("NPU TorchFT requires synchronous quorum and healing")
        arguments.arguments["use_async_quorum"] = False
        super().__init__(*arguments.args[1:], **arguments.kwargs)
        self.commit_authorized = False
        self.commit_decided = False
        self.commit_unknown = False
        self._initial_quorum_barrier_pending = True
        self._healing_snapshot: dict[str, Any] | None = None
        self._snapshot_requested = Event()
        self._snapshot_ready = Event()
        self._snapshot_error: BaseException | None = None
        self.last_words_request: Callable[[str], None] | None = None
        self.last_words_stop_requested: Callable[[], bool] | None = None
        self.last_words_restore_incomplete = False
        self._last_words_initial_sync_complete = False
        self.elastic_enabled = True

    def _begin_step(self):
        self.commit_authorized = False
        self.commit_decided = False
        self.commit_unknown = False
        if self._quorum_future is not None and not self._quorum_future.done():
            # A late healing request must finish before the snapshot events reset.
            self.wait_quorum()
        if self._quorum_id != -1 and cast("ProcessGroupHCCLEx", self._pg)._get_process_group() is None:
            # A failed configure may have recorded the quorum ID without creating a PG.
            self._quorum_id = -1
        self._healing_snapshot = None
        self._snapshot_error = None
        self._snapshot_requested.clear()
        self._snapshot_ready.clear()
        if self._initial_quorum_barrier_pending and self._group_world_size > 1:
            dist.barrier()
        self._coordinate_load = True
        try:
            if getattr(self, "elastic_enabled", True) and getattr(self, "last_words_request", None) is None:
                self.start_quorum()
            else:
                self.start_quorum(allow_heal=self.elastic_enabled or not self._last_words_initial_sync_complete)
        finally:
            self._coordinate_load = False
            self._initial_quorum_barrier_pending = False
        self._last_words_initial_sync_complete = True

    def wait_quorum(self):
        if not self._coordinate_load:
            return self._wait_local_quorum()
        self._coordinate_load = False
        try:
            self._wait_local_quorum()
        except Exception as error:
            self._coordinate_healing(error)
        else:
            self._coordinate_healing(None)

    def _quorum_stop_is_unsafe(self) -> bool:
        return (
            not self._last_words_initial_sync_complete
            or self._pending_state_dict is not None
            or self._recovery_event is not None
            or self.last_words_restore_incomplete
            or self.commit_unknown
            or self.commit_authorized
        )

    def _wait_local_quorum(self):
        assert self._quorum_future is not None
        while not self._quorum_future.done():
            stop_requested = getattr(self, "last_words_stop_requested", None)
            if not getattr(self, "elastic_enabled", True) and stop_requested is not None and stop_requested():
                error = TorchFTQuorumStoppedError("last words stop requested while waiting for quorum")
                self.last_words_restore_incomplete = self._quorum_stop_is_unsafe()
                # Unblock any snapshot requester without exporting state after
                # terminal stop. A late PG configure is fenced independently.
                self._snapshot_error = error
                self._snapshot_ready.set()
                raise error
            if self._snapshot_requested.wait(0.01) and not self._snapshot_ready.is_set():
                try:
                    self._healing_snapshot = self._export_snapshot()
                except BaseException as error:
                    self._snapshot_error = error
                finally:
                    self._snapshot_ready.set()
        return super().wait_quorum()

    def _replica_flags(self, *local: bool) -> list[int]:
        if self._group_world_size == 1:
            return list(map(int, local))
        flags = torch.tensor(local, dtype=torch.int32, device=torch.accelerator.current_accelerator())
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        return flags.tolist()

    def _coordinate_healing(self, future_error: Exception | None) -> None:
        error = future_error or self.errored()
        # Configure-only errors after startup still follow the ordinary failed commit vote.
        receiving, failed, fatal = self._replica_flags(
            self._healing,
            error is not None,
            future_error is not None or (error is not None and self._snapshot_requested.is_set()),
        )
        if fatal and not getattr(self, "elastic_enabled", True):
            # A peer may already have finished quorum when another rank sees the stop.
            stopped, unsafe = self._replica_flags(
                isinstance(future_error, TorchFTQuorumStoppedError), self._quorum_stop_is_unsafe()
            )
            if stopped:
                self.last_words_restore_incomplete = bool(unsafe)
                raise TorchFTQuorumStoppedError("Replica stopped while waiting for quorum") from future_error
        if fatal or (failed and (receiving or self._initial_quorum_barrier_pending)):
            raise RuntimeError("TorchFT quorum failed on a replica-local rank") from error
        if not receiving:
            return

        load_error = None
        try:
            if self._healing:
                with (
                    self.optimizer_recovery.defer_validation() if self.optimizer_recovery is not None else nullcontext()
                ):
                    self._apply_pending_state_dict()
        except Exception as exc:
            load_error = exc
        if self._replica_flags(load_error is not None)[0]:
            raise RuntimeError("TorchFT state load failed on a replica-local rank") from load_error
        if self.optimizer_recovery is not None:
            self.optimizer_recovery.validate()
        # The synchronous start_quorum caller must not apply the state a second time.
        self._healing = False

    def should_commit(self, timeout=None):
        if getattr(self, "commit_decided", False):
            raise RuntimeError("TorchFT commit may only be voted once per attempt")
        self.commit_decided = True
        try:
            accepted = super().should_commit(timeout)
        except TimeoutError as error:
            self.commit_unknown = True
            self.report_error(error)
            self._checkpoint_transport.disallow_checkpoint()
            raise TorchFTCommitTimeoutError("TorchFT commit RPC timed out; restart the entire replica") from error
        except BaseException:
            self.commit_unknown = True
            raise
        self.commit_authorized = accepted
        return accepted

    def discard_interrupted_step(self, error):
        if self.commit_authorized:
            raise RuntimeError("Cannot discard an authorized optimizer update; restart the replica") from error
        # Device restart invalidates the old recovery stream event. Quorum was
        # applied synchronously before forward; no pending healing is lost here.
        self._recovery_event = None
        self.report_error(error)
        try:
            if getattr(self, "commit_unknown", False):
                raise TorchFTCommitTimeoutError("Cannot discard an attempt with an unknown commit result") from error
            future = getattr(self, "_quorum_future", None)
            if future is None or (future.done() and future.exception() is not None):
                # No commit RPC can have been issued for a failed quorum future.
                # Asking should_commit would rethrow that failure before voting.
                self.commit_decided = True
                self._commit_failures += 1
                self._checkpoint_transport.disallow_checkpoint()
                self._quorum_future = None
                return
            if not getattr(self, "commit_decided", False) and self.should_commit():
                raise RuntimeError("An interrupted TorchFT attempt was unexpectedly authorized") from error
        finally:
            # Rebuild a destroyed communicator even if membership is unchanged.
            self._quorum_id = -1

    def _export_snapshot(self):
        return {
            "user": _snapshot_to_cpu({key: fn() for key, fn in self._user_state_dicts.items()}),
            "torchft": self.state_dict(),
        }

    def _apply_pending_state_dict(self):
        if (
            getattr(self, "last_words_request", None) is not None
            and not getattr(self, "elastic_enabled", False)
            and self._last_words_initial_sync_complete
            and self._pending_state_dict is not None
        ):
            request = self.last_words_request
            assert request is not None
            request("Runtime replica healing is unsupported with last words")
            raise RuntimeError("Runtime replica healing is unsupported with last words")
        if self._recovery_event is not None:
            self._recovery_event.synchronize()
            self._recovery_event = None
        received_state = self._pending_state_dict is not None
        if getattr(self, "last_words_request", None) is not None:
            # Keep this latched on any partial tensor/state restoration failure.
            self.last_words_restore_incomplete = True
        super()._apply_pending_state_dict()
        if getattr(self, "last_words_request", None) is not None:
            if not received_state:
                raise RuntimeError("Healing did not provide a complete checkpoint; replica is ineligible")
            if self.last_words_restore_incomplete:
                torch_npu.npu.synchronize()
            self.last_words_restore_incomplete = False
            self._last_words_initial_sync_complete = True

    def register_state_dict_fn(self, key, load_state_dict, state_dict):
        def load_from_cpu(snapshot):
            load_state_dict(_restore_tensor_leaves(snapshot, state_dict()))

        super().register_state_dict_fn(key, load_from_cpu, state_dict)

    def _manager_state_dict(self):
        self._snapshot_requested.set()
        if not self._snapshot_ready.wait(self._quorum_timeout.total_seconds()):
            raise TimeoutError("Training thread did not prepare the TorchFT healing state")
        if self._snapshot_error is not None:
            raise RuntimeError("TorchFT healing state export failed") from self._snapshot_error
        if self._healing_snapshot is None:
            raise RuntimeError("TorchFT healing state was not prepared")
        return self._healing_snapshot
