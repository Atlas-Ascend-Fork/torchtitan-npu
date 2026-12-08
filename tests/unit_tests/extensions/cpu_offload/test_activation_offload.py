# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU boundary scheduling with real checkpoint and FSDP input views."""

import copy
import gc
import importlib.util
import inspect
import sys
import types
import weakref
from functools import partial
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp._fully_shard._fsdp_param_group import RegisterPostBackwardFunction
from torch.utils.checkpoint import DefaultDeviceType, checkpoint, create_selective_checkpoint_contexts


class CpuSwapBackend:
    """Emulate storage retirement/restoration; does not emulate NPU streams."""

    def __init__(self):
        self.tensors = {}
        self.host = {}
        self.calls = []
        self.restored_refs = []

    def register_tensor(self, tensor, name):
        self.tensors[name] = tensor.detach()
        self.calls.append(("register", name))

    def offload_snapshot(self, name, tensor):
        self.host[name] = tensor.clone()
        self.tensors[name] = tensor.new_empty(tensor.shape)
        self.calls.append(("D2H", name))

    def offload_many(self, names):
        for name in names:
            self.execute(name, "D2H")

    def offload_snapshot_many(self, names, tensors):
        for name, tensor in zip(names, tensors, strict=True):
            self.offload_snapshot(name, tensor)

    def restore_many(self, names):
        for name in names:
            self.execute(name, "H2D")

    def execute(self, name, action):
        self.calls.append((action, name))
        tensor = self.tensors[name]
        if action == "D2H":
            self.host[name] = tensor.clone()
            tensor.untyped_storage().resize_(0)
        elif action == "H2D":
            tensor.untyped_storage().resize_(tensor.numel() * tensor.element_size())
            tensor.copy_(self.host.pop(name))

    def pop_tensor_by_name(self, name, *, device_waited=False):
        assert device_waited
        assert self.calls[-1] == ("WAIT_DEVICE", name)
        tensor = self.tensors.pop(name)
        self.restored_refs.append(weakref.ref(tensor))
        return tensor

    def remove_tensor(self, name):
        self.tensors.pop(name, None)
        self.host.pop(name, None)


@pytest.fixture
def offload_module(monkeypatch):
    backend = CpuSwapBackend()
    # Isolate only package activation and the hardware transfer API. The
    # scheduler, checkpoint engine and FSDP autograd function remain real.
    for name in ("torchtitan_npu", "torchtitan_npu.extensions", "torchtitan_npu.extensions.novaswap"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    sys.modules["torchtitan_npu.extensions.novaswap"].swap_api = backend
    path = Path(__file__).resolve().parents[4] / "torchtitan_npu/extensions/cpu_offload/activation_offload.py"
    spec = importlib.util.spec_from_file_location("_activation_boundary_unit", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module, backend


def test_fsdp_input_identity_view_is_swappable(offload_module):
    module, _ = offload_module
    value = torch.arange(24.0).reshape(3, 8).clone().requires_grad_()
    wrapped = RegisterPostBackwardFunction.apply(None, value)[0]
    parameter = nn.Parameter(value.detach().clone())

    assert wrapped._base is value
    assert module.ActivationBoundaryOffload._has_compact_activation_storage(wrapped)
    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(parameter.view_as(parameter))
    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(value[:1])
    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(value.t())


def test_storage_probe_failure_is_filtered(offload_module):
    module, _ = offload_module

    class UnallocatedStorageTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, value):
            return torch.Tensor._make_subclass(cls, value, value.requires_grad)

        def untyped_storage(self):
            raise RuntimeError("storage is unavailable")

    value = UnallocatedStorageTensor(torch.ones(4, requires_grad=True))
    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(value)


class NamedTensorOutput(NamedTuple):
    value: torch.Tensor


def test_output_aliases_supports_pytree_containers(offload_module):
    module, _ = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    candidate = torch.ones(4)

    assert manager._output_aliases(NamedTensorOutput(candidate), candidate)


def test_output_aliases_fails_closed_for_unknown_containers(offload_module):
    module, _ = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    candidate = torch.ones(4)

    class UnknownContainer:
        def __init__(self, value):
            self.value = value

    assert manager._output_aliases(UnknownContainer(candidate), candidate)


def test_close_restores_checkpoint_wrapper_forward(offload_module):
    module, _ = offload_module
    wrapped = checkpoint_wrapper(nn.Identity())
    original_forward = wrapped.forward
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)

    assert manager.install([wrapped]) == 1
    assert wrapped.forward.__func__ is not original_forward.__func__
    assert wrapped._activation_boundary_offload

    manager.close()

    assert wrapped.forward.__func__ is original_forward.__func__
    assert not hasattr(wrapped, "_activation_boundary_offload")


def test_pack_defers_swap_registration_until_forward_selection(offload_module, monkeypatch):
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_candidate", lambda value: isinstance(value, torch.Tensor))
    group = manager._begin_group()
    token = manager.pack(torch.ones(4, requires_grad=True))

    assert isinstance(token, module._ActivationToken)
    assert backend.calls == []

    manager._finish_group(group, torch.zeros(1))

    assert [action for action, _ in backend.calls] == ["register", "D2H"]
    manager._cleanup()


def test_resident_token_releases_scheduler_reference_after_unpack(offload_module, monkeypatch):
    module, _ = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_candidate", lambda value: isinstance(value, torch.Tensor))
    group = manager._begin_group()
    token = manager.pack(torch.ones(4, requires_grad=True))
    manager._finish_group(group, token.tensor)
    resident = token.tensor
    resident_ref = weakref.ref(resident)

    restored = manager.unpack(token)

    assert restored is resident
    assert token.tensor is None
    del resident, restored
    gc.collect()
    assert resident_ref() is None


def test_registration_error_is_not_silently_downgraded(offload_module, monkeypatch):
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_candidate", lambda value: isinstance(value, torch.Tensor))
    monkeypatch.setattr(backend, "register_tensor", lambda *_args: (_ for _ in ()).throw(RuntimeError("register")))
    group = manager._begin_group()
    manager.pack(torch.ones(4, requires_grad=True))

    with pytest.raises(RuntimeError, match="register"):
        manager._finish_group(group, torch.zeros(1))


def test_registration_rejection_keeps_activation_resident(offload_module, monkeypatch):
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_candidate", lambda value: isinstance(value, torch.Tensor))
    monkeypatch.setattr(backend, "register_tensor", lambda *_args: (_ for _ in ()).throw(ValueError("unsupported")))
    group = manager._begin_group()
    token = manager.pack(torch.ones(4, requires_grad=True))

    manager._finish_group(group, torch.zeros(1))

    assert token.state == "resident"
    assert backend.calls == []


def test_cleanup_failure_keeps_live_name_and_raises(offload_module, monkeypatch):
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    manager._live_names.add("activation.failed")
    monkeypatch.setattr(backend, "remove_tensor", lambda _name: (_ for _ in ()).throw(RuntimeError("cleanup")))

    with pytest.raises(RuntimeError, match="Failed to clean"):
        manager._cleanup()
    assert "activation.failed" in manager._live_names


class FsdpInputBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        self.backward_count = 0

    def post_backward(self):
        self.backward_count += 1

    def forward(self, value):
        value = RegisterPostBackwardFunction.apply(self, value)[0]
        return self.block(value)


@pytest.mark.parametrize("selective", [False, True])
def test_checkpoint_fsdp_views_restore_values_and_gradients(offload_module, monkeypatch, selective):
    if selective and "respect_saved_tensors_hooks" not in inspect.signature(checkpoint).parameters:
        pytest.skip("PyTorch lacks selective checkpoint saved-tensor hooks")
    module, backend = offload_module
    # CPU-only inputs otherwise inherit the default checkpoint accelerator.
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        reference = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh())
    candidate = copy.deepcopy(reference)
    wrap = (
        partial(checkpoint_wrapper, context_fn=partial(create_selective_checkpoint_contexts, []))
        if selective
        else checkpoint_wrapper
    )
    candidate = nn.Sequential(
        FsdpInputBlock(wrap(nn.Sequential(candidate[0], candidate[1]))),
        FsdpInputBlock(wrap(nn.Sequential(candidate[2], candidate[3]))),
    )
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=selective)
    # CPU tests replace only device eligibility, preserving the production
    # compact-storage and Parameter/view checks that caused the FSDP failure.
    monkeypatch.setattr(
        manager,
        "_candidate",
        lambda value: isinstance(value, torch.Tensor)
        and value.requires_grad
        and value.numel() > 0
        and manager._has_compact_activation_storage(value),
    )
    manager.install([candidate])
    value = torch.linspace(-0.9, 0.8, 32).reshape(4, 8).requires_grad_()
    expected_input = value.detach().clone().requires_grad_()
    expected = reference(expected_input)
    expected.square().sum().backward()

    with manager.microbatch():
        actual = candidate(value)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if selective:
            torch.testing.assert_close(value, expected_input, rtol=0, atol=0)
        actual.square().sum().backward()
        gc.collect()
        assert all(ref() is None for ref in backend.restored_refs)

    torch.testing.assert_close(value.grad, expected_input.grad, rtol=0, atol=0)
    for param, expected_param in zip(candidate.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, expected_param.grad, rtol=0, atol=0)
    d2h = [name for action, name in backend.calls if action == "D2H"]
    h2d = [name for action, name in backend.calls if action == "H2D"]
    assert len(d2h) == 2
    assert h2d == d2h[::-1]
    assert len([action for action, _ in backend.calls if action == "WAIT_DEVICE"]) == 2
    assert all(action != "WAIT" for action, _ in backend.calls)
    assert manager._stats["prefetch"] == 1
    assert [block.backward_count for block in candidate] == [1, 1]
    assert backend.tensors == {}
    assert backend.host == {}


@pytest.mark.skipif(
    "respect_saved_tensors_hooks" not in inspect.signature(checkpoint).parameters,
    reason="PyTorch lacks selective checkpoint saved-tensor hooks",
)
def test_selective_cache_group_prefetch_and_exact_gradients(offload_module, monkeypatch):
    module, backend = offload_module
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=True)
    monkeypatch.setattr(manager, "_candidate", lambda value: value.numel() > 0)
    context_fn = partial(create_selective_checkpoint_contexts, [torch.ops.aten.sin.default, torch.ops.aten.cos.default])

    class Block(nn.Module):
        def forward(self, x):
            return x.sin().cos().square()

    model = nn.Sequential(*(checkpoint_wrapper(Block(), context_fn=context_fn) for _ in range(2)))
    manager.install([model])
    x = torch.linspace(-0.6, 0.9, 12, requires_grad=True)
    reference = x.detach().clone().requires_grad_()
    expected = Block()(Block()(reference))
    expected.sum().backward()
    with manager.microbatch():
        actual = model(x)
        groups = [[token.name for token in group.selected] for group in manager._groups]
        assert [len(group) for group in groups] == [3, 3]
        assert backend.calls == [("D2H", name) for group in groups for name in group]
        assert x.untyped_storage().nbytes() == x.numel() * x.element_size()
        actual.sum().backward()
        assert manager._stats["sac_d2h"] == 4
        assert manager._stats["prefetch"] == 3
        assert backend.calls[6:12] == [("H2D", name) for group in reversed(groups) for name in group]
        assert not backend.tensors and not backend.host
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, reference.grad, rtol=0, atol=0)


@pytest.mark.skipif(
    "respect_saved_tensors_hooks" not in inspect.signature(checkpoint).parameters,
    reason="PyTorch lacks selective checkpoint saved-tensor hooks",
)
def test_selective_cache_detects_mutation_after_forward(offload_module, monkeypatch):
    module, backend = offload_module
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=True)
    monkeypatch.setattr(manager, "_candidate", lambda value: value.numel() > 0)
    context_fn = partial(create_selective_checkpoint_contexts, [torch.ops.aten.sin.default])
    saved = []

    class Block(nn.Module):
        def forward(self, x):
            y = x.sin()
            saved.append(y)
            return y.cos()

    model = checkpoint_wrapper(Block(), context_fn=context_fn)
    manager.install([model])
    with pytest.raises(RuntimeError, match=r"cached.*mutated"), manager.microbatch():
        output = model(torch.ones(4, requires_grad=True))
        with torch.no_grad():
            saved[0].add_(1)
        output.sum().backward()
    assert not backend.tensors and not backend.host


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_failed_fullac_submission_cleans_registered_name(offload_module, monkeypatch, error):
    module, backend = offload_module
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1)
    monkeypatch.setattr(manager, "_candidate", lambda value: True)

    def fail(names):
        assert names[0] in backend.tensors
        raise error("submit failed")

    monkeypatch.setattr(backend, "offload_many", fail)
    with pytest.raises(error, match="submit failed"), manager.microbatch():
        group = manager._begin_group()
        manager.pack(torch.ones(4, requires_grad=True))
        manager._finish_group(group, torch.zeros(1))
    assert not backend.tensors and not manager._live_names


def test_conj_and_neg_views_are_filtered(offload_module):
    module, _ = offload_module
    conj_view = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64).conj()
    neg_view = torch._neg_view(torch.tensor([1.0, 2.0]))

    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(conj_view)
    assert not module.ActivationBoundaryOffload._has_compact_activation_storage(neg_view)
    assert module.ActivationBoundaryOffload._has_compact_activation_storage(conj_view.resolve_conj())
    assert module.ActivationBoundaryOffload._has_compact_activation_storage(neg_view.resolve_neg())


@pytest.mark.skipif(
    "respect_saved_tensors_hooks" not in inspect.signature(checkpoint).parameters,
    reason="PyTorch lacks selective checkpoint saved-tensor hooks",
)
@pytest.mark.parametrize("kind", ["conj", "neg"])
@pytest.mark.parametrize("site", ["boundary", "sac_cache"])
def test_selective_skips_conj_and_neg_views_and_preserves_logical_values(offload_module, monkeypatch, kind, site):
    module, backend = offload_module
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", lambda: "cpu")
    manager = module.ActivationBoundaryOffload(min_tensor_bytes=1, selective=True)

    def cpu_candidate(value):
        if not isinstance(value, torch.Tensor):
            return False
        if not value.requires_grad and not (manager._active_group and manager._active_group.inside_block):
            return False
        if value.numel() == 0 or value.numel() * value.element_size() < manager.min_tensor_bytes:
            return False
        if not manager._has_compact_activation_storage(value):
            manager._skips["unsafe_storage_or_parameter"] += 1
            return False
        return True

    monkeypatch.setattr(manager, "_candidate", cpu_candidate)

    if kind == "conj":
        saved_op = torch.ops.aten._conj.default

        class Block(nn.Module):
            def forward(self, x):
                y = (x + 0.5).conj() if site == "sac_cache" else x * 2
                assert site != "sac_cache" or y.is_conj()
                return (y * y).real

        x = torch.complex(torch.linspace(-0.5, 0.7, 6), torch.linspace(0.2, -0.4, 6)).requires_grad_()
        boundary = x.conj() if site == "boundary" else x
    else:
        saved_op = torch.ops.aten._neg_view.default

        class Block(nn.Module):
            def forward(self, x):
                y = torch._neg_view(x + 0.5) if site == "sac_cache" else x * 2
                assert site != "sac_cache" or y.is_neg()
                return y.sin() * y

        x = torch.linspace(-0.6, 0.8, 6, requires_grad=True)
        boundary = torch._neg_view(x) if site == "boundary" else x

    ref_x = x.detach().clone().requires_grad_()
    ref_boundary = (ref_x.conj() if kind == "conj" else torch._neg_view(ref_x)) if site == "boundary" else ref_x
    expected = Block()(ref_boundary)
    expected.sum().backward()

    save_ops = [saved_op] if site == "sac_cache" else []
    model = checkpoint_wrapper(Block(), context_fn=partial(create_selective_checkpoint_contexts, save_ops))
    manager.install([model])
    with manager.microbatch():
        actual = model(boundary)
        actual.sum().backward()

    expected_d2h = 0 if site == "boundary" else 1
    assert manager._stats["d2h"] == expected_d2h
    assert manager._stats["sac_d2h"] == 0
    assert manager._skips["unsafe_storage_or_parameter"] >= 1
    assert not backend.tensors and not backend.host
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)
