# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Precision + compile worker for ``torchtitan_npu::npu_mega_moe`` on Atlas A3.

Launched by ``test_mega_moe.py`` through ``torch.distributed.run`` with
``--nproc_per_node=EP``. Every rank builds the same global stock-layout weights,
keeps its local expert slice, then compares

* the fused forward and analytic backward against a float64 dense reference of
  the same absorbed MoE, computed from the same bf16-rounded inputs, and
* a ``torch.compile`` run of the same call against the eager run.

The routed weights are the stock ``(E, 2, F, D)`` / ``(E, D, F)`` stack and the
shared weights are ``(2, F, D)`` / ``(D, F)``; the op builds its vendor copies
internally. Shared experts are replicated and every rank sees only its own
tokens, so their gradient is the data-parallel sum across ranks (the caller's
reduction); routed weights are disjoint per rank and already aggregate every
source rank's routes.

Deterministic execution is enabled before HCCL is created and a repeated
forward+backward must be bit-identical.
"""

from __future__ import annotations

import os
import pathlib
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))

from torchtitan_npu.ops.ascendc.mega_moe import (  # noqa: E402
    destroy_mega_moe_context,
    init_mega_moe_context,
)

NUM_TOKENS = int(os.environ.get("MEGA_MOE_SMOKE_TOKENS", "16"))
HIDDEN = int(os.environ.get("MEGA_MOE_SMOKE_HIDDEN", "1024"))
INTERMEDIATE = int(os.environ.get("MEGA_MOE_SMOKE_INTERMEDIATE", "512"))
NUM_TOPK = int(os.environ.get("MEGA_MOE_SMOKE_TOPK", "2"))
NUM_EXPERTS = int(os.environ.get("MEGA_MOE_SMOKE_EXPERTS", "8"))
NUM_MAX_TOKENS_PER_RANK = 4 * NUM_TOKENS

REL_TOL = 5e-2
COS_TOL = 0.99
# The compiled path runs the same fused kernel; only the surrounding pointwise
# ops can be re-associated by Inductor.
COMPILE_REL_TOL = 1e-5

_WEIGHT_SCALE = HIDDEN**-0.5
_TOKEN_SCALE = 2.0**-0.5

_HANDLE = None


def _gen(seed: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def _make_weights():
    """Stock-layout weights, identical on every rank (indexed by global expert id)."""
    l1 = []
    l2 = []
    for expert in range(NUM_EXPERTS):
        w1 = torch.randn((INTERMEDIATE, HIDDEN), generator=_gen(10_000 + expert)) * _WEIGHT_SCALE
        w3 = torch.randn((INTERMEDIATE, HIDDEN), generator=_gen(11_000 + expert)) * _WEIGHT_SCALE
        l1.append(torch.stack((w1, w3)))
        l2.append(torch.randn((HIDDEN, INTERMEDIATE), generator=_gen(20_000 + expert)) * _WEIGHT_SCALE)
    shared_l1 = torch.stack(
        (
            torch.randn((INTERMEDIATE, HIDDEN), generator=_gen(50_000)) * _WEIGHT_SCALE,
            torch.randn((INTERMEDIATE, HIDDEN), generator=_gen(51_000)) * _WEIGHT_SCALE,
        )
    )
    shared_l2 = torch.randn((HIDDEN, INTERMEDIATE), generator=_gen(60_000)) * _WEIGHT_SCALE
    return torch.stack(l1), torch.stack(l2), shared_l1, shared_l2


def _rank_inputs(rank: int):
    x = (torch.randn((NUM_TOKENS, HIDDEN), generator=_gen(30_000 + rank)) * _TOKEN_SCALE).bfloat16()
    scores = torch.randn((NUM_TOKENS, NUM_EXPERTS), generator=_gen(40_000 + rank))
    topk_weights, topk_ids = torch.topk(scores, NUM_TOPK, dim=-1, sorted=False)
    grad_y = (torch.randn((NUM_TOKENS, HIDDEN), generator=_gen(70_000 + rank)) * 0.5).bfloat16()
    return x, topk_ids.to(torch.int32), topk_weights.to(torch.float32), grad_y


def _reference_grads(world_size: int, l1: torch.Tensor, l2: torch.Tensor, shared_l1, shared_l2):
    """Float64 dense reference over every rank's tokens; returns every gradient."""
    x_rows, id_rows, weight_rows, grad_rows = [], [], [], []
    for rank in range(world_size):
        x, ids, weights, grad_y = _rank_inputs(rank)
        x_rows.append(x.double())
        id_rows.append(ids)
        weight_rows.append(weights.double())
        grad_rows.append(grad_y.double())

    x = torch.cat(x_rows).requires_grad_(True)
    topk_ids = torch.cat(id_rows)
    topk_weights = torch.cat(weight_rows).requires_grad_(True)
    l1 = l1.bfloat16().double().requires_grad_(True)  # (E, 2, F, D)
    l2 = l2.bfloat16().double().requires_grad_(True)  # (E, D, F)
    shared_l1 = shared_l1.bfloat16().double().requires_grad_(True)  # (2, F, D)
    shared_l2 = shared_l2.bfloat16().double().requires_grad_(True)  # (D, F)
    grad_y = torch.cat(grad_rows)
    l1_gate_up = l1.flatten(1, 2)  # (E, 2F, D)

    def hidden(x_row, w13_gate_up):
        """SwiGLU over the stock flat gate/up weight ``(2F, D)``."""
        gate = x_row @ w13_gate_up[:INTERMEDIATE].transpose(-1, -2)
        up = x_row @ w13_gate_up[INTERMEDIATE:].transpose(-1, -2)
        return F.silu(gate) * up

    outputs = []
    for token in range(x.shape[0]):
        acc = torch.zeros(HIDDEN, dtype=x.dtype)
        for k in range(NUM_TOPK):
            expert = int(topk_ids[token, k])
            # Routed down projection stores ``(D, F)`` (GroupedLinear).
            acc = acc + topk_weights[token, k] * (hidden(x[token], l1_gate_up[expert]) @ l2[expert].transpose(-1, -2))
        # Shared down projection stores ``(D, F)`` (Linear).
        acc = acc + hidden(x[token], shared_l1.flatten(0, 1)) @ shared_l2.transpose(-1, -2)
        outputs.append(acc)
    out = torch.stack(outputs)

    grads = torch.autograd.grad((out * grad_y).sum(), [x, topk_weights, l1, l2, shared_l1, shared_l2])
    return dict(zip(("x", "weights", "l1", "l2", "shared_l1", "shared_l2"), grads, strict=True))


def _rel_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual = actual.detach().float().cpu().double().flatten()
    expected = expected.detach().float().cpu().double().flatten()
    return ((actual - expected).norm() / (expected.norm() + 1e-12)).item()


def _cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual = actual.detach().float().cpu().double().flatten()
    expected = expected.detach().float().cpu().double().flatten()
    return F.cosine_similarity(actual, expected, dim=0).item()


def _fused_forward(x, topk_ids, topk_weights, l1, l2, shared_l1, shared_l2):
    # ``_HANDLE`` is a process-wide constant; tracing it as a global is intended.
    out, _counts = torch.ops.torchtitan_npu.npu_mega_moe(
        x,
        topk_ids,
        topk_weights,
        l1,
        l2,
        _HANDLE,
        shared_l1,
        shared_l2,
        None,  # activation (default)
        None,  # activation_clamp
    )
    return out


def _run(fn, inputs, grad_y, grads_of):
    out = fn(*inputs)
    grads = torch.autograd.grad((out.float() * grad_y.float()).sum(), grads_of)
    return out, dict(zip(("x", "weights", "l1", "l2", "shared_l1", "shared_l2"), grads, strict=True))


def _init_distributed():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    ep_group = dist.new_group(backend="hccl", ranks=list(range(world_size)))
    # Warm the communicator: the backward's all-to-all runs on this group.
    ep_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    return rank, world_size, ep_group


def main() -> None:
    global _HANDLE

    os.environ["HCCL_DETERMINISTIC"] = "true"
    os.environ["CLOSE_MATMUL_K_SHIFT"] = "1"
    torch.use_deterministic_algorithms(True)

    rank, world_size, ep_group = _init_distributed()
    torch_npu.npu.config.allow_internal_format = True
    if NUM_EXPERTS % world_size != 0:
        raise ValueError(f"{NUM_EXPERTS} experts are not divisible by world size {world_size}")
    num_local_experts = NUM_EXPERTS // world_size
    expert_slice = slice(rank * num_local_experts, (rank + 1) * num_local_experts)

    l1_cpu, l2_cpu, shared_l1_cpu, shared_l2_cpu = _make_weights()
    x_cpu, topk_ids_cpu, topk_weights_cpu, grad_y_cpu = _rank_inputs(rank)

    x = x_cpu.npu().requires_grad_(True)
    topk_ids = topk_ids_cpu.npu()
    topk_weights = topk_weights_cpu.npu().requires_grad_(True)
    grad_y = grad_y_cpu.npu()
    l1 = l1_cpu[expert_slice].bfloat16().npu().requires_grad_(True)
    l2 = l2_cpu[expert_slice].bfloat16().npu().requires_grad_(True)
    shared_l1 = shared_l1_cpu.bfloat16().npu().requires_grad_(True)
    shared_l2 = shared_l2_cpu.bfloat16().npu().requires_grad_(True)

    _HANDLE = init_mega_moe_context(
        ep_group,
        num_experts=NUM_EXPERTS,
        num_topk=NUM_TOPK,
        hidden=HIDDEN,
        intermediate_hidden=INTERMEDIATE,
        num_max_tokens_per_rank=NUM_MAX_TOKENS_PER_RANK,
    )

    inputs = (x, topk_ids, topk_weights, l1, l2, shared_l1, shared_l2)
    grads_of = [x, topk_weights, l1, l2, shared_l1, shared_l2]

    out, grads = _run(_fused_forward, inputs, grad_y, grads_of)
    out_repeat, grads_repeat = _run(_fused_forward, inputs, grad_y, grads_of)
    torch.npu.synchronize()

    repeat_bitwise = torch.equal(out, out_repeat) and all(
        torch.equal(grads[name], grads_repeat[name]) for name in grads
    )
    print(f"[rank {rank}] repeated forward+backward bit-identical={repeat_bitwise}", flush=True)
    # Keep the per-rank values for the compiled-vs-eager comparison below: the
    # shared gradients are all-reduced for the reference check.
    eager = {name: value.clone() for name, value in grads.items()}

    # Shared experts are replicated: each rank owns only its tokens' contribution.
    for name in ("shared_l1", "shared_l2"):
        dist.all_reduce(grads[name], op=dist.ReduceOp.SUM)

    reference = _reference_grads(world_size, l1_cpu, l2_cpu, shared_l1_cpu, shared_l2_cpu)
    token_slice = slice(rank * NUM_TOKENS, (rank + 1) * NUM_TOKENS)
    expected = {
        "x": reference["x"][token_slice],
        "weights": reference["weights"][token_slice],
        "l1": reference["l1"][expert_slice],
        "l2": reference["l2"][expert_slice],
        "shared_l1": reference["shared_l1"],
        "shared_l2": reference["shared_l2"],
    }

    ok = repeat_bitwise
    for name, actual in grads.items():
        rel = _rel_error(actual, expected[name])
        cosine = _cosine(actual, expected[name])
        finite = bool(torch.isfinite(actual.float()).all())
        print(
            f"[rank {rank}] grad {name:9s} rel_err={rel:.3e} cos={cosine:.6f} "
            f"finite={finite} shape={tuple(actual.shape)}",
            flush=True,
        )
        ok = ok and finite and rel < REL_TOL and cosine > COS_TOL

    # -- torch.compile: the same call through Inductor must match eager --------
    compile_ok = True
    if os.environ.get("MEGA_MOE_SMOKE_COMPILE", "1") == "0":
        ok = ok and compile_ok
        return _finish(ok, rank)

    try:
        compiled_forward = torch.compile(_fused_forward)
        out_compiled, grads_compiled = _run(compiled_forward, inputs, grad_y, grads_of)
        torch.npu.synchronize()
        compile_rel = _rel_error(out_compiled, out)
        compile_ok = bool(torch.isfinite(out_compiled.float()).all()) and compile_rel < COMPILE_REL_TOL
        for name, actual in grads_compiled.items():
            rel = _rel_error(actual, eager[name])
            compile_ok = compile_ok and rel < COMPILE_REL_TOL
            print(f"[rank {rank}] compiled grad {name:9s} rel_err_vs_eager={rel:.3e}", flush=True)
        print(
            f"[rank {rank}] compiled forward rel_err_vs_eager={compile_rel:.3e} "
            f"bitwise={torch.equal(out, out_compiled)}",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001 - report the compile failure, do not hide it
        compile_ok = False
        print(f"[rank {rank}] torch.compile failed: {type(exc).__name__}: {exc}", flush=True)

    ok = ok and compile_ok
    return _finish(ok, rank)


def _finish(ok: bool, rank: int) -> None:
    ok_tensor = torch.tensor([1 if ok else 0], dtype=torch.int32).npu()
    dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
    if rank == 0:
        print("MEGA_MOE_SMOKE:", "PASS" if ok_tensor.item() else "FAIL", flush=True)

    destroy_mega_moe_context()
    dist.barrier()
    dist.destroy_process_group()
    if ok_tensor.item() == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
