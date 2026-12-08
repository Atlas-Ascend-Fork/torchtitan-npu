# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Host Engram joint-graph training, including document CP with accumulation."""

import logging
import math
import os
import re
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import patch

import torch

from torchtitan_npu.config import ParallelismConfig
from torchtitan_npu.models.deepseek_v4_1.flavors import _ENGRAM_V41_FLASH_GEOMETRY
from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41Model
from torchtitan_npu_recipes.graph_trainer.deepseek_v4_1 import (
    graph_trainer_deepseek_v4_1_flash_40layers_16experts_text,
)
from torchtitan_npu_recipes.tests.models.deepseek_v4_1 import _flash_overrides, _v41_optimizer_config


def _recipe(*, ep_overlap, auto_overlap, parallelism=None):
    # Identity token mapping matches the committed miniature tokenizer fixture.
    geometry = replace(
        _ENGRAM_V41_FLASH_GEOMETRY,
        vocab_size_per_ngram=(1024, 1024, 1024),
        require_token_id_map=False,
        compressed_vocab_size=None,
    )
    seq_len = 512
    config = graph_trainer_deepseek_v4_1_flash_40layers_16experts_text(
        engram=geometry,
        hf_assets_path="tests/assets/deepseek_v3",
        seq_len=seq_len,
        parallelism=parallelism or ParallelismConfig(data_parallel_shard_degree=8, expert_parallel_degree=8),
    )
    # Include the first compressed source and its cross-layer consumer.
    config.model.layers = config.model.layers[:4]
    config.model.n_layers = 4
    config.model.compress_ratios = config.model.compress_ratios[:4]
    config.dataloader.dataset.dataset.source.load_dataset_kwargs["data_files"] = "tests/assets/c4_test/data.json"
    config.compile.ep_overlap.enabled = ep_overlap
    config.compile.pass_pipeline = "mutation-functionalization" + ("+npu_auto_overlap" if auto_overlap else "")
    config.training.steps = 3
    config.optim.lr_scheduler.warmup_steps = 2
    assert isinstance(config.model, DeepSeekV41Model.Config)
    config.optim.optimizer = _v41_optimizer_config(config.model)
    config.override.imports = _flash_overrides(a5=False, fused_attention=True)
    config.checkpointer = None
    config.debug.seed = config.dataloader.seed = 42
    config.debug.deterministic = True
    config.debug.deterministic_warn_only = False
    config.training.extension.allow_hf32 = False
    config.metrics.enable_tensorboard = True
    config.metrics.log_freq = 1
    config.metrics.save_tb_folder = f"tb_phase_{os.environ.get('TT_NPU_INTEGRATION_PHASE', '0')}"
    return config


def basic():
    return _recipe(ep_overlap=False, auto_overlap=False)


def auto():
    return _recipe(ep_overlap=True, auto_overlap=True)


def cp2_ga2():
    config = _recipe(
        ep_overlap=True,
        auto_overlap=True,
        parallelism=ParallelismConfig(
            context_parallel_degree=2,
            context_parallel_load_balancer=None,
            data_parallel_shard_degree=2,
            expert_parallel_degree=4,
        ),
    )
    config.training.num_tokens_per_train_step = (
        2 * config.training.num_tokens_per_microbatch_per_dp_rank * config.parallelism.data_parallel_shard_degree
    )
    return config


def main():
    from torchtitan.observability.metrics import MetricsProcessor

    from torchtitan_npu.extensions.torchtitan.components.optimizer.optimizer import HostSparseOptimizersContainer
    from torchtitan_npu.models.deepseek_v4_1.engram.host import HostEngramTable
    from torchtitan_npu.models.deepseek_v4_1.trainer import DeepSeekV41GraphTrainingEngine
    from torchtitan_npu.train import main as train_main

    original_step = HostSparseOptimizersContainer.step
    original_log = MetricsProcessor.log
    original_microbatch = DeepSeekV41GraphTrainingEngine._pp_forward_backward_microbatch_group
    document_cp = os.environ.get("CONFIG") == "cp2_ga2"
    expected_world_size = 4 if document_cp else 8
    microbatch_groups = optimizer_steps = 0
    overlap_schedules = 0
    graph_rebuilt = False

    class OverlapAudit(logging.Handler):
        def emit(self, record):
            nonlocal overlap_schedules
            match = re.search(r"NPU auto-overlap scheduled (\d+) region.*collectives=(\d+)", record.getMessage())
            if match:
                overlap_schedules += int(int(match[1]) > 0 and int(match[2]) > 0)

    def verified_microbatch(self, **kwargs):
        nonlocal microbatch_groups, graph_rebuilt
        assert self.parallelism_context.cp == 2 and not self.parallelism_context.pp_enabled
        tables = [
            module
            for model_part in self.model_parts
            for module in model_part.modules()
            if isinstance(module, HostEngramTable)
        ]
        assert tables and microbatch_groups < 2
        for table in tables:
            pending = table.pending_sparse_grad()
            assert table._buffers["_pending_sparse_grad"] is pending
            assert (pending is None) == (microbatch_groups == 0)
        # Invalidate one rank only; all ranks must join the WORLD calibration.
        invalidate = optimizer_steps == 1 and microbatch_groups == 0
        stages = self.pp_schedule.schedule._stages
        previous_graphs = tuple(stage.graphs for stage in stages) if invalidate else ()
        previous_schedules = overlap_schedules
        if invalidate:
            assert all(graph is not None for graph in previous_graphs)
            if torch.distributed.get_rank() == 2:
                self._cp_graph_input_signature = None
        result = original_microbatch(self, **kwargs)
        if invalidate:
            assert all(stage.graphs is not previous for stage, previous in zip(stages, previous_graphs, strict=True)), (
                "Every rank must rebuild after one rank invalidates its graph signature"
            )
            assert overlap_schedules > previous_schedules, "The rebuilt graph did not enter NPU auto-overlap"
            graph_rebuilt = True
            print("DSV41_CP_REBUILD_CHECK step=2 all_ranks_rebuilt=1", flush=True)
        for table in tables:
            pending = table.pending_sparse_grad()
            assert pending is not None and pending.is_sparse and torch.isfinite(pending.values()).all()
        assert all(
            not name.endswith("._pending_sparse_grad")
            for part in self.model_parts
            for name, _ in part.named_buffers(remove_duplicate=False)
        )
        microbatch_groups += 1
        return result

    def verified_log(self, step, global_avg_loss, global_max_loss, grad_norm, extra_metrics=None):
        assert all(math.isfinite(value) for value in (global_avg_loss, global_max_loss, grad_norm)), (
            f"Non-finite training metrics at step {step}: loss={global_avg_loss}, norm={grad_norm}"
        )
        return original_log(self, step, global_avg_loss, global_max_loss, grad_norm, extra_metrics)

    def verified_step(self, closure=None):
        nonlocal microbatch_groups, optimizer_steps
        if document_cp:
            assert microbatch_groups == 2, f"Expected GA2, got {microbatch_groups} microbatch groups"
        tables = list(self._iter_host_tables())
        assert tables, "Host Engram was not enabled"
        previous = []
        for table in tables:
            assert table.weight.device.type == "cpu" and table.graph_training
            assert table.lookup_mesh.size() == expected_world_size and table._replica_size == 1
            pending = table.pending_sparse_grad()
            assert pending is not None and pending.is_sparse and torch.isfinite(pending.values()).all()
            previous.append(table.weight.detach().clone())
        result = original_step(self, closure)
        for table, old in zip(tables, previous, strict=True):
            assert not torch.equal(old, table.weight), "Host table did not update"
            assert table.pending_sparse_grad() is None
        optimizer_steps += 1
        microbatch_groups = 0
        if document_cp:
            print(f"DSV41_CP_GA_CHECK step={optimizer_steps} groups=2 host_tables={len(tables)}", flush=True)
        return result

    logger = logging.getLogger("torchtitan_npu.extensions.torchtitan.experiments.graph_trainer.npu_moe_auto_scheduler")
    audit = OverlapAudit()
    if document_cp:
        logger.addHandler(audit)
    with (
        patch.object(HostSparseOptimizersContainer, "step", verified_step),
        patch.object(MetricsProcessor, "log", verified_log),
        patch.object(DeepSeekV41GraphTrainingEngine, "_pp_forward_backward_microbatch_group", verified_microbatch)
        if document_cp
        else nullcontext(),
    ):
        try:
            train_main()
        finally:
            logger.removeHandler(audit)
    if document_cp:
        assert optimizer_steps == 3 and microbatch_groups == 0
        assert overlap_schedules > 0, "NPU EP auto-overlap did not schedule any collectives"
        assert graph_rebuilt, "The distributed graph-rebuild path was not exercised"


if __name__ == "__main__":
    main()
