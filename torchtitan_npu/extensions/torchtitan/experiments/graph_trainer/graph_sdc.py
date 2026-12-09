# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GraphTrainer-specific SDC checksum pass-pipeline integration."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from torchtitan.experiments.graph_trainer.inductor_passes import (
    full_inductor_compilation_pass,
    regional_inductor_pass,
)
from torchtitan.experiments.graph_trainer.passes import construct_default_graph_passes
from torchtitan.experiments.graph_trainer.registry import (
    PASS_PIPELINE_REGISTRY,
    register_pass_pipeline,
)

from torchtitan_npu.patches.torchtitan.experiments.graph_trainer.functionalize_recompute_mutations import (
    PASS_PIPELINE_NAME as MUTATION_FUNCTIONALIZATION_PIPELINE,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig

CHECKSUM_GRAPH_PASS_PIPELINE = "npu_sdc_checksum"
_MUTATION_CHECKSUM_GRAPH_PASS_PIPELINE = f"{MUTATION_FUNCTIONALIZATION_PIPELINE}+{CHECKSUM_GRAPH_PASS_PIPELINE}"

# Only base pipelines whose terminal Inductor pass placement is verified are
# wrapped; other pipelines (e.g. npu_auto_overlap) fail explicitly.
_CHECKSUM_PIPELINES = {
    "default": CHECKSUM_GRAPH_PASS_PIPELINE,
    MUTATION_FUNCTIONALIZATION_PIPELINE: _MUTATION_CHECKSUM_GRAPH_PASS_PIPELINE,
}
_TERMINAL_INDUCTOR_PASSES = (full_inductor_compilation_pass, regional_inductor_pass)


def _insert_checksum_pass(passes: list[Callable], *, base_pipeline: str) -> list[Callable]:
    from torchtitan_npu.extensions.compile.sdc_checksum import sdc_checksum_graph_pass

    passes = list(passes)
    for index, pass_fn in enumerate(passes):
        target = pass_fn.func if isinstance(pass_fn, partial) else pass_fn
        if target in _TERMINAL_INDUCTOR_PASSES:
            passes.insert(index, sdc_checksum_graph_pass)
            return passes
    raise ValueError(
        f"GraphTrainer pass pipeline {base_pipeline!r} returned no terminal Inductor pass; "
        "SDC checksum must run immediately before Inductor compilation."
    )


def _build_checksum_passes(
    base_pipeline: str,
    traced_result,
    config,
    *,
    parallelism_context=None,
) -> list[Callable]:
    if not getattr(getattr(config, "sdc", None), "with_checksum", False):
        raise ValueError(f"GraphTrainer pass pipeline {config.compile.pass_pipeline!r} requires sdc.with_checksum=true")
    if base_pipeline == "default":
        pipeline_fn = construct_default_graph_passes
    else:
        pipeline_fn = PASS_PIPELINE_REGISTRY.get(base_pipeline)
    if pipeline_fn is None:
        raise ValueError(f"GraphTrainer pass pipeline {base_pipeline!r} is not registered")
    passes = pipeline_fn(traced_result, config, parallelism_context=parallelism_context)
    return _insert_checksum_pass(passes, base_pipeline=base_pipeline)


@register_pass_pipeline(CHECKSUM_GRAPH_PASS_PIPELINE)
def _checksum_graph_passes(traced_result, config, *, parallelism_context=None) -> list[Callable]:
    return _build_checksum_passes("default", traced_result, config, parallelism_context=parallelism_context)


@register_pass_pipeline(_MUTATION_CHECKSUM_GRAPH_PASS_PIPELINE)
def _mutation_checksum_graph_passes(traced_result, config, *, parallelism_context=None) -> list[Callable]:
    return _build_checksum_passes(
        MUTATION_FUNCTIONALIZATION_PIPELINE, traced_result, config, parallelism_context=parallelism_context
    )


def prepare_graph_compile_config(
    with_checksum: bool,
    compile_config: GraphTrainerCompileConfig,
) -> GraphTrainerCompileConfig:
    """Validate and select the GraphTrainer checksum pass pipeline when enabled."""

    requested = compile_config.pass_pipeline
    if not with_checksum:
        if requested in _CHECKSUM_PIPELINES.values():
            raise ValueError(f"GraphTrainer pass pipeline {requested!r} requires sdc.with_checksum=true")
        return compile_config

    if not compile_config.enable_passes:
        raise ValueError("GraphTrainer SDC checksum requires compile.enable_passes=true")
    if compile_config.precompile_artifact_dir:
        raise ValueError("GraphTrainer SDC checksum does not support precompiled graph artifacts")
    if "sdc_checksum_graph_pass" in compile_config.disable_passes:
        raise ValueError("GraphTrainer SDC checksum cannot disable sdc_checksum_graph_pass")

    if requested in _CHECKSUM_PIPELINES.values():
        return compile_config
    pipeline_name = _CHECKSUM_PIPELINES.get(requested)
    if pipeline_name is None:
        supported = ", ".join(repr(name) for name in _CHECKSUM_PIPELINES)
        raise ValueError(f"SDC checksum supports only GraphTrainer pass pipelines [{supported}], got {requested!r}")
    return replace(compile_config, pass_pipeline=pipeline_name)


def apply_graph_sdc_compile_config(config) -> None:
    """Validate SDC config and apply GraphTrainer checksum pipeline selection in place."""

    sdc_config = getattr(config, "sdc", None)
    if sdc_config is not None:
        sdc_config.__post_init__()
    with_checksum = bool(getattr(sdc_config, "with_checksum", False))
    compile_config = prepare_graph_compile_config(with_checksum, config.compile)
    if compile_config is not config.compile:
        config.compile = compile_config
