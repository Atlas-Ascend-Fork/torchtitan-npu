# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
from functools import partial
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch._inductor.config as inductor_config
from torch._inductor.custom_graph_pass import get_custom_graph_passes
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
from torchtitan.experiments.graph_trainer.inductor_passes import (
    full_inductor_compilation_pass,
    regional_inductor_pass,
)
from torchtitan.experiments.graph_trainer.registry import PASS_PIPELINE_REGISTRY
from torchtitan.experiments.graph_trainer.trainer import GraphTrainingEngine
from torchtitan.training_engine import TrainingEngine

from torchtitan_npu.config.configs import CompileConfig, ExtensionConfig, ModelCompileConfig
from torchtitan_npu.extensions.compile import sdc_checksum
from torchtitan_npu.extensions.components.sdc.sdc import SDC
from torchtitan_npu.extensions.torchtitan.experiments.graph_trainer import (
    GraphTrainerEx,
    NPUGraphTrainingEngine,
    graph_sdc,
)
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx, TrainingEngineEx


class TorchNpuCheckerFake:
    def __init__(self, *, selected: list[bool] | None = None) -> None:
        self.hook_enabled: int | None = None
        self.with_checksum = False
        self.cooldown = 5
        self.strikes_num = 3
        self.strikes_window = 480
        self.checksum_cooldown = 180
        self.upper_thresh1 = 1_000_000
        self.upper_thresh2 = 100
        self.grad_sample_interval = 3
        self.check_stat: dict[str, dict[str, float | int]] = {}
        self.matmul_dtype_supported = False
        self.stream_initializations = 0
        self.startups = 0
        self.detected: list[tuple[torch.Tensor, str]] = []
        self._selected = iter(selected or [])

    def set_matmul_hook_enable(self, value: int) -> None:
        self.hook_enabled = value

    def set_with_checksum(self, value: bool) -> None:
        self.with_checksum = value

    def set_cooldown(self, value: int) -> None:
        self.cooldown = value

    def set_strikes_num(self, value: int) -> None:
        self.strikes_num = value

    def set_strikes_window(self, value: int) -> None:
        self.strikes_window = value

    def set_checksum_cooldown(self, value: int) -> None:
        self.checksum_cooldown = value

    def set_upper_thresh1(self, value: int) -> None:
        self.upper_thresh1 = value

    def set_upper_thresh2(self, value: int) -> None:
        self.upper_thresh2 = value

    def set_grad_sample_interval(self, value: int) -> None:
        self.grad_sample_interval = value

    def init_stream(self) -> None:
        self.stream_initializations += 1

    def parameter_filtering(self) -> bool:
        return next(self._selected)

    def _startup(self) -> None:
        self.startups += 1

    def _detect_grad(self, gradient: torch.Tensor, state_key: str) -> None:
        self.detected.append((gradient, state_key))


def _install_torch_npu(
    monkeypatch,
    *,
    selected: list[bool] | None = None,
) -> tuple[TorchNpuCheckerFake, list[tuple[str, str]]]:
    checker = TorchNpuCheckerFake(selected=selected)
    state_events: list[tuple[str, str]] = []

    torch_npu = ModuleType("torch_npu")
    vars(torch_npu)["asd"] = SimpleNamespace(asd=SimpleNamespace(matmul_check=checker))
    vars(torch_npu)["_C"] = SimpleNamespace(
        _npu_set_module_train_state=lambda state: state_events.append(("model", state)),
        _npu_set_call_state=lambda state: state_events.append(("call", state)),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    return checker, state_events


def test_sdc_config_rejects_checksum_without_gradient_detection() -> None:
    with pytest.raises(ValueError, match=r"requires --sdc.gradient-enabled=true"):
        SDC.Config(with_checksum=True)


@pytest.mark.parametrize(
    "hccl_mode",
    [
        pytest.param(-1, id="below-range"),
        pytest.param(4, id="above-range"),
        pytest.param(1.5, id="non-integer"),
    ],
)
def test_sdc_config_rejects_invalid_hccl_modes(hccl_mode: Any) -> None:
    with pytest.raises(ValueError, match="must be 0, 1, 2 or 3"):
        SDC.Config(hccl_mode=hccl_mode)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        pytest.param("cooldown", 0, id="cooldown-below-range"),
        pytest.param("cooldown", 1.5, id="cooldown-non-integer"),
        pytest.param("strikes_num", 0, id="strikes-num-below-range"),
        pytest.param("strikes_window", 0, id="strikes-window-below-range"),
        pytest.param("checksum_cooldown", 0, id="checksum-cooldown-below-range"),
        pytest.param("upper_thresh1", 2, id="upper-thresh1-below-range"),
        pytest.param("upper_thresh2", 2, id="upper-thresh2-below-range"),
        pytest.param("grad_sample_interval", 0, id="grad-sample-interval-below-range"),
    ],
)
def test_sdc_config_rejects_invalid_gradient_tuning(option: str, value: Any) -> None:
    with pytest.raises(ValueError, match="must be an integer greater than or equal to"):
        SDC.Config(gradient_enabled=True, **{option: value})


def test_sdc_config_rejects_non_default_tuning_without_gradient_detection() -> None:
    with pytest.raises(ValueError, match=r"non-default --sdc gradient tuning requires"):
        SDC.Config(cooldown=6)


# Gradient monitoring


def _compiled_trainer_config(
    *,
    compile_enabled: bool = True,
    backend: str = "inductor",
    pipeline_parallel_degree: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        compile=CompileConfig(model=ModelCompileConfig(backend=backend)) if compile_enabled else None,
        parallelism=SimpleNamespace(pipeline_parallel_degree=pipeline_parallel_degree),
    )


def _build_gradient_sdc(model_parts: list[Any], accumulation_steps: int = 1, **options: Any) -> SDC:
    return SDC.Config(gradient_enabled=True, **options).build(
        trainer_config=_compiled_trainer_config(),
        model_parts=model_parts,
        gradient_accumulation_steps=accumulation_steps,
    )


@pytest.fixture(autouse=True)
def _isolate_native_sdc_environment(monkeypatch):
    monkeypatch.delenv("NPU_ASD_CONFIG", raising=False)
    monkeypatch.delenv("NPU_ASD_ENABLE", raising=False)
    with torch.random.fork_rng(devices=[]):
        yield


@pytest.mark.parametrize(
    ("accumulation_steps", "expected_submissions"),
    [
        pytest.param(1, [1, 2, 3], id="every-step"),
        pytest.param(3, [0, 0, 1, 1], id="every-third-step"),
    ],
)
def test_sdc_submits_only_at_configured_accumulation_boundaries(
    monkeypatch,
    accumulation_steps: int,
    expected_submissions: list[int],
) -> None:
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.grad = torch.ones_like(model.weight)
    checker, _ = _install_torch_npu(monkeypatch, selected=[True] * 4)
    sdc = _build_gradient_sdc([model], accumulation_steps)

    for expected in expected_submissions:
        sdc.finalize_sdc_step()
        assert len(checker.detected) == expected

    gradient, name = checker.detected[0]
    assert torch.equal(gradient, model.weight.grad)
    assert name == "weight_backward"

    sdc.discard_step()
    before = len(checker.detected)
    sdc._microbatch = accumulation_steps - 1
    sdc.discard_step()
    assert sdc._microbatch == 0
    assert len(checker.detected) == before
    for _ in range(accumulation_steps - 1):
        sdc.finalize_sdc_step()
        assert len(checker.detected) == before
    sdc.finalize_sdc_step()
    assert len(checker.detected) == before + 1


@pytest.mark.parametrize(
    ("dtype", "expected_flag"),
    [
        pytest.param(torch.bfloat16, True, id="bf16"),
        pytest.param(torch.float32, True, id="fp32"),
        pytest.param(torch.float16, False, id="fp16-excluded"),
    ],
)
def test_sdc_marks_only_native_checksum_dtypes(monkeypatch, dtype: torch.dtype, expected_flag: bool) -> None:
    checker, _ = _install_torch_npu(monkeypatch, selected=[True])
    model = torch.nn.Linear(2, 2, bias=False, dtype=dtype)

    _build_gradient_sdc([model])

    assert checker.matmul_dtype_supported is expected_flag


# Checksum graph instrumentation


@pytest.mark.parametrize(
    ("dtype", "device", "is_inference", "expected_checks"),
    [
        pytest.param(torch.bfloat16, "npu", False, 1, id="bf16-training"),
        pytest.param(torch.float32, "npu", False, 1, id="fp32-training"),
        pytest.param(torch.float16, "npu", False, 0, id="fp16-unsupported"),
        pytest.param(torch.bfloat16, "cpu", False, 0, id="cpu-excluded"),
        pytest.param(torch.float32, "npu", True, 0, id="inference-excluded"),
    ],
)
def test_checksum_pass_instruments_native_supported_training_dtypes(
    monkeypatch,
    dtype: torch.dtype,
    device: str,
    is_inference: bool,
    expected_checks: int,
) -> None:
    # Fake tensors provide NPU graph metadata without executing an NPU kernel.
    monkeypatch.setattr(inductor_config, "post_grad_custom_post_pass", None)
    fake_mode = FakeTensorMode()
    value = FakeTensor(fake_mode, torch.empty((2, 2), device="meta", dtype=dtype), torch.device(device))
    graph = torch.fx.Graph()
    left = graph.placeholder("left")
    right = graph.placeholder("right")
    output = graph.call_function(torch.ops.aten.mm.default, args=(left, right))
    graph.output(output)
    for node in (left, right, output):
        node.meta["val"] = value

    sdc_checksum.install_checksum_pass()
    passes = get_custom_graph_passes(inductor_config.post_grad_custom_post_pass)
    assert len(passes) == 1
    passes[0](graph, is_inference=is_inference)
    graph.lint()

    checks = [
        node
        for node in graph.nodes
        if node.op == "call_function" and node.target == torch.ops.torchtitan_npu.sdc_matmul_checksum.default
    ]
    assert len(checks) == expected_checks
    if checks:
        assert checks[0].args == (left, right, output)
        assert checks[0].meta["val"] is None


# SDC facade


def test_sdc_build_finishes_runtime_initialization_in_one_call(monkeypatch) -> None:
    checker, state_events = _install_torch_npu(monkeypatch, selected=[True])
    monkeypatch.delenv("NPU_ASD_CONFIG", raising=False)
    monkeypatch.delenv("NPU_ASD_ENABLE", raising=False)
    checksum_installs: list[bool] = []
    checksum_module = ModuleType("torchtitan_npu.extensions.compile.sdc_checksum")

    def install_checksum_pass() -> None:
        checksum_installs.append(True)

    vars(checksum_module)["install_checksum_pass"] = install_checksum_pass
    monkeypatch.setitem(sys.modules, "torchtitan_npu.extensions.compile.sdc_checksum", checksum_module)
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16)))

    SDC.Config(
        gradient_enabled=True,
        with_checksum=True,
        hccl_mode=2,
        cooldown=6,
        strikes_num=4,
        strikes_window=481,
        checksum_cooldown=181,
        upper_thresh1=1_000_001,
        upper_thresh2=101,
        grad_sample_interval=4,
    ).build(
        trainer_config=_compiled_trainer_config(),
        model_parts=[model],
        gradient_accumulation_steps=2,
    )

    assert checker.hook_enabled == 1
    assert checker.with_checksum is True
    assert checker.cooldown == 6
    assert checker.strikes_num == 4
    assert checker.strikes_window == 481
    assert checker.checksum_cooldown == 181
    assert checker.upper_thresh1 == 1_000_001
    assert checker.upper_thresh2 == 101
    assert checker.grad_sample_interval == 4
    assert checker.stream_initializations == 1
    assert checker.startups == 1
    assert checker.matmul_dtype_supported is True
    assert checker.check_stat == {
        "weight_backward": {"avg": 0.0, "pre_val": 0.0, "step": 0, "none_zero_step": 0},
    }
    assert os.environ["NPU_ASD_ENABLE"] == "2"
    assert state_events == [("model", "train"), ("call", "backward")]
    assert checksum_installs == [True]


@pytest.mark.parametrize(
    ("trainer_options", "message"),
    [
        pytest.param({"compile_enabled": False}, r"requires compile.model to be configured", id="compile-disabled"),
        pytest.param({"backend": "aot_eager"}, r"requires compile.model.backend='inductor'", id="non-inductor-backend"),
        pytest.param({"pipeline_parallel_degree": 2}, r"does not support pipeline parallelism", id="pipeline-parallel"),
    ],
)
def test_active_sdc_validates_compile_before_runtime_changes(
    monkeypatch,
    trainer_options: dict[str, Any],
    message: str,
) -> None:
    checker, state_events = _install_torch_npu(monkeypatch)
    trainer_config = _compiled_trainer_config(**trainer_options)

    with pytest.raises(ValueError, match=message):
        SDC.Config(gradient_enabled=True).build(
            trainer_config=trainer_config, model_parts=[], gradient_accumulation_steps=1
        )

    assert checker.hook_enabled is None
    assert checker.startups == 0
    assert state_events == []


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        pytest.param({"NPU_ASD_ENABLE": "4"}, r"invalid native SDC switch", id="invalid-native-value"),
        pytest.param(
            {"NPU_ASD_ENABLE": "2"},
            r"cannot be combined with enabled NPU_ASD_ENABLE",
            id="native-hccl-enabled",
        ),
        pytest.param(
            {"NPU_ASD_CONFIG": "enable:false,enable:true"},
            r"cannot be combined with enabled NPU_ASD_CONFIG",
            id="last-enable-entry-wins",
        ),
    ],
)
def test_compiled_sdc_rejects_enabled_native_environment(
    monkeypatch,
    environment: dict[str, str],
    message: str,
) -> None:
    checker, state_events = _install_torch_npu(monkeypatch)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=message):
        SDC.Config(gradient_enabled=True).build(
            trainer_config=_compiled_trainer_config(), model_parts=[], gradient_accumulation_steps=1
        )

    assert checker.hook_enabled is None
    assert checker.startups == 0
    assert state_events == []


# Trainer integration


def _patch_trainer_sdc_flow(monkeypatch) -> tuple[list[object], TrainerEx.Config]:
    events: list[object] = []

    def finalize_sdc_step() -> None:
        events.append("sdc-after-step")

    def build_sdc(
        *, trainer_config: object, model_parts: list[Any], gradient_accumulation_steps: int
    ) -> SimpleNamespace:
        events.append(("sdc-create", trainer_config, tuple(model_parts), gradient_accumulation_steps))
        return SimpleNamespace(finalize_sdc_step=finalize_sdc_step)

    config = cast(
        "TrainerEx.Config",
        SimpleNamespace(
            compile=None,
            sdc=SimpleNamespace(build=build_sdc),
            anticipatory=SimpleNamespace(enable=False),
            extension=ExtensionConfig(),
            training=SimpleNamespace(extension=SimpleNamespace(allow_hf32=True)),
        ),
    )

    def base_init(trainer: TrainerEx, received_config: object) -> None:
        events.append(("base-init", received_config))
        trainer.engine = object.__new__(TrainingEngineEx)
        trainer.engine.model_parts = ["model"]
        trainer.gradient_accumulation_steps = 2
        events.append("base-model-setup")

    def forward_backward_step(_engine: TrainingEngine, **kwargs: object) -> str:
        events.append(("base-step", kwargs))
        return "base-result"

    monkeypatch.setattr(TrainerEx.__base__, "__init__", base_init)
    monkeypatch.setattr("torchtitan_npu.extensions.torchtitan.trainer.set_allow_hf32", lambda _allow_hf32: None)
    monkeypatch.setattr(TrainingEngine, "_non_pp_forward_backward_microbatch", forward_backward_step)
    return events, config


def test_trainer_initializes_sdc_once_after_model_setup(monkeypatch) -> None:
    events, config = _patch_trainer_sdc_flow(monkeypatch)

    trainer = cast("TrainerEx", object.__new__(TrainerEx))
    TrainerEx.__init__(trainer, config)
    result = trainer.engine._non_pp_forward_backward_microbatch(
        inputs={"tokens": "batch"},  # type: ignore[dict-item]
        labels=cast("torch.Tensor", "labels"),
        model_kwargs={},
        loss_kwargs={"global_valid_tokens": "valid-tokens"},
    )

    assert result == "base-result"
    assert events == [
        ("base-init", config),
        "base-model-setup",
        ("sdc-create", config, ("model",), 2),
        (
            "base-step",
            {
                "inputs": {"tokens": "batch"},
                "labels": "labels",
                "model_kwargs": {},
                "loss_kwargs": {"global_valid_tokens": "valid-tokens"},
            },
        ),
        "sdc-after-step",
    ]


def test_trainer_failed_backward_does_not_advance_gradient_accumulation(monkeypatch) -> None:
    checker, _ = _install_torch_npu(monkeypatch, selected=[True])
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 2)))
    model.weight.grad = torch.ones_like(model.weight)
    sdc = _build_gradient_sdc([model], accumulation_steps=2)
    engine = object.__new__(TrainingEngineEx)
    engine._sdc = sdc
    engine.anticipatory_schedule = None
    outcomes = iter(["ok", "failure", "ok"])

    def forward_backward_step(_engine: TrainingEngine, *_args: Any, **_kwargs: Any) -> str:
        outcome = next(outcomes)
        if outcome == "failure":
            raise RuntimeError("backward failed")
        return outcome

    monkeypatch.setattr(TrainingEngine, "_non_pp_forward_backward_microbatch", forward_backward_step)

    assert engine._non_pp_forward_backward_microbatch() == "ok"
    assert checker.detected == []
    with pytest.raises(RuntimeError, match="backward failed"):
        engine._non_pp_forward_backward_microbatch()
    assert checker.detected == []
    assert engine._non_pp_forward_backward_microbatch() == "ok"

    assert len(checker.detected) == 1
    assert checker.detected[0][1] == "weight_backward"
    assert torch.equal(checker.detected[0][0], torch.ones(2, 2))


# GraphTrainerEx 0.4.0 contract


@pytest.mark.parametrize(
    ("target", "shape"),
    [
        pytest.param(torch.ops.aten.mm.default, (2, 2), id="mm"),
        pytest.param(torch.ops.aten.matmul.default, (2, 2), id="matmul"),
        pytest.param(torch.ops.aten.bmm.default, (2, 2, 2), id="bmm"),
    ],
)
def test_sdc_checksum_graph_pass_is_idempotent_and_preserves_regional_tag(
    target: Any,
    shape: tuple[int, ...],
) -> None:
    fake_mode = FakeTensorMode()
    value = FakeTensor(fake_mode, torch.empty(shape, device="meta", dtype=torch.bfloat16), torch.device("npu"))
    graph = torch.fx.Graph()
    left = graph.placeholder("left")
    right = graph.placeholder("right")
    output = graph.call_function(target, args=(left, right))
    graph.output(output)
    for node in (left, right, output):
        node.meta["val"] = value
    output.meta["custom"] = {"compile_with_inductor": {"inductor_configs": {"epilogue_fusion": True}}}
    gm = torch.fx.GraphModule({}, graph)

    sdc_checksum.sdc_checksum_graph_pass(gm, ())
    sdc_checksum.sdc_checksum_graph_pass(gm, ())

    checks = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target == torch.ops.torchtitan_npu.sdc_matmul_checksum.default
    ]
    assert len(checks) == 1
    check = checks[0]
    assert check.args == (left, right, output)
    assert check.meta["val"] is None
    assert check.meta["custom"]["compile_with_inductor"] == {"inductor_configs": {"epilogue_fusion": True}}
    # Mutating the copied tag must not alias the producer node's metadata dict.
    check.meta["custom"]["compile_with_inductor"]["inductor_configs"]["epilogue_fusion"] = False
    assert output.meta["custom"]["compile_with_inductor"]["inductor_configs"]["epilogue_fusion"] is True


def test_graph_sdc_pipeline_selection_and_insertion() -> None:
    with pytest.raises(ValueError, match=r"requires sdc.with_checksum=true"):
        graph_sdc.prepare_graph_compile_config(
            False, GraphTrainerCompileConfig(pass_pipeline=graph_sdc.CHECKSUM_GRAPH_PASS_PIPELINE)
        )
    with pytest.raises(ValueError, match=r"requires compile.enable_passes=true"):
        graph_sdc.prepare_graph_compile_config(True, GraphTrainerCompileConfig(enable_passes=False))
    with pytest.raises(ValueError, match=r"does not support precompiled graph artifacts"):
        graph_sdc.prepare_graph_compile_config(True, GraphTrainerCompileConfig(precompile_artifact_dir="/tmp/graph"))
    with pytest.raises(ValueError, match=r"cannot disable sdc_checksum_graph_pass"):
        graph_sdc.prepare_graph_compile_config(
            True, GraphTrainerCompileConfig(disable_passes=["sdc_checksum_graph_pass"])
        )
    with pytest.raises(ValueError, match=r"supports only GraphTrainer pass pipelines"):
        graph_sdc.prepare_graph_compile_config(True, GraphTrainerCompileConfig(pass_pipeline="npu_auto_overlap"))

    default_selected = graph_sdc.prepare_graph_compile_config(True, GraphTrainerCompileConfig(pass_pipeline="default"))
    assert default_selected.pass_pipeline == graph_sdc.CHECKSUM_GRAPH_PASS_PIPELINE
    mutation_selected = graph_sdc.prepare_graph_compile_config(
        True, GraphTrainerCompileConfig(pass_pipeline=graph_sdc.MUTATION_FUNCTIONALIZATION_PIPELINE)
    )
    assert mutation_selected.pass_pipeline == graph_sdc._MUTATION_CHECKSUM_GRAPH_PASS_PIPELINE
    assert mutation_selected.pass_pipeline == "mutation-functionalization+npu_sdc_checksum"

    for base_pipeline, inductor_mode, terminal_pass in (
        ("default", "regional", regional_inductor_pass),
        ("default", "full", full_inductor_compilation_pass),
        (graph_sdc.MUTATION_FUNCTIONALIZATION_PIPELINE, "regional", regional_inductor_pass),
    ):
        compile_cfg = graph_sdc.prepare_graph_compile_config(
            True,
            GraphTrainerCompileConfig(pass_pipeline=base_pipeline, inductor_compilation=inductor_mode),
        )
        cfg = SimpleNamespace(
            compile=compile_cfg,
            sdc=SDC.Config(gradient_enabled=True, with_checksum=True),
            model=SimpleNamespace(layers=()),
            training=SimpleNamespace(disable_cuda_graphs=True),
            parallelism=SimpleNamespace(pipeline_parallel_degree=1),
        )
        passes = PASS_PIPELINE_REGISTRY[compile_cfg.pass_pipeline](
            SimpleNamespace(state_fqns=()), cfg, parallelism_context=None
        )
        targets = [p.func if isinstance(p, partial) else p for p in passes]
        checksum_idx = targets.index(sdc_checksum.sdc_checksum_graph_pass)
        assert targets[checksum_idx + 1] is terminal_pass

    with pytest.raises(ValueError, match=r"requires sdc.with_checksum=true"):
        PASS_PIPELINE_REGISTRY[graph_sdc.CHECKSUM_GRAPH_PASS_PIPELINE](
            SimpleNamespace(state_fqns=()),
            SimpleNamespace(compile=default_selected, sdc=SDC.Config()),
            parallelism_context=None,
        )
    with pytest.raises(ValueError, match=r"returned no terminal Inductor pass"):
        graph_sdc._insert_checksum_pass([lambda gm, _inputs: gm], base_pipeline="custom")


def test_npu_graph_training_engine_sdc_lifecycle_and_validation(monkeypatch) -> None:
    assert GraphTrainerEx.Config._supports_graph_compile is True
    assert TrainerEx.Config._supports_graph_compile is False

    checker, _ = _install_torch_npu(monkeypatch, selected=[True])
    monkeypatch.setattr(inductor_config, "post_grad_custom_post_pass", None)
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 2)))

    def _make_graph_cfg(
        *,
        sdc_cfg: SDC.Config | None = None,
        disable_cuda_graphs: bool = True,
        sdc_replayer: object | None = None,
        pass_pipeline: str = "default",
    ) -> SimpleNamespace:
        return SimpleNamespace(
            _supports_graph_compile=True,
            compile=GraphTrainerCompileConfig(pass_pipeline=pass_pipeline),
            sdc=sdc_cfg if sdc_cfg is not None else SDC.Config(),
            sdc_replayer=sdc_replayer,
            training=SimpleNamespace(disable_cuda_graphs=disable_cuda_graphs),
            parallelism=SimpleNamespace(pipeline_parallel_degree=1),
        )

    seen_configs: list[object] = []

    def fake_graph_engine_init(engine_self: NPUGraphTrainingEngine, cfg: Any, **_kwargs: Any) -> None:
        seen_configs.append(cfg)
        engine_self.config = cfg

    monkeypatch.setattr(GraphTrainingEngine, "__init__", fake_graph_engine_init)

    mutated_sdc = SDC.Config()
    mutated_sdc.with_checksum = True
    with pytest.raises(ValueError, match=r"requires --sdc.gradient-enabled=true"):
        NPUGraphTrainingEngine(
            cast("GraphTrainerEx.Config", _make_graph_cfg(sdc_cfg=mutated_sdc)),
            model_config=SimpleNamespace(),
            max_num_documents=None,
            output_dir="",
        )
    assert seen_configs == []

    graph_cfg = _make_graph_cfg(
        sdc_cfg=SDC.Config(gradient_enabled=True, with_checksum=True),
        disable_cuda_graphs=False,
    )
    engine = NPUGraphTrainingEngine(
        cast("GraphTrainerEx.Config", graph_cfg),
        model_config=SimpleNamespace(),
        max_num_documents=None,
        output_dir="",
    )
    assert seen_configs == [graph_cfg]
    assert engine.config is graph_cfg
    assert graph_cfg.compile.pass_pipeline == graph_sdc.CHECKSUM_GRAPH_PASS_PIPELINE

    with pytest.raises(ValueError, match=r"requires --sdc.gradient-enabled=true"):
        mutated_sdc.build(trainer_config=graph_cfg, model_parts=[model], gradient_accumulation_steps=1)
    with monkeypatch.context() as cuda_monkeypatch:
        cuda_monkeypatch.setattr("torchtitan_npu.extensions.components.sdc.sdc.cuda_graphs_supported", lambda: True)
        with pytest.raises(ValueError, match=r"requires training.disable_cuda_graphs=true"):
            SDC.Config(gradient_enabled=True).build(
                trainer_config=_make_graph_cfg(disable_cuda_graphs=False),
                model_parts=[model],
                gradient_accumulation_steps=1,
            )
    with pytest.raises(ValueError, match=r"SDC replay cannot be combined"):
        SDC.Config(gradient_enabled=True).build(
            trainer_config=_make_graph_cfg(sdc_replayer=object()),
            model_parts=[model],
            gradient_accumulation_steps=1,
        )

    # Ascend NPU reports cuda_graphs_supported() == False, so disable_cuda_graphs=False is accepted.
    # Outer gradient_accumulation_steps > 1 (e.g. Document CP + GA) must still submit every step
    # because NPUGraphTrainingEngine.forward_backward() executes once per optimizer step.
    monkeypatch.setattr("torchtitan_npu.extensions.components.sdc.sdc.cuda_graphs_supported", lambda: False)
    sdc = SDC.Config(gradient_enabled=True, with_checksum=True).build(
        trainer_config=graph_cfg,
        model_parts=[model],
        gradient_accumulation_steps=3,
    )
    assert get_custom_graph_passes(inductor_config.post_grad_custom_post_pass) == ()

    engine._sdc = sdc
    expected_grad = torch.full((2, 2), 3.0)
    outcomes = iter(["fail", "ok", "ok"])

    def fake_forward_backward(_engine_self: TrainingEngine, *_args: Any, **_kwargs: Any) -> str:
        if next(outcomes) == "fail":
            raise RuntimeError("graph step failed")
        model.weight.grad = expected_grad.clone()
        return "step-result"

    monkeypatch.setattr(TrainingEngine, "forward_backward", fake_forward_backward)

    with pytest.raises(RuntimeError, match="graph step failed"):
        engine.forward_backward()
    assert checker.detected == []

    assert engine.forward_backward() == "step-result"
    assert len(checker.detected) == 1
    assert checker.detected[0][1] == "weight_backward"
    assert torch.equal(checker.detected[0][0], expected_grad)

    assert engine.forward_backward() == "step-result"
    assert len(checker.detected) == 2
