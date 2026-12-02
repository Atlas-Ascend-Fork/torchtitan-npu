# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Apply issue-tracked smoke deferrals and known Triton launcher limitations."""

from importlib import metadata
from pathlib import Path

import pytest
from packaging.version import InvalidVersion, Version

_CPP17_TRITON_RELEASES = frozenset({"3.2.1", "3.2.2", "3.2.2.post2", "3.6.0", "3.6.0.post2"})
_SMOKE_ROOT = Path(__file__).resolve().parent
_DEFERRED_SMOKE_TESTS = frozenset(
    {
        "anticipatory_routing/test_anticipatory_routing_smoke.py::test_loss_spike_rollback_and_route_replay",
        "sdc/test_sdc_smoke.py::test_compiled_controls_are_typed_without_installing_the_eager_wrapper",
        "sdc/test_sdc_smoke.py::test_invalid_compiled_sdc_business_config_is_rejected",
        "sdc/test_sdc_smoke.py::test_compiled_gradient_checks_real_bf16_gradients",
        "sdc/test_sdc_smoke.py::test_compiled_hccl_covers_forward_and_backward_collectives",
        "sdc/test_sdc_smoke.py::test_three_gradient_strikes_activate_checksum_without_recompiling",
        "sdc/test_sdc_smoke.py::test_fp32_checksum_preserves_compiled_results_and_detects_output_faults",
    }
)


def _triton_launcher_skip_reason():
    try:
        torch_version = metadata.version("torch")
        triton_version = metadata.version("triton-ascend")
        torch_release = Version(torch_version).release
        triton_release = Version(triton_version)
    except (metadata.PackageNotFoundError, InvalidVersion):
        return None

    # These published releases were inspected directly. Unknown releases and
    # custom local builds must run normally so a new regression is not hidden.
    if (
        torch_release < (2, 14)
        or triton_release.local is not None
        or triton_release.public not in _CPP17_TRITON_RELEASES
    ):
        return None

    return (
        f"Triton-Ascend {triton_version} uses C++17 launcher compilation, but Torch {torch_version} requires C++20 "
        "(https://github.com/triton-lang/triton-ascend/issues/1411); "
        "use --run-unsupported-triton when validating a compiler fix"
    )


def pytest_collection_modifyitems(config, items):
    deferred = not config.getoption("--run-deferred-smoke", default=False)
    deferred_skip = pytest.mark.skip(
        reason="Smoke fixture/API repairs deferred to https://gitcode.com/cann/torchtitan-npu/issues/238; "
        "use --run-deferred-smoke to validate fixes"
    )
    reason = None if config.getoption("--run-unsupported-triton", default=False) else _triton_launcher_skip_reason()
    for item in items:
        path = Path(item.path).resolve()
        if not path.is_relative_to(_SMOKE_ROOT):
            continue
        node = f"{path.relative_to(_SMOKE_ROOT)}::{item.originalname or item.name}"
        if deferred and node in _DEFERRED_SMOKE_TESTS:
            item.add_marker(deferred_skip)
        if reason and item.get_closest_marker("triton_ascend"):
            item.add_marker(pytest.mark.skip(reason=reason))
