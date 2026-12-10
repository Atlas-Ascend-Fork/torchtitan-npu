# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU contracts for the device-family detectors."""

import pytest

import torchtitan_npu.patches.torch_npu.device as device

pytestmark = pytest.mark.cpu


@pytest.fixture(autouse=True)
def _reset_ascend910_cache(monkeypatch):
    monkeypatch.setattr(device, "_IS_ASCEND910", None)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("Ascend910B4", True), ("Ascend910_93", True), ("Ascend950", False)],
)
def test_is_ascend910_matches_device_family(name, expected, monkeypatch):
    monkeypatch.setattr(device.torch_npu.npu, "get_device_name", lambda *args, **kwargs: name)
    assert device.is_ascend910() is expected


def test_is_ascend910_caches_only_a_successful_probe(monkeypatch):
    """An early probe without a device must not stick; a successful one is cached."""
    probes = []

    def fake_get_device_name(*args, **kwargs):
        probes.append(1)
        if len(probes) == 1:
            raise RuntimeError("no device selected yet")
        return "Ascend910B"

    monkeypatch.setattr(device.torch_npu.npu, "get_device_name", fake_get_device_name)

    assert device.is_ascend910() is False
    assert device.is_ascend910() is True
    assert device.is_ascend910() is True
    assert len(probes) == 2


def test_is_ascend910_caches_a_successful_non_910_probe(monkeypatch):
    probes = []

    def fake_get_device_name(*args, **kwargs):
        probes.append(1)
        return "Ascend950"

    monkeypatch.setattr(device.torch_npu.npu, "get_device_name", fake_get_device_name)

    assert device.is_ascend910() is False
    assert device.is_ascend910() is False
    assert len(probes) == 1
