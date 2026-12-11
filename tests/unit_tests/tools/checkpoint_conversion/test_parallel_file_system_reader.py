# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regression tests for ParallelFileSystemReader and 0.4.0 EMA export guard."""

import importlib.util
import types
from collections.abc import Iterable
from pathlib import Path
from unittest.mock import patch

import pytest


def _load_checkpoint_conversion_module():
    root = Path(__file__).resolve().parents[4]
    path = root / "torchtitan_npu" / "tools" / "checkpoint_conversion" / "convert_to_hf.py"
    spec = importlib.util.spec_from_file_location("checkpoint_conversion_reader_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parallel_file_system_reader_completes_empty_plan(tmp_path: Path) -> None:
    checkpoint_conversion = _load_checkpoint_conversion_module()
    reader = checkpoint_conversion.ParallelFileSystemReader(tmp_path)

    future = reader.read_data(types.SimpleNamespace(items=[]), object())

    assert future.wait() is None


def test_parallel_file_system_reader_keeps_nonempty_file_parallelism(tmp_path: Path) -> None:
    checkpoint_conversion = _load_checkpoint_conversion_module()
    reader = checkpoint_conversion.ParallelFileSystemReader(tmp_path, thread_count=16)
    reader.storage_data = {
        0: types.SimpleNamespace(relative_path="shard-0"),
        1: types.SimpleNamespace(relative_path="shard-1"),
    }
    worker_counts: list[int] = []
    dispatched_files: list[list[str]] = []

    class RecordingExecutor:
        def __init__(self, max_workers: int) -> None:
            worker_counts.append(max_workers)

        def __enter__(self) -> "RecordingExecutor":
            return self

        @staticmethod
        def __exit__(*args: object) -> None:
            return None

        @staticmethod
        def map(_fn: object, items: Iterable[tuple[str, object]]) -> list[None]:
            dispatched_files.append([path for path, _ in items])
            return []

    plan = types.SimpleNamespace(items=[types.SimpleNamespace(storage_index=0), types.SimpleNamespace(storage_index=1)])
    with patch.object(checkpoint_conversion, "ThreadPoolExecutor", RecordingExecutor):
        assert reader.read_data(plan, object()).wait() is None

    assert worker_counts == [2]
    assert dispatched_files == [["shard-0", "shard-1"]]


def test_load_ema_state_dict_rejects_040_ema_checkpoint(tmp_path: Path) -> None:
    checkpoint_conversion = _load_checkpoint_conversion_module()
    fake_metadata = types.SimpleNamespace(
        state_dict_metadata={"ema.state.layers.0.weight.ema_params.decay_0_999": object()}
    )
    fake_reader = types.SimpleNamespace(read_metadata=lambda: fake_metadata)

    with (
        patch.object(checkpoint_conversion.dcp, "FileSystemReader", return_value=fake_reader),
        pytest.raises(NotImplementedError, match=r"0\.4\.0"),
    ):
        checkpoint_conversion._load_ema_state_dict({}, [], str(tmp_path))

    empty_metadata = types.SimpleNamespace(state_dict_metadata={"model.weight": object()})
    empty_reader = types.SimpleNamespace(read_metadata=lambda: empty_metadata)
    with patch.object(checkpoint_conversion.dcp, "FileSystemReader", return_value=empty_reader):
        assert checkpoint_conversion._load_ema_state_dict({}, [], str(tmp_path)) is None
