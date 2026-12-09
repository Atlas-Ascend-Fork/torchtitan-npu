# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torchao_npu.ops.mxfp8_wire import _contiguous_strides


@pytest.mark.parametrize(
    "shape",
    [(4, 0, 64), (0, 4, 64), (4, 6, 0), (0, 0, 4), (4, 0), (0, 4), (3, 5, 7)],
)
def test_contiguous_strides_match_torch_empty(shape: tuple[int, ...]) -> None:
    """The layout helper reproduces ``torch.empty`` strides, empty dims included.

    ``torch.empty`` counts an empty dimension as one unit when it accumulates the
    stride, so ``(4, 0, 64)`` is still ``(64, 64, 1)``. Accumulating the raw size
    instead would collapse every outer stride to zero and make a compiled graph
    reject the empty payload on a stride mismatch.
    """
    assert _contiguous_strides(shape) == tuple(torch.empty(shape).stride())
