# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torchao_npu.ops import mxfp8_all_to_all as exchange_ops

_QUANT_PARAMS = (32, "rint", 1, 0.0)
_EXCHANGES = (exchange_ops.mxfp8_all_to_all, exchange_ops.mxfp8_all_to_all_quantized)


@pytest.mark.parametrize("exchange", _EXCHANGES)
@pytest.mark.parametrize(
    "shape, block_size, error",
    [
        ((64,), 32, "expects a 2D"),
        ((1, 2, 64), 32, "expects a 2D"),
        ((2, 64), 0, "block_size"),
        ((2, 64), 48, "block_size"),
    ],
)
def test_mxfp8_all_to_all_rejects_invalid_activation(exchange, shape, block_size, error):
    with pytest.raises(ValueError, match=error):
        exchange(torch.empty(shape), [2], [2], quant_params=(block_size, *_QUANT_PARAMS[1:]))
