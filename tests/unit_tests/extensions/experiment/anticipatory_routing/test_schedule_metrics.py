# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import torch

from torchtitan_npu.extensions.experiment.anticipatory_routing.schedule import StepData, SuppliedMicrobatches


def test_throughput_counts_processed_tokens_for_masked_and_multi_objective_batches():
    masked = SimpleNamespace(loss_token_counts=torch.tensor(2))
    multi_objective = SimpleNamespace(loss_token_counts=torch.tensor([4, 3]))
    step = StepData(microbatches=[masked, multi_objective], load_times=[0.25, 0.5])
    metrics = SimpleNamespace(ntokens_since_last_log=0, data_loading_times=[])

    batches = SuppliedMicrobatches(step, metrics, tokens_per_microbatch=4)
    assert next(batches) is masked
    assert metrics.ntokens_since_last_log == 4
    assert next(batches) is multi_objective
    assert metrics.ntokens_since_last_log == 8
    assert metrics.data_loading_times == step.load_times
