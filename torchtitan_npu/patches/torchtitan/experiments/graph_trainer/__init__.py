# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Patches for TorchTitan GraphTrainer."""

from torchtitan.experiments.graph_trainer import registry

from .extra_passes import GraphTrainerCompileConfig as GraphTrainerCompileConfig

register_graph_pass = registry.register_graph_pass  # pyrefly: ignore [missing-attribute]
