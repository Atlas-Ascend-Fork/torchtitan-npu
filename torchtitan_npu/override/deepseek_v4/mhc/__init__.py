# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4 MHC overrides (registry-facing module).

The CANN fused implementations live in ``ascendc.py``, the hand-written
Triton kernels in ``triton.py``, and the TileLang HcHead/HcPre/HcPost implementations
in ``tilelang.py``; the registrations are defined here so the override paths
stay ``override.deepseek_v4.mhc.{asc_hc_pre, tilelang_hc_pre, asc_hc_post, triton_hc_pre,
triton_hc_post, triton_hc_head, tilelang_hc_head, tilelang_hc_post}``.
The HcHead entries (``triton_hc_head`` / ``tilelang_hc_head``) target the same
``HcHead.Config`` node, while the HcPost entries (``asc_hc_post`` /
``triton_hc_post`` / ``tilelang_hc_post``) target the same ``HcPost.Config``
node. Only one entry from each family can be enabled at a time; HcPre, HcPost
and HcHead overrides target separate nodes and may coexist across families.
Backend modules are imported lazily when their factory is selected so enabling
AscendC entries does not import optional Triton or TileLang packages.
"""

from typing import TYPE_CHECKING

from torchtitan.config import derive, override
from torchtitan.models.deepseek_v4.mhc import HcHead, HcPost, HcPre

if TYPE_CHECKING:
    from .ascendc import AscHcPost, AscHcPre
    from .tilelang import TilelangHcHead, TilelangHcPost, TilelangHcPre
    from .triton import TritonHcHead, TritonHcPost, TritonHcPre


@override(
    target=HcPre.Config,
    exact=True,
    description="NPU fused DeepSeek-V4 HcPre via cann_ops_transformer.mhc_pre_sinkhorn",
)
def asc_hc_pre(cfg: HcPre.Config) -> "AscHcPre.Config":
    from .ascendc import AscHcPre

    return derive(cfg, AscHcPre.Config)


@override(
    target=HcPre.Config,
    exact=True,
    description="DeepSeek-V4 HcPre backed by TileKernels Split/Apply and torch_npu Sinkhorn",
)
def tilelang_hc_pre(cfg: HcPre.Config) -> "TilelangHcPre.Config":
    from .tilelang import TilelangHcPre

    return derive(cfg, TilelangHcPre.Config)


@override(
    target=HcPost.Config,
    exact=True,
    description="NPU fused DeepSeek-V4 HcPost via cann_ops_transformer.ops.mhc_post",
)
def asc_hc_post(cfg: HcPost.Config) -> "AscHcPost.Config":
    from .ascendc import AscHcPost

    return derive(cfg, AscHcPost.Config)


@override(
    target=HcPost.Config,
    exact=True,
    description="DeepSeek-V4 HcPost backed by external TileKernels mhc_post",
)
def tilelang_hc_post(cfg: HcPost.Config) -> "TilelangHcPost.Config":
    from .tilelang import TilelangHcPost

    return derive(cfg, TilelangHcPost.Config)


@override(
    target=HcPre.Config,
    exact=True,
    description="Triton DeepSeek-V4 HcPre kernels",
)
def triton_hc_pre(cfg: HcPre.Config) -> "TritonHcPre.Config":
    from .triton import TritonHcPre

    return derive(cfg, TritonHcPre.Config)


@override(
    target=HcPost.Config,
    exact=True,
    description="Triton DeepSeek-V4 HcPost kernels",
)
def triton_hc_post(cfg: HcPost.Config) -> "TritonHcPost.Config":
    from .triton import TritonHcPost

    return derive(cfg, TritonHcPost.Config)


@override(
    target=HcHead.Config,
    exact=True,
    description="Triton DeepSeek-V4 HcHead kernels",
)
def triton_hc_head(cfg: HcHead.Config) -> "TritonHcHead.Config":
    from .triton import TritonHcHead

    return derive(cfg, TritonHcHead.Config)


@override(
    target=HcHead.Config,
    exact=True,
    description="TileLang fused DeepSeek-V4 HcHead kernel",
)
def tilelang_hc_head(cfg: HcHead.Config) -> "TilelangHcHead.Config":
    from .tilelang import TilelangHcHead

    return derive(cfg, TilelangHcHead.Config)
