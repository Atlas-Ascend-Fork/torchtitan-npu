# 本地运行测试

在 Linux 环境中，从 `torchtitan-npu` 仓库根目录运行以下测试命令，全程使用同一个 Python 环境。

## 选择测试入口

| 验证目标 | 入口 | 设备要求 |
| --- | --- | --- |
| 配置、模型组件和工具的 CPU 行为 | `python -m pytest tests/unit_tests` | 无需可用的 NPU 设备，仍需配套的 Python 包与运行库 |
| 算子、注册和小范围设备行为 | `python -m pytest tests/smoke_tests` | 配套 CANN 环境，设备用例需要 Ascend NPU |
| 多步训练、分布式执行和 checkpoint 续训 | `tests.integration_tests.run_tests` | 按用例准备 NPU、数据和模型资产 |
| 格式、类型和合规检查 | [Lint 指南](lint_guide.md) | CPU 环境 |

## 准备环境

先按[安装指南](../user-guides/installation.md)安装本分支配套的 PyTorch、torch-npu、TorchTitan 和插件。CPU 单测也会导入真实的插件和上游模块，需要相应依赖及其共享库。

从 CPU 单测开始也需要加载 CANN 运行库。若安装目录不同，将以下路径替换为本机的环境脚本。

```bash
source "${ASCEND_SET_ENV_PATH:-/usr/local/Ascend/cann/set_env.sh}"
```

已预装配套 PyTorch 和 torch-npu、没有本地 wheel 目录时，直接安装测试依赖。有本地 wheel 目录时，可在安装命令中加上 `--find-links "$TORCH_PACKAGE_DIR"`，其中 `TORCH_PACKAGE_DIR` 指向已解压的 wheel 目录。已有测试依赖的环境可直接运行 `python -m pip check`。

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
```

部分测试会读取上游源码或测试资产。使用仓内辅助函数准备 `requirements.txt` 声明版本对应的 checkout，并指定其目录。该函数会检查已有 checkout 的工作区状态。[上游准备脚本](../../.ci/setup_torchtitan.sh)

```bash
source .ci/setup_torchtitan.sh
_setup_torchtitan "$PWD/third_party/torchtitan"
export TORCHTITAN_DIR="$PWD/third_party/torchtitan"
export PYTHONPATH="$PWD:$TORCHTITAN_DIR${PYTHONPATH:+:$PYTHONPATH}"
```

`TORCHTITAN_COMMIT` 可覆盖辅助脚本选择的版本。按本分支默认配套测试时，应确认该变量没有指向其他版本。运行前可检查当前解释器及其安装的包版本。

```bash
python - <<'PY'
import sys
from importlib.metadata import version
from importlib.util import find_spec

print(sys.executable)
print("torchtitan source:", find_spec("torchtitan").origin)
for name in ("torch", "torch-npu", "torchtitan", "pytest"):
    print(name, version(name))
PY
```

## CPU 单元测试

先运行单个文件，确认测试环境可用。`TORCH_DEVICE_BACKEND_AUTOLOAD=0` 在启动 Python 前设置，用于关闭 PyTorch 的设备后端自动加载。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -v -rs --tb=short \
  tests/unit_tests/config/test_config_loader.py -x
```

未安装可选包 `torchft` 时，pytest 不会收集 TorchFT 目录下的单测，跳过统计中也不会列出这些用例。要覆盖这组用例，按 [CI 单测脚本](../../.ci/unit_test.sh)安装 `torchft==0.2.0`，并确认同一环境已安装 `psutil`。

运行整个 CPU 单测目录。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -v -rs --tb=short \
  tests/unit_tests -x
```

`-x` 在首个失败后停止，`--tb=short` 缩短错误堆栈，`-rs` 显示跳过原因。定位具体用例时，先列出单个文件的测试节点，再用节点名运行。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest --collect-only -q \
  tests/unit_tests/config/test_config_loader.py

TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -v --tb=short \
  tests/unit_tests/config/test_config_loader.py::test_loader_converts_upstream_recipe_before_applying_launch_options
```

收集测试时同样会导入测试模块及其依赖。当前部分待迁移用例由 `conftest.py` 排除或跳过，结果需同时记录执行数、跳过原因和未收集范围。`tests/unit_tests/tooling/` 属于仓库工具自测，统计产品 UT 覆盖时单独列出。[单测目录与统计边界](unit-test-architecture.md) · [单测收集规则](../../tests/unit_tests/conftest.py)

## NPU 冒烟测试

在已加载 CANN 的环境中，确认当前进程能看到 NPU。多卡共享机器上，可通过 `ASCEND_RT_VISIBLE_DEVICES` 选择分配给本次测试的设备。

```bash
python - <<'PY'
import torch
import torch_npu

assert torch.npu.is_available(), "Ascend NPU is unavailable"
print("Visible NPUs", torch.npu.device_count())
PY
```

在具备对应设备和算子依赖的环境中运行冒烟目录，或将路径替换为本次修改涉及的测试文件。

```bash
python -m pytest -v -rs --tb=short tests/smoke_tests
```

部分测试只适用于特定设备。例如 Ascend 950 上的 MX 权重加载测试会自行生成权重样本，可单独运行。

```bash
python -m pytest -v -rs --tb=short \
  tests/smoke_tests/checkpoint/test_mx_loading.py
```

设备和依赖不满足时，测试可能显示 `SKIPPED`。运行结果应列出实际执行的设备用例。部分 smoke 文件未统一标记 `smoke`，按目录或文件路径选择测试可以覆盖这些文件。

本地遇到 Triton host stub 使用 C++17、PyTorch 头文件要求 C++20 的编译错误时，先检查编译器和 Triton-Ascend 配套。当前 CI 对 `test_mhc_triton.py` 和 Qwen merged GDN 用例设置了工具链相关的排除项；如本地采用相同排除范围，需在结果中记录未执行的用例。[CI 冒烟脚本](../../.ci/smoke_test.sh)

## NPU 训练集成测试

沿用上节的 CANN 环境，运行集成测试。每次运行使用新的空输出目录。runner 会创建不存在的目录，并拒绝非空目录。

```bash
python -m tests.integration_tests.run_tests ./test_reports/local-integration
```

通过 `python -m tests.integration_tests.run_tests --help` 查看用例选择和卡数等参数。用例的设备要求和所需资产见[集成测试指南](../../tests/integration_tests/README.md)。

## 判断结果与排查失败

- pytest 的退出码为 `0` 且目标用例显示 `PASSED`，表示这些用例通过。`SKIPPED` 和 `deselected` 分别记录为跳过和排除。
- 集成 runner 会输出每个用例的启动命令、rank 日志和耗时。检查目标用例确实执行、子进程退出码及 runner 退出码均为 `0`，并确认该用例的数值或续训断言通过。
- 集成产物保存在 `<输出目录>/<用例名>/test_run/`，包括配置指定的 TensorBoard 和 checkpoint。golden 比较与续训比较使用 TensorBoard 标量；数值不一致时保留双方版本、环境、原始日志和事件文件。[精度对齐指南](numerical_alignment.md)

| 现象 | 检查方向 |
| --- | --- |
| 收集阶段出现 `ImportError`、共享库错误或上游符号缺失 | 检查当前解释器、软件配套、`TORCHTITAN_DIR`、CANN 环境及测试依赖 |
| 临时脚本无法执行或出现 `AF_UNIX path too long` | 将 `TMPDIR` 设为可写、允许执行且路径较短的目录，再运行测试 |
| NPU 不可见或设备测试全部跳过 | 检查驱动、固件、CANN 环境、设备分配和跳过原因 |
| 输出目录非空 | 为本次运行指定新的目录，保留已有结果 |
| 用例被迁移门禁跳过，或设备数不足 | 核对 runner 输出、用例定义和所需 NPU 数量 |
| 训练报错或 DCP 运行时加载失败 | 从输出的完整启动命令和各 rank 日志定位运行时错误，按集成指南检查对应能力的限制 |
| golden loss 或续训指标不一致 | 对照固定配置和软件版本检查差异，按精度指南完成分析后再判断基线是否需要更新 |

CI 脚本中的预置路径、wheel 安装和排除项可作为环境对照。本文的本地流程使用上述直接入口；CI 专用配置见[单测脚本](../../.ci/unit_test.sh)、[共享环境脚本](../../.ci/common.sh)和[集成脚本](../../.ci/integration_test.sh)。
