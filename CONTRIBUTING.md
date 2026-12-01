# 贡献指南

`torchtitan-npu` 是 `torchtitan` 的 Ascend NPU 适配插件，接受代码、测试、文档、问题反馈和实验结果等形式的贡献。与 NPU 无关的通用能力优先贡献到上游 `torchtitan`；社区协作与角色职责见[社区治理](docs/community/governance.md)。

## 开发准备

1. Fork 项目仓库，基于目标分支创建开发分支。
2. 阅读根目录 [AGENTS.md](AGENTS.md)、[完整开发指南](.agents/AGENTS.md) 和改动目录的 `AGENTS.md`，按[架构边界](docs/architecture.md) 确定代码归属。
3. 使用 Python 3.12，按[安装指南](docs/user-guides/installation.md) 准备目标分支配套的依赖。版本以 [requirements.txt](requirements.txt) 为准；更新上游版本时同步核对 patch 目标、接口和测试。
4. 安装开发依赖及提交检查：

   ```bash
   python -m pip install -r requirements-dev.txt
   python -m pre_commit install
   ```

开发依赖不包含完整训练软件栈。仅修改文档时可按 [Lint 指南](docs/developer_guides/lint_guide.md) 安装最小检查环境；NPU 功能验证另需配套的 CANN、`torch_npu`、设备和测试资产。

## 代码标准

- 修改插件时，先按[架构边界](docs/architecture.md#插件主体)确定实现目录和依赖方向。新增 override 的注册和配置示例见 [Override 扩展](torchtitan_npu/override/README.md#编写-override)。
- 代码复用、命名、参数和错误处理见[开发指南](.agents/AGENTS.md)。更新文档时按[文档规则](docs/AGENTS.md)选择维护位置。格式、类型和开源合规检查见 [Lint 指南](docs/developer_guides/lint_guide.md#检查范围)。

提交二进制文件仅限文档所需的配图。训练所需的数据集和 checkpoint 请在文档中说明获取方式。提交前按[自审清单](.agents/skills/submit-pr/references/review-checklist.md)排除生成日志和密钥。

## 测试与 CI

| 检查类型 | 适用改动 | 运行指南 |
| --- | --- | --- |
| Lint | 所有 PR | [格式与类型检查](docs/developer_guides/lint_guide.md) |
| CPU 单元测试 | Python 逻辑、配置或工具行为 | [运行单个用例或全量单测](docs/developer_guides/local_testing.md#cpu-单元测试) |
| NPU 冒烟测试 | 算子、注册、override 或 patch 的设备行为 | [运行设备冒烟用例](docs/developer_guides/local_testing.md#npu-冒烟测试) |
| NPU 训练集成测试 | 训练流程、分布式并行或 checkpoint 保存与恢复 | [本地训练用例](docs/developer_guides/local_testing.md#npu-训练集成测试) · [测试套件与设备要求](tests/integration_tests/README.md) |
| 数值与性能验证 | 涉及计算或执行方式的改动需检查数值；涉及吞吐、时延或显存的改动需比较性能 | [精度对齐](docs/developer_guides/numerical_alignment.md) · [性能分析](docs/developer_guides/metrics_and_debugging.md#profiling) |

在 GitCode PR 中评论 `/compile` 触发[PR 检查](.gitcode/workflows/PR-pipeline_torchtitan-npu.yml)。A3 集群训练检查见 GitHub 的[单机 8 卡](.github/workflows/a3_8p_lite_actions.yml)和[双机 16 卡](.github/workflows/a3_16p_lite_actions.yml)工作流。

## Pull Request

一个 PR 解决一个问题。在描述中交代问题出现的场景、原有行为和修改后的效果，让审阅者能据此验证改动。例如，修复断点续训时，可以写明从哪个训练步恢复、预期从哪一步继续，以及测试中观察到的结果。

公开 API 有变化时，同步更新使用文档。涉及模型或 checkpoint 格式的改动，还应说明能否加载已有权重或恢复已有 checkpoint。

- 标题使用 `[type] 描述`，例如 `[fix] 修复断点恢复时的步数计算`。按 [GitCode PR 模板](.gitcode/PULL_REQUEST_TEMPLATE/PULL_REQUEST_TEMPLATE.md)填写「描述」和「如何测试」，保留各节标题，只勾选适用的类型和已完成的检查项。跳过测试时说明原因。
- 代码增删合计以 1000 行为限，纯文档、生成数据和测试数据除外。超出时拆分 PR，或事先与审阅者商定范围。
- 涉及精度或性能时，在「精度和性能验证结果」中给出基线、运行环境、复现命令、指标和结果链接。需要精度验证但尚未完成时，提交草稿并注明「精度验证待补充」。无需验证时说明依据。
- 首次贡献按 GitCode PR 机器人的提示签署 CANN 贡献者许可协议（CLA）。

将 PR 描述保存为 `pr-body.md` 后，可在仓库根目录检查模板格式：

```bash
python .agents/skills/submit-pr/scripts/validate_pr_body.py --body pr-body.md
```

## 问题反馈与许可

问题或需求通过项目 Issue 模板反馈，提供软件版本、设备与并行配置、复现步骤、预期行为及脱敏日志。向 `torchtitan-npu` 贡献的代码遵循仓库根目录 [LICENSE](LICENSE) 中的许可协议。
