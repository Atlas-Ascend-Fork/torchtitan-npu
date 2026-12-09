# CI 镜像 Dockerfile

本目录保存构建 CI 镜像所用 Dockerfile 的忠实副本。更新已发布镜像的记录时，从对应镜像的实际构建版本复制 Dockerfile，保留基础镜像、依赖版本、安装命令和执行顺序。每份文件独立保留完整构建步骤，即使多份文件中有相同命令，也应就地保留，不抽取为共享脚本。

新建或重建 CI 镜像时，直接以官方 `quay.io/ascend/cann` 镜像为基础，选择与 runner 的 CPU 架构和目标昇腾芯片匹配的版本，并在 Dockerfile 中安装作业所需的 CANN 包以及 TorchTitan 依赖。避免继承外部镜像。

[PR 流水线](../../.gitcode/workflows/PR-pipeline_torchtitan-npu.yml) 指定各作业的镜像标签。更新标签时，同步对应的 Dockerfile。

| Dockerfile | 使用该镜像的作业 |
| --- | --- |
| [amd64.Dockerfile](amd64.Dockerfile) | `JOB_CodeCheck` 的 [pre-commit 作业](../../.gitcode/workflows/codecheck_action.yml) 和 `JOB_UT_Test` 的 [CPU 单测作业](../../.gitcode/workflows/llt_action.yml) |
| [arm64.Dockerfile](arm64.Dockerfile) | PR 流水线中的 `PreSmoke_A3_part1` 和 `PreSmoke_A3_part2` |
| [amd64-a5.Dockerfile](amd64-a5.Dockerfile) | PR 流水线中的 `PreSmoke_A5` |

## 核对镜像与工作流的兼容性

更新 Dockerfile 或镜像标签时，从 PR 流水线的 `container.image` 和传给子工作流的镜像参数确认该镜像承担的全部作业，并同步上表。逐步核对这些作业的 `run` 命令、调用的脚本和 `uses` 引用，确保镜像提供它们在容器内使用的命令和运行时依赖。共享步骤按工作流引用的版本查阅源码，例如 [precommit](https://gitcode.com/cann/.gitcode/tree/master/actions/precommit) 和 [redis-cache](https://gitcode.com/cann/.gitcode/tree/master/actions/redis-cache)。

在与镜像架构匹配的本地机器上，用对应的 Dockerfile 构建镜像，将待测代码挂载到容器中。从仓库根目录按各作业的顺序设置环境变量，逐步运行工作流和共享步骤中由容器执行的命令。例如，验证 A5 镜像时，将 4 张 A5 设备提供给 x86_64 容器，按 `PreSmoke_A5` 设置 `PYTHONPATH`，再运行 `.ci/integration_test.sh --test_suite a5`。记录实际执行的命令和结果。因本地缺少设备、凭据或制品而无法执行的步骤，注明原因。
