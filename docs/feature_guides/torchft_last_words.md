# TorchFT 遗言保存

遗言机制在故障或提交拒绝后，让剩余健康 replica 停在完整更新边界，选出一个 replica 保存完整 checkpoint，减少训练进度损失。本功能只保存并结束本次训练，不启动、重新拉起或重新接入训练进程；writer 保存失败或超时后直接报失败，不切换备用 writer。

## 适用条件

- 使用仓库支持的 DeepSeek-V4 Flash TorchFT recipe，同步 FSDP + EP；不支持 TP、CP、PP、LocalSGD、DiLoCo。
- 至少两个完整 replica；一个 replica 的分片可以跨多台机器，rank 使用该 replica 的全局 rank。
- 开启 checkpoint 和每 replica 的 dataloader checkpoint，设置 `fault_tolerance.enable_elastic = False`，且 `min_replica_size == group_size`。关闭遗言后，原生 TorchFT elastic 功能不受本功能控制。
- 所有 replica 使用同一 checkpoint 根目录，要求 POSIX 文件系统正确支持原子替换和 fsync。部署方应预留完整 checkpoint 及全部游标副本所需空间，不依赖自动清理。
- 依赖见[安装说明](../user-guides/installation.md)和 [requirements.txt](../../requirements.txt)。service 仅使用 Python 标准库，训练仍需要匹配的 TorchTitan、TorchFT、PyTorch 和 NPU 软件栈。

## 启动方式

部署方为整个作业启动一个 Lighthouse 和一个独立遗言 service，再在每个节点启动普通 torchrun。每个训练 rank 启动一个心跳控制线程，上报本 rank 的状态并接收停止请求。遗言 service 检测 rank 失联和全局保存超时。每个 replica 的 rank 0 另用后台线程持久化游标并发布标记。

同一作业的遗言 service 和全部 worker 使用 RPC v6，部署时请一起升级并重新启动作业。恢复作业使用与保存时匹配的 0.4.0 模型配置与数据加载器。

以下命令从源码根目录执行，所有变量由部署方指定。`RUN_ID` 每次启动必须全新，所有 replica 共用；`SESSION_DIR` 必须是尚不存在的私有目录；`SHARDS_PER_REPLICA` 是一个 replica 跨全部节点的 rank 总数。

单机 service（单独终端）：

```bash
python torchtitan_npu/extensions/torchtitan/experiments/torchft/last_words/service.py \
  --bind="127.0.0.1:${SERVICE_PORT}" \
  --session-dir="${SESSION_DIR}" --run-id="${RUN_ID}" \
  --num-replicas="${NUM_REPLICAS}" --world-size="${SHARDS_PER_REPLICA}" \
  --heartbeat-seconds=60 --startup-seconds=900 --timeout-seconds=300
```

跨主机必须使用双向 TLS，证书 SAN 包含 `SERVICE_HOST`。使用以下 service 命令：

```bash
python torchtitan_npu/extensions/torchtitan/experiments/torchft/last_words/service.py \
  --bind="0.0.0.0:${SERVICE_PORT}" \
  --advertise-address="https://${SERVICE_HOST}:${SERVICE_PORT}" \
  --tls-cert="${SERVER_CERT}" --tls-key="${SERVER_KEY}" --tls-ca="${CLIENT_CA}" \
  --session-dir="${SESSION_DIR}" --run-id="${RUN_ID}" \
  --num-replicas="${NUM_REPLICAS}" --world-size="${SHARDS_PER_REPLICA}" \
  --heartbeat-seconds=60 --startup-seconds=900 --timeout-seconds=300
```

service 生成 `replica-0.json` 等私有凭据文件，只交给对应 replica 的节点，不应改写或放入公开日志。共享目录或受控文件分发均可。各节点设置 `LAST_WORDS_SESSION_FILE`；TLS worker 另设 `LAST_WORDS_SERVICE_CA_FILE`、`LAST_WORDS_SERVICE_CERT_FILE`、`LAST_WORDS_SERVICE_KEY_FILE`，不需要 SSH 隧道。

Lighthouse 由用户或外部平台独立启动，全部 replica 使用同一可达地址：

```bash
torchft_lighthouse --bind="${LIGHTHOUSE_BIND}:${LIGHTHOUSE_PORT}" --min_replicas="${NUM_REPLICAS}"
```

TorchTitan 0.4.0 通过 Python recipe 配置功能。以下示例使用仓库的八卡 Flash 调试配方，每个 replica 使用四张卡。将以下代码保存为所有节点都能导入的 `last_words_job_config.py`。使用其他拓扑时，在构造基础配方时设置实际 FSDP、EP 和 token 批量，并与 service 的副本数和分片数对齐。

```python
import os

from torchtitan_npu_recipes.tests.torchft.deepseek_v4 import deepseek_v4_flash_8p_torchft


def train():
    config = deepseek_v4_flash_8p_torchft()
    ft = config.fault_tolerance
    ft.enable_elastic = False
    ft.last_words.enable = True
    ft.last_words.run_id = os.environ["RUN_ID"]
    ft.last_words.resume_path = os.environ.get("LAST_WORDS_RESUME_PATH", "")
    config.checkpointer.last_save_model_only = False
    return config
```

同机多个 replica 需要分别分配 rendezvous 端口和 HCCL 端口。下例每个 replica 预留 16 个连续端口。请检查所选端口可用，同一 replica 的各节点使用相同的起始端口。

每个节点执行普通训练命令。`REPLICA_ID` 是 replica 编号；`NODE_RANK` 是 replica 内节点编号；`MASTER_ADDR` 指向该 replica 首节点，同机不同 replica 的端口不能冲突。`NNODES * NPUS_PER_NODE` 必须等于 `SHARDS_PER_REPLICA`。

```bash
export RUN_ID
export TORCHFT_REPLICA_ID="${REPLICA_ID}" TORCHFT_MIN_REPLICA_SIZE="${NUM_REPLICAS}"
export TORCHFT_LIGHTHOUSE="http://${LIGHTHOUSE_HOST}:${LIGHTHOUSE_PORT}"
export LAST_WORDS_SESSION_FILE="${SESSION_DIR}/replica-${REPLICA_ID}.json"
export ASCEND_RT_VISIBLE_DEVICES="${DEVICES}"
export HCCL_IF_BASE_PORT=$((61000 + 16 * REPLICA_ID))
torchrun --nnodes="${NNODES}" --node-rank="${NODE_RANK}" \
  --nproc-per-node="${NPUS_PER_NODE}" --master-addr="${MASTER_ADDR}" \
  --master-port="${MASTER_PORT}" --max-restarts=0 \
  -m torchtitan_npu.train \
  --module last_words_job_config --config train --output-dir "${DUMP_FOLDER}"
```

两机各 16 卡、每机一个 replica：`NUM_REPLICAS=2`、`NNODES=1`、`NODE_RANK=0`、`SHARDS_PER_REPLICA=16`。四机各 16 卡、每 replica 两机：`NUM_REPLICAS=2`、`NNODES=2`、各 replica 内 `NODE_RANK=0/1`、`SHARDS_PER_REPLICA=32`。EP、batch、网络接口等仍须匹配实际拓扑。

## 保存流程

数据读取错误会请求停训，只有正常耗尽才上报耗尽步数。每一步先为梯度累积取齐本 replica 的 microbatch，再由各 rank 确认输入是否完整，随后才归约 token 数。若副本内只有部分 rank 取齐，该步取消并请求保存。若整个副本耗尽，其 rank 0 通过现有心跳报告耗尽步数。其他副本已取齐该步时，service 请求停训并从完整更新边界保存；所有副本在同一步耗尽时正常收尾。标准 TorchTitan 0.4.0 数据加载器要求数据并行训练使用 `repeat=True`。

1. worker 上报训练阶段；异常、提交拒绝或心跳超时触发停止请求。部分更新、初始 healing 未完成等不安全 replica 不能保存。
2. 健康 replica 等待完整更新边界。优化器、pre/post-hook、调度器和设备同步全部完成后才记录完成版本；当前 TorchFT 遗言不支持 EMA 权重。replica 内各 rank 在 CPU 控制组上对停训请求投票。冻结后，每个 rank 根据 service 返回的分片状态核对所有 rank 的完成版本。
3. service 收集冻结状态和游标准备结果，在完整就绪候选中按完整更新计数、训练步、replica ID 选择唯一 writer，授权固定为 round 1。其他健康 replica 等待；故障 replica 不参与保存 collective，不拼接不同 replica 的模型分片。
4. writer 的 rank 0 先持久化本轮授权绑定，复制各 replica 的安全游标，并把准备结果广播给其他 writer rank。准备成功后，所有 writer rank 共同保存模型和训练状态；rank 0 同步文件与目录，发布 manifest 和 publication。各 writer rank 看到 publication 后向 service 确认；rank 0 从 service 快照确认全部 writer rank 已上报，再执行生产预检，检查模型、优化器、调度器、训练状态、RNG、游标 schema 和 DCP 分片范围。service 收到全 rank 确认及 rank 0 校验报告后才宣布成功，存活的健康 rank 等待该最终结果后结束本次训练。确认过程不再写入或轮询 `ack-<rank>.json`。
5. 授权前缺少分片的 replica 不能入选，其他就绪 replica 仍可获选。授权后若 writer 在 service 裁决前失联、未集齐发布确认、预检失败或超过保存期限，本轮失败。service 的裁决一旦发布就不能更改，迟到确认不会触发重新授权。收到成功裁决后，writer 的 rank 0 先持久化回执，所有 writer rank 再通过最终 barrier 并正常退出。写回执或 barrier 失败仍可能导致训练进程非零退出。远端进程收尾由用户或外部调度平台负责。

正常收尾需要全部副本完成刷盘并投票。若训练线程阻塞但心跳仍正常，已进入收尾等待的副本会在等待满 `timeout_seconds` 后由 rank 0 告警一次，并继续等待。请在外部调度器配置作业超时，给最大 checkpoint 留足写盘时间。故障保存期限仅从 service 检测到停训请求或故障时开始计算。

service 最多注册 64 个 replica，每个 replica 最多 64 个 rank。worker 的 `heartbeat_timeout_seconds` 和 `timeout_seconds` 分别与 service 的 `--heartbeat-seconds` 和 `--timeout-seconds` 对齐。`startup_seconds` 为尚未注册的 rank 留出初始化宽限；已有候选就绪时，service 最多等到故障发生后的一个心跳期限，再从就绪候选中选 writer。若仍有副本在准备且没有候选就绪，service 可继续等待，直至有候选就绪、所有副本失去资格或总保存期限到达。当仍有副本在准备时，若总保存期限不大于心跳期限，即使其他副本已就绪，也可能在选出 writer 前超时。设置总期限时应为 writer 选举后的写盘与预检留出时间。

每个 rank 的心跳线程报告 CPU 侧状态。service 检查心跳是否逾期，并从首次收到停训请求或检测到故障时开始计算保存期限。若 NPU 卡死但 CPU 仍发送心跳，或 service 本身失效，由外部调度平台处理作业收尾。

## 结果与检查点

service 私有目录保存 `grant.json` 和 `result.json`。结果 `success=true` 且 `replica_id` 非空表示紧急保存确认成功，`success=false` 表示失败。

达到训练步数或同步读完有限数据集时，各 rank 等待后台 checkpoint 写入结束。若已结束的异步写入仅因游标存储错误而失败，该 rank 上报停训，保留使用共同游标保存的机会；写入成功的 rank 报告准备退出。所有副本的全部 rank 都准备好后，service 通过心跳要求最终确认。每个 rank 再次检查本地停训请求，有请求就上报停训，否则投正常退出票。投票后，各 rank 继续等待统一裁决。若先收到停训请求，健康副本仍可参与遗言保存。收齐全部正常退出票后，service 统一放行，作业进入 `COMPLETED`，结果为 `success=true, round=0, replica_id=null`。

service 在返回裁决前同步结果文件和所在目录。若目录同步失败，即使 `result.json` 已经可见，也需等 service 重试成功再使用该文件。service 保留终态并继续运行，由外部停止；每次新作业启动新 service 和会话目录，不复用旧授权或 run ID。

```text
checkpoint/
  ft-replicat-<id>/<run_id>/step-<step>/  # 已发布游标及 RNG
  last_words/control/<run_id>/         # 可选的 worker 故障诊断，读写失败时记日志
  last_words/<run_id>/replica-<writer_id>/
    model/
    cursors/replica-<id>/
    coordinator-binding.json
    manifest.json
    publication.json
    service-result.json
```

游标沿用 TorchFT 每步异步上传，只在 future 成功并完成持久化后发布。已结束且仅包含存储错误的游标上传可以使用旧成功游标；未结束的 staging、通信错误、模型保存失败不能这样回退。只选当前启动分支及明确绑定的恢复 anchor；游标不能晚于模型，但允许落后，因此可能重读数据，不承诺逐样本恰好一次或恢复轨迹逐位一致。

不完整目录保留诊断价值，但不能凭 manifest 或 publication 可见认定 service 已确认成功。旧 checkpoint 中的 ack 文件不影响加载，也不作为加载条件。service 成功表示保存和预检已经完成，不保证所有进程都收到最终响应后外部平台才结束进程。分片范围预检识别缺失、截断和路径越界，不是内容 checksum。目录 fsync 失败后文件仍可能可见，不能据此声称断电持久性。

需要再训练时，外部先确认旧作业收尾，再独立启动新作业。保留现有 checkpoint 加载能力：可设置配方字段 `fault_tolerance.last_words.resume_path` 指定已核验候选，未指定时选择兼容已发布候选或周期 checkpoint。加载不创建新进程；正步数加载要求完整状态及恢复链，旧或 schema 不匹配工件拒绝加载。writer 的 rank 0 收到与本次授权匹配的成功裁决后，将其原子写入候选目录的 `service-result.json`，同步文件及目录后，与同一 writer 的其他 rank 在已有控制进程组汇合，再结束保存。心跳先收到成功裁决时，训练线程复用该结果，仍执行回执和汇合步骤。自动选择要求裁决与授权的 run ID、service 实例、round 和 writer 身份一致，并检查 publication 和 DCP。外部平台在正常收尾前应等待该文件可见。若 writer 在 service 成功后未能写回裁决，可以将该次 service 私有目录中已核实的成功 `result.json` 复制为候选的 `service-result.json`。

自动续训合并同一 replica 各 rank 枚举到的周期目录和遗言 manifest。发现与本作业配置匹配的正步数遗言或周期 checkpoint 后，会优先保留已提交的训练进度。若回执、模型分片或游标恢复链校验失败，会继续查找有效的正步数恢复点。例如，周期 `step-8` 的游标均不可用时，可以回退到有效的 `step-4`；若只剩 `step-0` 或没有可用恢复点，启动会报出失败候选的路径和原因。只有初态的新作业可以正常启动，也可以显式指定 `--resume-step 0` 加载初态。

恢复周期 checkpoint 时，同一副本先合并各 rank 列出的游标候选，再按恢复顺序逐个核对。若最新游标仅部分 rank 可见，但有各 rank 都能验证的较早游标，则保留原模型步数并加载该共同游标。核实原 service 成功后，缺回执的 v1 候选可通过配方字段 `fault_tolerance.last_words.resume_path` 显式加载；v2 候选必须先补齐匹配的成功回执。同一副本各 rank 对外部游标导入路径达成一致后，由 rank 0 复制。导入后的游标作为不可变 anchor，供后续周期 checkpoint 引用。

加载前，每个 replica 的 rank 0 通过遗言 service 核对所选恢复点。所有 replica 须一致选择初态、周期或遗言 checkpoint；周期候选还须选中同一组数据游标。请在各节点使用相同的共享目录路径。如果不同 replica 因目录可见性选中了不同候选，作业会在加载前报错。可在目录可见性恢复后重新启动，或为所有 replica 显式指定同一个已发布的遗言候选。

设置 `checkpointer.keep_latest_k` 后，周期保存仅清理比本次写入步数更早的目录。需要腾出保留名额时，各分片按续训规则从新到旧检查，保留最近一个可恢复的正步数 checkpoint。找不到这样的恢复点时跳过清理。受保护的恢复点、用户豁免的目录和回退后尚未重写的更高步数目录可能使实际数量超过配置值。设置为 0 时保留全部目录。

回退后再次写入已有的 `step-N` 目录时，先将旧 binding 原子替换为待发布标记并同步目录，再允许各 rank 写入模型。只有完整保存并发布新 binding 后，该步才能自动续训。若写入中断，或 binding 丢失但模型元数据仍包含遗言训练进度，自动选择会继续查找有效的正步数候选，仅剩初态时会报错。纯模型导出不提供完整续训状态。

自动查找遗言候选时，各 rank 都检查共享目录下的运行目录和副本目录，拒绝通过软链接跳转。需要从其他目录恢复时，请显式指定已核验的 `fault_tolerance.last_words.resume_path`。

周期绑定无法解析、配置或分词器摘要格式损坏时，自动续训继续查找有效正步数，只剩初态则报错。已发布遗言的 manifest 损坏或缺失时，加载器参考发布标记、回执和模型 DCP 中的步数，同样保护已提交进度。当配置或分词器摘要与本作业不同时，加载器会核对该 checkpoint 对应的游标标记。两处记录共同确认属于其他配置时才跳过；摘要仍是合法十六进制但与游标冲突时，按损坏候选回退。

训练最后一步默认只导出模型权重。设置 `config.checkpointer.last_save_model_only = False` 可完整加载最终训练状态。中途恢复后会继续执行原计划的剩余步数；若已达到原定步数，加载后训练即结束。`training.steps` 参与恢复签名，调大目标步数后追加训练不在此续训流程的支持范围内。

当前保存流程只支持固定成员。若历史 manifest 声明了额外的 TorchFT 进度，加载时还会核对对应的模型状态。

自动和显式加载都只接受遗言 manifest 版本 1 和 2。每个逻辑 replica 的游标必须对应自己的 `cursors/replica-<id>/`，各 shard 的 RNG 设备类型必须与本次训练一致。显式指定的候选校验失败时会报错，自动选择则继续检查其他候选。

恢复签名覆盖 `model`、`optim`、`training`、`dataloader`、`tokenizer`、`loss`、`parallelism`、`fault_tolerance.group_size`、`override` 和 `compile`。恢复后若尚未提交新更新就再次停训，沿用原游标和 RNG 所属的步数。0.3.0 的数据游标格式与 0.4.0 不同，跨版本迁移训练数据进度需要额外转换。

新保存的游标与 checkpoint 还记录分词器资产的 SHA-256。相同资产可以迁移目录，改变生效的词表、分词规则或配置会使对应候选失去恢复资格。旧 checkpoint 缺少该摘要时仍按原规则校验，部署方需确认分词器与保存时一致。从旧 checkpoint 续训后，新产物会记录本次使用的资产摘要。

空间清理由部署方负责。不要删除仍被 `last_words_binding.json` 引用的游标、anchor 或候选。本功能不再提供自动清理、迁移或容量准入脚本。

## 验证入口

CPU 单测覆盖正常训练收尾、唯一 writer 授权、遗言 checkpoint 成功保存与续训加载。跨主机 HCCL 和 NPU 训练需在相应硬件上验证。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest tests/unit_tests/extensions/torchtitan/experiments/torchft
```

四卡用例 `dsv4_torchft_last_words_emergency_save_2x2` 在安全边界注入进程退出，逐 rank 核验唯一 writer 完成最终 barrier，并等待其 torchrun 以退出码 0 结束。测试 runner 随后启动新作业，检查完整训练状态、各副本游标及 RNG 的恢复结果，并验证续训提交。续训期间每步保存，结束后检查保留第 5、6 步的周期 checkpoint。`dsv4_torchft_last_words_numerical_2x2` 从统一初态逐 microbatch 比较输入，并逐步比较未截断的 loss 和 grad norm。

未配置独立基线时，只比较当前代码关闭和开启遗言两组，并明确提示未验证历史基线。要做三组对照，精度用例通过 `LAST_WORDS_BASELINE_REPO` 指定本次修复前的基线源码（`71f3a5d47e0b004fc085a7ccb42d7479430f0e3e`）。支持该提交的干净 Git 工作树或完整源码归档；启动训练前会核验 `torchtitan_npu` 和 `torchtitan_npu_recipes` 下全部 Python 文件的路径和内容。
