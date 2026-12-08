# 激活卸载

在 Ascend NPU 的 eager 训练中，`--training.enable-activation-offload` 可以把逐层 checkpoint 保存的激活搬到 CPU。FullAC 每层选择一个边界输入，SelectiveAC 还可以卸载其策略保存的算子输出。两种模式共用 NovaSwap 的 pinned memory、D2H 流和 H2D 流。该功能默认关闭，要求 pipeline parallel degree 为 1。

## 启用方式

FullAC 使用 `activation-checkpoint:full` 和 `--training.enable-activation-offload`。已有的 SAC 策略使用 `activation-checkpoint:selective` 和相同的训练开关。SAC 卸载要求 PyTorch 的非重入 checkpoint 提供 `respect_saved_tensors_hooks` 参数。

在 DeepSeek-V4 Flash 的 BF16、普通 EP 路径上，下列命令使用 Ascend all-to-all dispatcher、普通 SwiGLU 和 `moe_gmm` 策略。运行前设置 `HF_ASSETS_PATH` 并准备 A3 配方要求的数据和 CANN 环境。对照实验使用同一条命令，移除 `--training.enable-activation-offload`。

```bash
export CLI_OVERRIDES="torchtitan_npu.override.common.rope.asc_complex torchtitan_npu.override.common.token_dispatcher.asc torchtitan_npu.override.common.activation_checkpoint.moe_gmm"
GBS=8 SEQ_LEN=1024 STEPS=100 bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a3.sh \
  --compile.no-enable --debug.seed 42 --debug.deterministic \
  --training.enable-activation-offload activation-checkpoint:selective
```

## SAC 保存什么

当前 `moe_gmm` 将 GMM13 定义为每层第一次和第二次 GMM，也就是 W1 和 W3。策略按 grouped matmul 的调用顺序保存前两次 GMM 的输出，因此卸载的是 W1、W3 输出，不保存 reroute 输入，也不保存 GMM3/W2 输出。反向重放时直接复用这两个输出，并按需重新计算 GMM3、SwiGLU 和 combine 相关中间结果。GMM 的梯度计算仍然执行。

该策略要求普通 EP 路径实际调用 `aten::_grouped_mm`，并要求保留默认的 `force_recompute_mm_shapes_by_fqns` 配置。其他 SAC 策略可以独立选择 SAVE 的算子，卸载调度器根据保存的 Tensor 工作。DeepEP、量化专家和使用其他激活算子的配方需要匹配各自的生产算子。

## 指定 MUST_SAVE 算子

启用 `activation-checkpoint:selective` 与 `--training.enable-activation-offload` 时，卸载调度器自动处理任意 `SelectiveAC.Config` 策略保存的激活。除默认 `SelectiveAC` 保存集合外，可通过以下方式指定 `MUST_SAVE` 算子：

- **命令行增删（BF16 与量化通用）**：导入 `torchtitan_npu.override.common.activation_checkpoint.update_save_ops`，在默认保存集合上按顺序应用 `+torch.ops.<ns>.<op>.<overload>`（加入 `MUST_SAVE`）或 `-torch.ops.<ns>.<op>.<overload>`（移除）。算子名必须精确到 overload（如 `.default`）；`edits` 支持逗号分隔字符串或 JSON 数组；通过 `CLI_OVERRIDES` 传入时 JSON 内不要包含空格，并保留原脚本所需的其他 override。该 override 与同 target 的 `activation_checkpoint.moe_gmm` 互斥。
- **按调用次序或条件自定义**：参考 `torchtitan_npu/override/common/activation_checkpoint.py` 中的 `MoEGmmSelectiveAC`，继承 `SelectiveAC`（`Config` 继承 `SelectiveAC.Config`），重写 `_contexts()` 与 `_wrap_block()` 动态返回 `CheckpointPolicy.MUST_SAVE`，并以 `@override(target=SelectiveAC.Config)` 注册。
- **量化训练分级开关**：仅在开启 `--extension.quantization.enable-quantized-training` 时生效，可通过 `--extension.quantization.save-block-ops-level`（`1` 为 MoE routing、`2` 追加 attention、`3` 追加 mHC，逐级累加）和 `--extension.quantization.enable-save-quant-codes`（`all_hif8` 下的 `npu.npu_grouped_matmul.default`）向默认保存集合追加 NPU 算子；BF16 路径使用前两种方式。

在 A5 脚本上通过 `update_save_ops` 增删算子的示例（需配合 `HF_ASSETS_PATH` 与 CANN 环境）：

```bash
export CLI_OVERRIDES="torchtitan_npu.override.common.rope.asc_partial torchtitan_npu.override.deepseek_v4.compressor.asc torchtitan_npu.override.common.swiglu_group.asc torchtitan_npu.override.common.swiglu_group.asc_shared_experts torchtitan_npu.override.common.token_dispatcher.asc_deepep torchtitan_npu.override.common.activation_checkpoint.update_save_ops={\"edits\":\"+torch.ops.cann_ops_transformer.sparse_flash_mla.default,-torch.ops.aten.bmm.default\"}"
bash examples/deepseek_v4/debug/deepseek_v4_flash_8p_cpt_4k_a5.sh \
  --compile.no-enable --training.enable-activation-offload
```

标记为 `MUST_SAVE` 的算子输出仍需满足位于 NPU、连续、覆盖完整 storage 且不小于 `--training.activation-offload-min-bytes`（默认 1 MiB）的条件，才会被卸载到 CPU。`GraphTrainer` 路径的 `memory_policy.py` 不作用于 eager 激活卸载。

## 传输顺序与内存

1. 前向进入 checkpoint 时收集边界输入。SAC 在层内执行 SAVE 算子时，通过相同的 pack hook 收集缓存。达到 `--training.activation-offload-min-bytes` 的候选才参与卸载，默认阈值为 1 MiB。
2. 层前向返回后，调度器为该层选取最大的安全边界候选，并将它和符合条件的 SAC 缓存依次提交到 D2H 流。SAC 模式使用独立的恢复目标，只丢弃缓存持有的设备引用。其他消费者持有同一 storage 时可以继续读取。
3. 反向第一次读取本组 token 时，先提交本组尚未预取的 H2D，再提交前一组的 H2D。每个 token 在消费时让计算流等待自己的复制事件。H2D 和计算能否充分重叠取决于传输量与层计算时间。
4. H2D 源缓冲在事件完成后归还给 pinned pool，恢复的 Tensor 交给 checkpoint 或 SAC 的消费者。未消费的注册在 microbatch 结束时清理。

当前传输适用于连续、覆盖完整 storage 的 NPU Tensor。块输入要求有梯度，SAC 缓存来自已 detach 的算子输出，可以无梯度。CPU 元数据、空 Tensor、部分 storage view、`conj`/`neg` 延迟视图和低于阈值的 Tensor 保留原保存方式。首个 microbatch 日志给出总 D2H、其中的 SAC D2H、H2D、预取次数和卸载字节数。

调度和精度回归可用 `python -m pytest tests/unit_tests/extensions/cpu_offload/test_activation_offload.py` 检查。
