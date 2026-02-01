# LoRA 微调使用指南

本指南介绍如何使用项目中的 LoRA (Low-Rank Adaptation) 功能进行模型微调，以在有限资源下高效训练大型模型。

## 什么是 LoRA？

LoRA 是一种参数高效微调技术，通过以下方式工作：
- 为模型中的每个线性层添加低秩分解的 "旁路"
- 只训练这些低秩分解的参数，而冻结原始模型参数
- 大幅减少可训练参数数量，同时保持模型性能

## 安装要求

确保已安装以下依赖：
- PyTorch 1.11 或更高版本
- 项目的所有标准依赖（通过 `uv install` 安装）

## 使用方法

### 基本用法

要使用 LoRA 进行微调，只需在运行训练命令时添加 `--use_lora=True` 参数：

```bash
# 使用 LoRA 秩 8 和 alpha 16 进行微调
torchrun --standalone --nnodes=1 --nproc_per_node=1 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_lora_test --use_lora=True --lora_rank=8 --lora_alpha=16.0
```

### 结合 FSDP 使用

可以同时使用 LoRA 和 FSDP 进行分布式训练：

```bash
# 使用 2 个 GPU 进行 LoRA + FSDP 训练
torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_lora_fsdp_test --use_lora=True --distributed_strategy=fsdp
```

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use_lora` | bool | False | 是否启用 LoRA 训练 |
| `--lora_rank` | int | 8 | LoRA 秩，控制低秩分解的维度 |
| `--lora_alpha` | float | 16.0 | LoRA 缩放因子，影响 LoRA 更新的幅度 |
| `--lora_target_modules` | list[str] | ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"] | 要应用 LoRA 的模块列表 |

## 技术细节

### LoRA 实现

LoRA 功能在 `src/openpi/models_pytorch/lora_pytorch.py` 中实现，包括：

- **`LoRAConfig`**：配置 LoRA 的参数，如秩、缩放因子等
- **`LoRALinear`**：带有 LoRA 支持的线性层
- **辅助函数**：用于将普通模型转换为 LoRA 模型

### 模型修改

启用 LoRA 时，训练脚本会：

1. 创建标准模型
2. 为指定模块添加 LoRA 参数
3. 冻结原始模型参数
4. 只训练 LoRA 参数

### 内存和计算优势

- **内存使用**：LoRA 可以减少 90% 以上的可训练参数
- **训练速度**：由于参数减少，训练速度显著提升
- **性能保留**：在减少参数量的同时，保持模型性能

## 性能对比

| 训练方式 | 可训练参数 | 内存使用 | 训练速度 | 性能 |
|---------|-----------|---------|---------|------|
| 全参数微调 | 100% | 高 | 慢 | 高 |
| LoRA 微调 (rank=8) | ~0.1% | 低 | 快 | 接近全参数微调 |
| LoRA 微调 (rank=16) | ~0.4% | 中 | 中 | 接近全参数微调 |

## 常见问题

### 1. LoRA 秩如何选择？

- **小秩 (4-8)**：内存使用最低，训练最快，但可能性能稍差
- **中秩 (16-32)**：内存使用适中，训练速度较快，性能接近全参数微调
- **大秩 (64+)**：内存使用较高，训练速度较慢，但性能可能更好

### 2. 可以只对部分模块应用 LoRA 吗？

是的，通过 `--lora_target_modules` 参数指定要应用 LoRA 的模块。例如，只对注意力层应用 LoRA：

```bash
--lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
```

### 3. LoRA 检查点与普通检查点兼容吗？

是的，LoRA 检查点与普通检查点格式兼容。训练完成后，可以将 LoRA 参数合并到原始模型中，生成标准格式的检查点。

### 4. 可以使用 LoRA 进行推理吗？

是的，训练完成后，模型可以像普通模型一样用于推理，无需特殊处理。

## 示例：微调流程

1. **准备数据**：确保数据已按照项目要求格式化
2. **选择 LoRA 配置**：根据可用内存选择合适的 LoRA 秩
3. **运行训练**：使用 `--use_lora=True` 参数启动训练
4. **评估模型**：使用训练生成的检查点评估模型性能
5. **部署模型**：将训练好的模型部署到生产环境

## 最佳实践

- **小数据集**：使用较小的 LoRA 秩 (4-8)
- **较大数据集**：使用较大的 LoRA 秩 (16-32)
- **计算资源有限**：结合 FSDP 使用 LoRA
- **性能优先**：使用较大的 LoRA 秩并增加训练步数

通过 LoRA 微调，您可以在有限资源下高效训练大型模型，获得接近全参数微调的性能。