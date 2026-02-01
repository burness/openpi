# PyTorch FSDP 训练指南

本指南介绍如何使用项目中的 FSDP (Fully Sharded Data Parallel) 功能进行大规模分布式训练，以在多 GPU 环境下高效训练大型模型。

## 什么是 FSDP？

FSDP 是 PyTorch 提供的完全分片数据并行技术，通过以下方式工作：
- 将模型参数、梯度和优化器状态分片到所有 GPU
- 每个 GPU 只存储模型的一部分，大幅减少内存使用
- 支持在多节点、多 GPU 环境下训练超大型模型

## 安装要求

确保已安装以下依赖：
- PyTorch 1.11 或更高版本
- CUDA 11.0 或更高版本（如果使用 GPU）
- 多个 GPU（建议 4 个或更多）
- 项目的所有标准依赖（通过 `uv install` 安装）

## 使用方法

### 单节点多 GPU 训练

在单个节点上使用多个 GPU 进行 FSDP 训练：

```bash
# 使用 2 个 GPU 进行 FSDP 训练
torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_test --distributed_strategy=fsdp


# 使用 4 个 GPU 进行 FSDP 训练
torchrun --standalone --nnodes=1 --nproc_per_node=4 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_test --distributed_strategy=fsdp


# 使用 8 个 GPU 进行 FSDP 训练
torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_test --distributed_strategy=fsdp
```

### 多节点训练

在多个节点上使用 FSDP 进行训练：

```bash
# 主节点（node_rank=0）
torchrun \
    --nnodes=2 --nproc_per_node=4 --node_rank=0 \
    --master_addr=<master_ip> --master_port=29500 \
    scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_multinode --distributed_strategy=fsdp


# 工作节点（node_rank=1）
torchrun \
    --nnodes=2 --nproc_per_node=4 --node_rank=1 \
    --master_addr=<master_ip> --master_port=29500 \
    scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_multinode --distributed_strategy=fsdp
```

### 结合 LoRA 使用 FSDP

可以同时使用 FSDP 和 LoRA 进行高效训练：

```bash
# 使用 4 个 GPU 进行 FSDP + LoRA 训练
torchrun --standalone --nnodes=1 --nproc_per_node=4 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_lora_test --distributed_strategy=fsdp --use_lora=True --lora_rank=8 --lora_alpha=16.0
```

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--distributed_strategy` | str | "ddp" | 分布式训练策略，"ddp" 或 "fsdp" |
| `--exp_name` | str | - | 实验名称，用于标识训练运行 |
| `--save_interval` | int | 1000 | 保存检查点的间隔步数 |

## 技术细节

### FSDP 实现

FSDP 功能在 `scripts/train_pytorch.py` 中实现，包括：

- **`setup_fsdp()`**：配置 FSDP 包装器
- **混合精度支持**：使用 float16 进行计算，float32 存储参数
- **自动包装**：自动检测和包装 Transformer 层
- **状态字典管理**：支持 FSDP 特有的状态字典保存和加载

### 模型分片

启用 FSDP 时，训练脚本会：

1. 初始化分布式训练环境
2. 将模型包装为 FSDP 模型
3. 将模型参数分片到所有 GPU
4. 使用分片参数进行训练
5. 在保存检查点时收集完整状态

### 内存和计算优势

- **内存使用**：FSDP 可以将每个 GPU 的内存使用减少到 1/N（N 为 GPU 数量）
- **扩展性**：支持在多节点、多 GPU 环境下训练超大型模型
- **通信优化**：使用高效的通信模式减少 GPU 间通信开销

## 性能对比

| 训练方式 | 内存使用 (8 GPU) | 训练速度 | 扩展性 |
|---------|----------------|---------|--------|
| 单 GPU | 100% | 基准 | N/A |
| DDP (8 GPU) | ~100% | ~7x | 良好 |
| FSDP (8 GPU) | ~12.5% | ~6x | 优秀 |

## 常见问题

### 1. FSDP 与 DDP 有什么区别？

- **DDP (DistributedDataParallel)**：每个 GPU 存储完整的模型副本，只分片数据
- **FSDP (FullyShardedDataParallel)**：每个 GPU 只存储模型的一部分，同时分片数据和模型参数

FSDP 在内存使用上更高效，适合训练超大型模型。

### 2. 什么时候应该使用 FSDP？

- 模型太大，无法在单个 GPU 上训练
- 有 4 个或更多 GPU 可用
- 需要训练超大型模型（如 7B+ 参数）
- 内存是主要瓶颈

### 3. FSDP 检查点与普通检查点兼容吗？

是的，FSDP 检查点与普通检查点格式兼容。训练脚本会自动处理 FSDP 状态字典的保存和加载。

### 4. 可以使用 FSDP 进行推理吗？

可以，但通常不推荐。推理时建议使用单 GPU 或 DDP，因为 FSDP 的通信开销会影响推理速度。

### 5. FSDP 支持梯度检查点吗？

是的，FSDP 完全支持梯度检查点。可以同时使用 FSDP 和梯度检查点来进一步减少内存使用。

## 性能优化建议

### 1. 内存优化

```bash
# 设置环境变量以优化内存分配
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,expandable_segments:True
```

### 2. 通信优化

- 使用高速网络（如 InfiniBand）进行多节点训练
- 设置合适的 `master_port` 避免端口冲突
- 使用 NCCL 后端（默认）以获得最佳性能

### 3. 混合精度训练

FSDP 默认使用混合精度训练：
- 参数：float32（保持精度）
- 梯度：float16（减少通信开销）
- 缓冲区：float32（保持精度）

### 4. 批次大小调整

使用 FSDP 时，全局批次大小会自动分配到所有 GPU：

```bash
# 全局批次大小 256，8 个 GPU，每个 GPU 批次大小 32
--batch_size 256
```

## 监控和调试

### 查看内存使用

训练脚本会定期记录内存使用情况：

```
Step 100 (after_backward): GPU memory - allocated: 12.34GB, reserved: 15.67GB, free: 3.33GB, peak_allocated: 14.56GB, peak_reserved: 16.78GB | DDP: rank=0, world_size=8
```

### 调试 FSDP 问题

```bash
# 启用分布式调试信息
export TORCH_DISTRIBUTED_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG_DETAIL=DEBUG
```

### 检查 GPU 使用情况

```bash
# 实时监控 GPU 使用情况
watch -n 1 nvidia-smi
```

## 示例：完整训练流程

1. **准备环境**：确保所有节点可以互相通信
2. **选择配置**：根据模型大小和 GPU 数量选择合适的批次大小
3. **启动训练**：使用 FSDP 启动训练
4. **监控进度**：检查日志和 GPU 使用情况
5. **评估模型**：使用训练生成的检查点评估模型性能
6. **部署模型**：将训练好的模型部署到生产环境

## 最佳实践

- **小模型（<1B 参数）**：使用 DDP 或单 GPU
- **中等模型（1B-7B 参数）**：使用 FSDP，4-8 个 GPU
- **大型模型（7B+ 参数）**：使用 FSDP，8+ 个 GPU，结合梯度检查点
- **超大型模型（30B+ 参数）**：使用 FSDP，多节点，结合 LoRA 和梯度检查点

通过 FSDP，您可以在有限资源下训练超大型模型，实现前所未有的模型规模。# PyTorch FSDP 训练指南

本指南介绍如何使用项目中的 FSDP (Fully Sharded Data Parallel) 功能进行大规模分布式训练，以在多 GPU 环境下高效训练大型模型。

## 什么是 FSDP？

FSDP 是 PyTorch 提供的完全分片数据并行技术，通过以下方式工作：
- 将模型参数、梯度和优化器状态分片到所有 GPU
- 每个 GPU 只存储模型的一部分，大幅减少内存使用
- 支持在多节点、多 GPU 环境下训练超大型模型

## 安装要求

确保已安装以下依赖：
- PyTorch 1.11 或更高版本
- CUDA 11.0 或更高版本（如果使用 GPU）
- 多个 GPU（建议 4 个或更多）
- 项目的所有标准依赖（通过 `uv install` 安装）

## 使用方法

### 单节点多 GPU 训练

在单个节点上使用多个 GPU 进行 FSDP 训练：

```bash
# 使用 2 个 GPU 进行 FSDP 训练
torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_test --distributed_strategy=fsdp


# 使用 4 个 GPU 进行 FSDP 训练
torchrun --standalone --nnodes=1 --nproc_per_node=4 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_test --distributed_strategy=fsdp


# 使用 8 个 GPU 进行 FSDP 训练
torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_test --distributed_strategy=fsdp
```

### 多节点训练

在多个节点上使用 FSDP 进行训练：

```bash
# 主节点（node_rank=0）
torchrun \
    --nnodes=2 --nproc_per_node=4 --node_rank=0 \
    --master_addr=<master_ip> --master_port=29500 \
    scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_multinode --distributed_strategy=fsdp


# 工作节点（node_rank=1）
torchrun \
    --nnodes=2 --nproc_per_node=4 --node_rank=1 \
    --master_addr=<master_ip> --master_port=29500 \
    scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_multinode --distributed_strategy=fsdp
```

### 结合 LoRA 使用 FSDP

可以同时使用 FSDP 和 LoRA 进行高效训练：

```bash
# 使用 4 个 GPU 进行 FSDP + LoRA 训练
torchrun --standalone --nnodes=1 --nproc_per_node=4 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_fsdp_lora_test --distributed_strategy=fsdp --use_lora=True --lora_rank=8 --lora_alpha=16.0
```

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--distributed_strategy` | str | "ddp" | 分布式训练策略，"ddp" 或 "fsdp" |
| `--exp_name` | str | - | 实验名称，用于标识训练运行 |
| `--save_interval` | int | 1000 | 保存检查点的间隔步数 |

## 技术细节

### FSDP 实现

FSDP 功能在 `scripts/train_pytorch.py` 中实现，包括：

- **`setup_fsdp()`**：配置 FSDP 包装器
- **混合精度支持**：使用 float16 进行计算，float32 存储参数
- **自动包装**：自动检测和包装 Transformer 层
- **状态字典管理**：支持 FSDP 特有的状态字典保存和加载

### 模型分片

启用 FSDP 时，训练脚本会：

1. 初始化分布式训练环境
2. 将模型包装为 FSDP 模型
3. 将模型参数分片到所有 GPU
4. 使用分片参数进行训练
5. 在保存检查点时收集完整状态

### 内存和计算优势

- **内存使用**：FSDP 可以将每个 GPU 的内存使用减少到 1/N（N 为 GPU 数量）
- **扩展性**：支持在多节点、多 GPU 环境下训练超大型模型
- **通信优化**：使用高效的通信模式减少 GPU 间通信开销

## 性能对比

| 训练方式 | 内存使用 (8 GPU) | 训练速度 | 扩展性 |
|---------|----------------|---------|--------|
| 单 GPU | 100% | 基准 | N/A |
| DDP (8 GPU) | ~100% | ~7x | 良好 |
| FSDP (8 GPU) | ~12.5% | ~6x | 优秀 |

## 常见问题

### 1. FSDP 与 DDP 有什么区别？

- **DDP (DistributedDataParallel)**：每个 GPU 存储完整的模型副本，只分片数据
- **FSDP (FullyShardedDataParallel)**：每个 GPU 只存储模型的一部分，同时分片数据和模型参数

FSDP 在内存使用上更高效，适合训练超大型模型。

### 2. 什么时候应该使用 FSDP？

- 模型太大，无法在单个 GPU 上训练
- 有 4 个或更多 GPU 可用
- 需要训练超大型模型（如 7B+ 参数）
- 内存是主要瓶颈

### 3. FSDP 检查点与普通检查点兼容吗？

是的，FSDP 检查点与普通检查点格式兼容。训练脚本会自动处理 FSDP 状态字典的保存和加载。

### 4. 可以使用 FSDP 进行推理吗？

可以，但通常不推荐。推理时建议使用单 GPU 或 DDP，因为 FSDP 的通信开销会影响推理速度。

### 5. FSDP 支持梯度检查点吗？

是的，FSDP 完全支持梯度检查点。可以同时使用 FSDP 和梯度检查点来进一步减少内存使用。

## 性能优化建议

### 1. 内存优化

```bash
# 设置环境变量以优化内存分配
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,expandable_segments:True
```

### 2. 通信优化

- 使用高速网络（如 InfiniBand）进行多节点训练
- 设置合适的 `master_port` 避免端口冲突
- 使用 NCCL 后端（默认）以获得最佳性能

### 3. 混合精度训练

FSDP 默认使用混合精度训练：
- 参数：float32（保持精度）
- 梯度：float16（减少通信开销）
- 缓冲区：float32（保持精度）

### 4. 批次大小调整

使用 FSDP 时，全局批次大小会自动分配到所有 GPU：

```bash
# 全局批次大小 256，8 个 GPU，每个 GPU 批次大小 32
--batch_size 256
```

## 监控和调试

### 查看内存使用

训练脚本会定期记录内存使用情况：

```
Step 100 (after_backward): GPU memory - allocated: 12.34GB, reserved: 15.67GB, free: 3.33GB, peak_allocated: 14.56GB, peak_reserved: 16.78GB | DDP: rank=0, world_size=8
```

### 调试 FSDP 问题

```bash
# 启用分布式调试信息
export TORCH_DISTRIBUTED_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG_DETAIL=DEBUG
```

### 检查 GPU 使用情况

```bash
# 实时监控 GPU 使用情况
watch -n 1 nvidia-smi
```

## 示例：完整训练流程

1. **准备环境**：确保所有节点可以互相通信
2. **选择配置**：根据模型大小和 GPU 数量选择合适的批次大小
3. **启动训练**：使用 FSDP 启动训练
4. **监控进度**：检查日志和 GPU 使用情况
5. **评估模型**：使用训练生成的检查点评估模型性能
6. **部署模型**：将训练好的模型部署到生产环境

## 最佳实践

- **小模型（<1B 参数）**：使用 DDP 或单 GPU
- **中等模型（1B-7B 参数）**：使用 FSDP，4-8 个 GPU
- **大型模型（7B+ 参数）**：使用 FSDP，8+ 个 GPU，结合梯度检查点
- **超大型模型（30B+ 参数）**：使用 FSDP，多节点，结合 LoRA 和梯度检查点

通过 FSDP，您可以在有限资源下训练超大型模型，实现前所未有的模型规模。