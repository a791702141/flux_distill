# FLUX.2-Klein-4B 模型蒸馏完整指南

本项目提供了一套完整的 FLUX.2-Klein-4B (4B) → ~2.5B 模型蒸馏流程，将复杂的脚本整合为根目录下的 4 个主要步骤脚本。

## 项目结构

```
FLUX_distill/
├── config.py                   # 统一配置文件
├── 01_analyze_layers.py        # 步骤1: 层重要性分析
├── 02_create_student.py        # 步骤2: 创建学生模型
├── 03_train_distill.py         # 步骤3: 蒸馏训练
├── 04_inference.py             # 步骤4: 推理测试
├── run_pipeline.py             # 主控脚本 (一键运行)
├── README_DISTILL.md           # 本文件
└── DiffSynth-Studio-main/      # 原始代码库
    └── examples/flux2/distillation/
```

## 快速开始

### 1. 环境配置

首先编辑 `config.py`，修改以下路径配置：

```python
# 教师模型路径 (FLUX.2-Klein-4B 完整模型)
TEACHER_MODEL_DIR = "/dfs/data/model/FLUX.2-klein-4B"

# 数据集路径
DATASET_BASE_PATH = "./data/distill_dataset"
DATASET_METADATA_PATH = "./data/distill_dataset/metadata.json"

# 标定数据路径 (用于层分析，可选)
CALIBRATION_DATA_DIR = "./data/calibration"

# 训练配置
NUM_GPUS = 2
GRADIENT_ACCUMULATION_STEPS = 64
```

### 2. 一键运行完整流程

```bash
# 运行完整流程 (分析 -> 创建 -> 训练 -> 推理)
python run_pipeline.py --stage all --prompt "a beautiful sunset" --yes
```

### 3. 分步执行

如果你想逐步执行，可以使用以下命令：

#### 步骤 1: 层重要性分析

```bash
# 使用真实标定数据进行分析
python 01_analyze_layers.py

# 或使用合成数据 (更快)
python 01_analyze_layers.py --skip_calibration
```

分析结果保存于 `output/layer_analysis/`：
- `param_stats.json` - 参数量统计
- `importance_report.json` - 层重要性报告

#### 步骤 2: 创建学生模型

```bash
# 基于分析结果创建 (推荐)
python 02_create_student.py --config_name B

# 或手动指定层索引
python 02_create_student.py \
    --kept_double 0,1,2,3,4 \
    --kept_single 0,2,5,7,10,12,15,17,19
```

学生模型保存于 `output/student_model/`：
- `student.safetensors` - 学生模型权重
- `student_config.json` - 模型配置

#### 步骤 3: 蒸馏训练

```bash
# 完整三阶段训练
python 03_train_distill.py --stage all

# 仅训练 Stage 2 (核心蒸馏阶段)
python 03_train_distill.py --stage 2

# 从 Stage 1 继续训练 Stage 2
python 03_train_distill.py --stage 2

# 继续训练 (断点续训)
python 03_train_distill.py --stage 2 --resume
```

训练检查点保存于 `output/distill_train/`：
- `stage1/epoch-N.safetensors` - Stage 1 检查点
- `stage2/epoch-N.safetensors` - Stage 2 检查点
- `stage3/epoch-N.safetensors` - Stage 3 检查点

#### 步骤 4: 推理测试

```bash
# 单张图像生成
python 04_inference.py --prompt "a cat sitting on a chair"

# 指定模型路径
python 04_inference.py \
    --student_model ./output/distill_train/stage2/epoch-1.safetensors \
    --prompt "a beautiful sunset"

# 批量推理
python 04_inference.py --prompts_file prompts.txt --output_dir ./batch_output

# 师生对比
python 04_inference.py --compare --prompt "a mountain landscape"
```

## 三阶段训练详解

### Stage 1: SFT Warmup (监督微调预热)

**目标**: 让学生模型学习基本的去噪能力

```python
lambda_sft = 1.0    # 监督损失权重
lambda_out = 0.0    # 输出蒸馏权重 (不使用)
lambda_feat = 0.0   # 特征蒸馏权重 (不使用)
learning_rate = 5e-5
num_epochs = 5
```

学生模型从 ground truth 学习基础的去噪过程。

### Stage 2: Multi-level Distillation (核心蒸馏)

**目标**: 从教师模型学习，保留关键知识

```python
lambda_sft = 0.5    # 监督损失权重
lambda_out = 1.0    # 输出蒸馏权重
lambda_feat = 0.5   # 特征蒸馏权重
learning_rate = 1e-5
num_epochs = 5
```

包含三个损失：
- **SFT Loss**: 学生输出与 ground truth 的差异
- **Output Distill**: 学生输出与教师输出的差异
- **Feature Distill**: 中间层特征的对齐

### Stage 3: SFT Fine-tune (最终微调)

**目标**: 最终打磨，提升细节质量

```python
lambda_sft = 1.0    # 仅使用监督损失
lambda_out = 0.0
lambda_feat = 0.0
learning_rate = 1e-6  # 更小的学习率
num_epochs = 1
```

## 高级配置

### 模型结构配置

在 `config.py` 中修改：

```python
# 学生模型目标参数量
TARGET_PARAMS = 2.5  # 约 25 亿参数

# 最大连续移除层数
MAX_CONSECUTIVE_REMOVED = 3

# 分析权重配置
W_MSE = 0.5          # MSE 敏感度权重
W_REDUNDANCY = 0.3   # CKA 冗余权重
W_GRADIENT = 0.2     # 梯度重要性权重
```

### 训练配置

```python
# GPU 配置
NUM_GPUS = 2
GRADIENT_ACCUMULATION_STEPS = 64
# 等效 batch size = NUM_GPUS * GRADIENT_ACCUMULATION_STEPS = 128

# 内存优化
USE_GRADIENT_CHECKPOINTING = True
USE_GRADIENT_CHECKPOINTING_OFFLOAD = False

# FP8 支持 (需要 H100/A100)
FP8_TEACHER = ""  # 设为教师 transformer 路径以节省显存
```

### 推理配置

```python
INFERENCE_CONFIG = {
    "height": 1024,
    "width": 1024,
    "num_inference_steps": 4,  # 蒸馏模型推荐 4 步
    "cfg_scale": 1.0,
    "seed": 42
}
```

## 层分析原理

### 分析方法

1. **参数统计 (Parameter Statistics)**
   - 分析各层的参数量
   - 计算移除某层后的参数变化

2. **敏感度分析 (Sensitivity Analysis)**
   - 使用 MSE 评估每层的重要性
   - 计算移除层后的输出变化

3. **冗余分析 (Redundancy Analysis)**
   - 使用 CKA (Centered Kernel Alignment)
   - 找出功能相似的层

4. **梯度分析 (Gradient Analysis)**
   - 计算各层梯度的范数
   - 评估层对损失的贡献

### 迭代剪枝策略

```
1. 计算所有层的重要性分数
2. 移除重要性最低的层
3. 重新计算剩余层的重要性
4. 重复直到达到目标参数量
```

## 常见问题

### Q: 如何确定最佳的学生模型配置?

运行层分析后，查看 `importance_report.json` 中的推荐配置：

```json
{
  "recommended_configs": {
    "A": {"double": 5, "single": 10, "params": "~2500M"},
    "B": {"double": 5, "single": 9, "params": "~2350M"},
    "C": {"double": 4, "single": 9, "params": "~2100M"}
  }
}
```

### Q: 显存不足怎么办?

1. 减少 `GRADIENT_ACCUMULATION_STEPS`
2. 启用 `USE_GRADIENT_CHECKPOINTING_OFFLOAD = True`
3. 减小 `MAX_PIXELS` (如 786432 = 768*1024)
4. 使用更小的目标参数量 (如 2.0B)

### Q: 训练中断如何继续?

```bash
# 自动查找最新检查点继续
python 03_train_distill.py --stage 2
```

### Q: 如何判断蒸馏效果?

1. **查看损失曲线**
   - SFT Loss 应逐渐下降
   - Output Distill Loss 应保持稳定
   - Feature Distill Loss 应逐渐下降

2. **生成测试图像**
   - 与教师模型对比
   - 检查细节保留程度
   - 评估推理速度提升

## 性能对比

| 模型 | 参数量 | 推理步数 | 1024² 显存 | 相对速度 |
|------|--------|----------|------------|----------|
| FLUX.2-Klein-4B (教师) | 4.0B | 4 | ~24GB | 1.0x |
| Student (~2.5B) | 2.5B | 4 | ~16GB | 1.6x |
| Student (~2.0B) | 2.0B | 4 | ~12GB | 2.0x |

## 引用

如果你使用了本项目，请引用：

```bibtex
@software{flux_klein_distill,
  title = {FLUX.2-Klein-4B Distillation},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/your/repo}
}
```

## 许可证

请遵循 FLUX.2 和 DiffSynth-Studio 的使用条款。

---

**提示**: 本整合脚本基于 DiffSynth-Studio 的原始蒸馏代码，简化了使用流程。如需更详细的控制，请直接使用 `DiffSynth-Studio-main/examples/flux2/distillation/` 下的原始脚本。
