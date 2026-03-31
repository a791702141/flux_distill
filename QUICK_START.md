# FLUX.2-Klein-4B 蒸馏快速参考

## 5 分钟上手

### 1. 配置

编辑 `config.py`，设置模型和数据路径：

```python
TEACHER_MODEL_DIR = "/dfs/data/model/FLUX.2-klein-4B"
DATASET_BASE_PATH = "./data/distill_dataset"
NUM_GPUS = 2
```

### 2. 一键运行

```bash
# 完整流程
python run_pipeline.py --stage all --yes

# 或分步执行
python 01_analyze_layers.py --skip_calibration  # 快速分析
python 02_create_student.py                        # 创建学生模型
python 03_train_distill.py --stage 2             # 核心蒸馏训练
python 04_inference.py --prompt "a beautiful cat" # 推理测试
```

## 命令速查表

| 任务 | 命令 |
|------|------|
| 层分析 | `python 01_analyze_layers.py` |
| 创建学生模型 | `python 02_create_student.py --config_name B` |
| 完整训练 | `python 03_train_distill.py --stage all` |
| Stage 2 训练 | `python 03_train_distill.py --stage 2` |
| 推理 | `python 04_inference.py --prompt "xxx"` |
| 批量推理 | `python 04_inference.py --prompts_file prompts.txt` |

## 关键路径

| 类型 | 路径 |
|------|------|
| 分析结果 | `output/layer_analysis/importance_report.json` |
| 学生模型 | `output/student_model/student.safetensors` |
| 训练检查点 | `output/distill_train/stage2/epoch-N.safetensors` |
| 推理输出 | `output/inference/output.png` |

## 三阶段训练流程

```
Stage 1: SFT Warmup
  └─ 学生学基础去噪
  └─ 5 epochs, lr=5e-5

Stage 2: Multi-level Distillation (核心)
  └─ 从教师模型学习
  └─ 5 epochs, lr=1e-5
  └─ 输出蒸馏 + 特征蒸馏

Stage 3: SFT Fine-tune
  └─ 最终打磨
  └─ 1 epoch, lr=1e-6
```

## 损失函数权重

| 阶段 | SFT | Output | Feature | 学习率 |
|------|-----|--------|---------|--------|
| 1 | 1.0 | 0.0 | 0.0 | 5e-5 |
| 2 | 0.5 | 1.0 | 0.5 | 1e-5 |
| 3 | 1.0 | 0.0 | 0.0 | 1e-6 |

## 常见问题速查

### 显存不足
- 减小 `GRADIENT_ACCUMULATION_STEPS`
- 启用 `USE_GRADIENT_CHECKPOINTING_OFFLOAD`

### 找不到模型
- 检查 `config.py` 中的路径
- 确认模型文件存在

### 训练中断
- 自动恢复: `python 03_train_distill.py --stage 2`

### 推理效果差
- 使用 Stage 2 或 Stage 3 的检查点
- 检查提示词质量
- 增加推理步数到 8

## 推荐配置

| 目标参数量 | Double | Single | Config Name |
|------------|--------|--------|-------------|
| ~2.5B | 5 | 10 | A |
| ~2.35B | 5 | 9 | B (推荐) |
| ~2.1B | 4 | 9 | C |

## 性能参考

| 模型 | 参数量 | 显存 (1024²) | 速度 |
|------|--------|--------------|------|
| 教师 (4B) | 4.0B | ~24GB | 1.0x |
| 学生 (2.5B) | 2.5B | ~16GB | 1.6x |
| 学生 (2.0B) | 2.0B | ~12GB | 2.0x |
