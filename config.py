"""
FLUX.2-Klein-4B 蒸馏训练配置文件
整合所有路径和参数配置
"""

import os

# =============================================================================
# 路径配置 - 请根据你的环境修改
# =============================================================================

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
DIFFSYNTH_ROOT = os.path.join(PROJECT_ROOT, "DiffSynth-Studio-main")
DISTILL_EXAMPLES_DIR = os.path.join(DIFFSYNTH_ROOT, "examples", "flux2", "distillation")

# 教师模型路径 (FLUX.2-Klein-4B 完整模型)
TEACHER_MODEL_DIR = "/dfs/data/model/FLUX.2-klein-4B"

# 数据集路径
DATASET_BASE_PATH = os.path.join(DISTILL_EXAMPLES_DIR, "data", "distill_dataset")
DATASET_METADATA_PATH = os.path.join(DATASET_BASE_PATH, "metadata.json")

# 标定数据路径 (用于层分析，可选)
CALIBRATION_DATA_DIR = os.path.join(DISTILL_EXAMPLES_DIR, "data", "calibration")

# 输出目录
OUTPUT_DIR = os.path.join(THIS_DIR, "output")

# =============================================================================
# 模型结构配置
# =============================================================================

# 学生模型目标参数量 (单位: Billion)
TARGET_PARAMS = 2.5
TARGET_TOLERANCE = 0.1

# 最大连续移除层数 (防止连续移除太多层)
MAX_CONSECUTIVE_REMOVED = 3

# 位置保护系数 (保护早期和晚期层)
POSITION_BONUS_SCALE = 0.15

# 分析权重配置
W_MSE = 0.5          # MSE 敏感度权重
W_REDUNDANCY = 0.3   # CKA 冗余权重
W_GRADIENT = 0.2     # 梯度重要性权重

# =============================================================================
# 训练配置
# =============================================================================

# GPU 配置
NUM_GPUS = 8
GRADIENT_ACCUMULATION_STEPS = 64  # 等效 batch size = NUM_GPUS * GRADIENT_ACCUMULATION_STEPS

# 图像分辨率
MAX_PIXELS = 1048576  # 1024 * 1024

# 内存优化
USE_GRADIENT_CHECKPOINTING = True
USE_GRADIENT_CHECKPOINTING_OFFLOAD = False

# 推理时序偏置采样
INFERENCE_TIMESTEP_PROB = 0.5
SIGMA_NEIGHBORHOOD = 0.03

# 数据加载
DATASET_REPEAT = 1
DATASET_NUM_WORKERS = 16
SKIP_CORRUPTED_IMAGES = True

# FP8 支持 (需要 H100/A100 等支持 FP8 的 GPU)
FP8_TEACHER = ""  # 设置为 teacher transformer 路径可节省显存，不需要则留空

# =============================================================================
# 三阶段训练配置
# =============================================================================

TRAINING_STAGES = {
    "stage1": {
        "name": "SFT Warmup",
        "lambda_sft": 1.0,
        "lambda_out": 0.0,
        "lambda_feat": 0.0,
        "learning_rate": 5e-5,
        "num_epochs": 5,
        "description": "学生学习基础去噪"
    },
    "stage2": {
        "name": "Multi-level Distillation",
        "lambda_sft": 0.5,
        "lambda_out": 1.0,
        "lambda_feat": 0.5,
        "learning_rate": 1e-5,
        "num_epochs": 50,
        "num_double_align": 2,
        "num_single_align": 3,
        "description": "核心蒸馏阶段，从教师模型学习"
    },
    "stage3": {
        "name": "SFT Fine-tune",
        "lambda_sft": 1.0,
        "lambda_out": 0.0,
        "lambda_feat": 0.0,
        "learning_rate": 1e-6,
        "num_epochs": 1,
        "description": "最终打磨"
    }
}

# =============================================================================
# 推理配置
# =============================================================================

INFERENCE_CONFIG = {
    "height": 1024,
    "width": 1024,
    "num_inference_steps": 4,  # 蒸馏模型推荐 4 步
    "cfg_scale": 1.0,
    "seed": 42
}

# =============================================================================
# 路径辅助函数
# =============================================================================

def get_analysis_output_dir():
    """获取层分析输出目录"""
    return os.path.join(OUTPUT_DIR, "layer_analysis")

def get_student_model_path():
    """获取学生模型路径"""
    return os.path.join(OUTPUT_DIR, "student_model", "student.safetensors")

def get_student_config_path():
    """获取学生模型配置文件路径"""
    return os.path.join(OUTPUT_DIR, "student_model", "student_config.json")

def get_training_output_dir(stage=None):
    """获取训练输出目录"""
    if stage:
        return os.path.join(OUTPUT_DIR, "distill_train", stage)
    return os.path.join(OUTPUT_DIR, "distill_train")

def get_inference_output_dir():
    """获取推理输出目录"""
    return os.path.join(OUTPUT_DIR, "inference")

def get_teacher_transformer_path():
    """获取教师模型 transformer 路径"""
    return os.path.join(TEACHER_MODEL_DIR, "transformer")

def get_diffsynth_script_path(script_name: str):
    """获取 DiffSynth distillation 子脚本绝对路径"""
    return os.path.join(DISTILL_EXAMPLES_DIR, script_name)

def get_tokenizer_path():
    """获取 tokenizer 路径"""
    return os.path.join(TEACHER_MODEL_DIR, "tokenizer")

def build_model_paths_json():
    """
    构建模型路径 JSON 字符串
    用于训练脚本的 --model_paths 参数
    """
    import json
    
    paths = []
    
    # text_encoder
    te_dir = os.path.join(TEACHER_MODEL_DIR, "text_encoder")
    if os.path.exists(te_dir):
        te_files = sorted([f for f in os.listdir(te_dir) if f.endswith(".safetensors")])
        if len(te_files) > 1:
            te_paths = [os.path.join(te_dir, f) for f in te_files]
            paths.append(te_paths)
        elif len(te_files) == 1:
            paths.append(os.path.join(te_dir, te_files[0]))
    
    # transformer
    transformer_dir = os.path.join(TEACHER_MODEL_DIR, "transformer")
    if os.path.exists(transformer_dir):
        transformer_files = sorted([f for f in os.listdir(transformer_dir) if f.endswith(".safetensors")])
        for f in transformer_files:
            paths.append(os.path.join(transformer_dir, f))
    
    # vae
    vae_path = os.path.join(TEACHER_MODEL_DIR, "vae", "diffusion_pytorch_model.safetensors")
    if os.path.exists(vae_path):
        paths.append(vae_path)
    
    return json.dumps(paths)

# =============================================================================
# 打印配置信息
# =============================================================================

def print_config():
    """打印当前配置"""
    print("=" * 60)
    print("FLUX.2-Klein-4B 蒸馏配置")
    print("=" * 60)
    print(f"教师模型: {TEACHER_MODEL_DIR}")
    print(f"数据集: {DATASET_BASE_PATH}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"目标参数量: {TARGET_PARAMS}B")
    print(f"GPU 数量: {NUM_GPUS}")
    print(f"等效 Batch Size: {NUM_GPUS * GRADIENT_ACCUMULATION_STEPS}")
    print("=" * 60)

if __name__ == "__main__":
    print_config()
