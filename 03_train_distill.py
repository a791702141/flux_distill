#!/usr/bin/env python
"""
步骤 3: 蒸馏训练

三阶段蒸馏训练：
- Stage 1: SFT warmup - 学生学习基础去噪
- Stage 2: Multi-level distill - 核心蒸馏阶段，从教师模型学习
- Stage 3: SFT fine-tune - 最终打磨

Usage:
    python 03_train_distill.py --stage all          # 运行全部阶段
    python 03_train_distill.py --stage 1            # 仅 Stage 1
    python 03_train_distill.py --stage 2            # 仅 Stage 2 (从 Stage 1 继续)
    python 03_train_distill.py --stage 3            # 仅 Stage 3 (从 Stage 2 继续)
    python 03_train_distill.py --stage 2 --resume   # 继续 Stage 2 训练
"""

import argparse
import os
import sys
import subprocess
import json

# 添加 DiffSynth-Studio 到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "DiffSynth-Studio-main"))

from config import (
    TEACHER_MODEL_DIR, DATASET_BASE_PATH, DATASET_METADATA_PATH,
    NUM_GPUS, GRADIENT_ACCUMULATION_STEPS, MAX_PIXELS,
    USE_GRADIENT_CHECKPOINTING, USE_GRADIENT_CHECKPOINTING_OFFLOAD,
    INFERENCE_TIMESTEP_PROB, SIGMA_NEIGHBORHOOD,
    DATASET_REPEAT, DATASET_NUM_WORKERS, FP8_TEACHER,
    TRAINING_STAGES, get_student_model_path, get_student_config_path,
    get_training_output_dir, get_tokenizer_path, build_model_paths_json, get_diffsynth_script_path,
    print_config
)


def build_optional_args():
    """构建可选参数"""
    opts = []
    
    if USE_GRADIENT_CHECKPOINTING:
        opts.append("--use_gradient_checkpointing")
    if USE_GRADIENT_CHECKPOINTING_OFFLOAD:
        opts.append("--use_gradient_checkpointing_offload")
    if FP8_TEACHER:
        opts.extend(["--fp8_models", FP8_TEACHER])
    
    return opts


def run_stage(stage_name, student_path, student_config_path, output_path, 
              prev_stage_path=None, resume=False):
    """运行单个训练阶段"""
    stage_config = TRAINING_STAGES[stage_name]
    
    print("\n" + "=" * 60)
    print(f"{stage_config['name']}")
    print(f"{stage_config['description']}")
    print("=" * 60)
    
    # 如果有上一阶段，使用上一阶段的输出
    if prev_stage_path and os.path.exists(prev_stage_path) and not resume:
        student_path = prev_stage_path
        print(f"使用上一阶段模型: {student_path}")
    
    script_path = get_diffsynth_script_path("train_distill.py")
    
    cmd = [
        sys.executable, "-m", "accelerate.commands.launch",
        f"--num_processes={NUM_GPUS}",
        "--mixed_precision=bf16",
        script_path,
        "--task", "distill",
        "--dataset_base_path", DATASET_BASE_PATH,
        "--dataset_metadata_path", DATASET_METADATA_PATH,
        "--max_pixels", str(MAX_PIXELS),
        "--dataset_repeat", str(DATASET_REPEAT),
        "--dataset_num_workers", str(DATASET_NUM_WORKERS),
        "--model_paths", build_model_paths_json(),
        "--tokenizer_path", get_tokenizer_path(),
        "--student_model_path", student_path,
        "--student_config_path", student_config_path,
        "--lambda_sft", str(stage_config["lambda_sft"]),
        "--lambda_out", str(stage_config["lambda_out"]),
        "--lambda_feat", str(stage_config["lambda_feat"]),
        "--learning_rate", str(stage_config["learning_rate"]),
        "--num_epochs", str(stage_config["num_epochs"]),
        "--gradient_accumulation_steps", str(GRADIENT_ACCUMULATION_STEPS),
        "--trainable_models", "dit",
        "--find_unused_parameters",
        "--remove_prefix_in_ckpt", "pipe.dit.",
        "--output_path", output_path,
        "--inference_timestep_prob", str(INFERENCE_TIMESTEP_PROB),
        "--sigma_neighborhood", str(SIGMA_NEIGHBORHOOD),
    ]
    
    # 添加 Stage 2 特有参数
    if stage_name == "stage2":
        cmd.extend([
            "--num_double_align", str(stage_config.get("num_double_align", 2)),
            "--num_single_align", str(stage_config.get("num_single_align", 3)),
        ])
    
    # 添加可选参数
    cmd.extend(build_optional_args())
    
    print(f"\n运行命令:")
    print(f"  {' '.join(cmd[:10])} ...")
    print(f"\n完整参数: {len(cmd)} 个")
    
    result = subprocess.run(cmd, check=True)
    
    print(f"✓ {stage_name} 完成!")
    print(f"  检查点: {output_path}")
    return output_path


def find_latest_checkpoint(stage_dir):
    """查找阶段目录中最新的检查点"""
    if not os.path.exists(stage_dir):
        return None
    
    checkpoints = []
    for f in os.listdir(stage_dir):
        if f.endswith(".safetensors") and "epoch" in f:
            try:
                epoch = int(f.split("epoch-")[1].split(".")[0])
                checkpoints.append((epoch, os.path.join(stage_dir, f)))
            except:
                pass
    
    if checkpoints:
        checkpoints.sort(reverse=True)
        return checkpoints[0][1]
    
    return None


def main():
    parser = argparse.ArgumentParser(description="FLUX.2-Klein 蒸馏训练")
    parser.add_argument("--stage", type=str, required=True,
                        choices=["1", "2", "3", "all"],
                        help="训练阶段: 1, 2, 3 或 all")
    parser.add_argument("--resume", action="store_true",
                        help="从上一个 epoch 继续训练")
    parser.add_argument("--student_path", type=str, default=None,
                        help="学生模型路径 (默认使用配置中的路径)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="输出目录")
    
    args = parser.parse_args()
    
    # 打印配置
    print_config()
    
    # 确定路径
    student_path = args.student_path or get_student_model_path()
    student_config_path = get_student_config_path()
    output_base = args.output_dir or get_training_output_dir()
    
    print(f"\n学生模型: {student_path}")
    print(f"学生配置: {student_config_path}")
    print(f"输出目录: {output_base}")
    
    # 检查文件是否存在
    if not os.path.exists(student_path):
        print(f"\n✗ 错误: 学生模型不存在: {student_path}")
        print("请先运行: python 02_create_student.py")
        sys.exit(1)
    
    # 执行训练
    try:
        stages_to_run = []
        if args.stage == "all":
            stages_to_run = ["stage1", "stage2", "stage3"]
        elif args.stage == "1":
            stages_to_run = ["stage1"]
        elif args.stage == "2":
            stages_to_run = ["stage2"]
        elif args.stage == "3":
            stages_to_run = ["stage3"]
        
        prev_checkpoint = None
        
        for i, stage_name in enumerate(stages_to_run):
            stage_output = os.path.join(output_base, stage_name)
            
            # 如果不是第一阶段，查找上一阶段的检查点
            if i > 0 and not args.resume:
                prev_stage = stages_to_run[i-1]
                prev_stage_dir = os.path.join(output_base, prev_stage)
                prev_checkpoint = find_latest_checkpoint(prev_stage_dir)
                if prev_checkpoint:
                    print(f"\n找到上一阶段检查点: {prev_checkpoint}")
            
            run_stage(
                stage_name=stage_name,
                student_path=student_path,
                student_config_path=student_config_path,
                output_path=stage_output,
                prev_stage_path=prev_checkpoint,
                resume=args.resume
            )
        
        # 完成
        print("\n" + "=" * 60)
        print("✓ 蒸馏训练完成!")
        print(f"输出目录: {output_base}")
        print("\n最终模型检查点:")
        for stage_name in stages_to_run:
            stage_dir = os.path.join(output_base, stage_name)
            checkpoint = find_latest_checkpoint(stage_dir)
            if checkpoint:
                print(f"  {stage_name}: {checkpoint}")
        print("\n下一步: 推理测试")
        print(f"  python 04_inference.py")
        print("=" * 60)
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ 训练失败: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
