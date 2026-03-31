#!/usr/bin/env python
"""
步骤 3 (1.5B): 蒸馏训练

面向 1.5B 学生模型的三阶段蒸馏训练脚本：
- Stage 1: SFT warmup
- Stage 2: Multi-level distill
- Stage 3: SFT fine-tune

默认读取:
  ./output/student_model_1p5b/student_1p5b.safetensors
  ./output/student_model_1p5b/student_1p5b_config.json

Usage:
    python 03_train_distill_1.5B.py --stage 2
    python 03_train_distill_1.5B.py --stage all
"""

import argparse
import os
import sys
import subprocess

# 添加 DiffSynth-Studio 到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "DiffSynth-Studio-main"))

from config import (
    DATASET_BASE_PATH, DATASET_METADATA_PATH,
    NUM_GPUS, GRADIENT_ACCUMULATION_STEPS, MAX_PIXELS,
    USE_GRADIENT_CHECKPOINTING, USE_GRADIENT_CHECKPOINTING_OFFLOAD,
    INFERENCE_TIMESTEP_PROB, SIGMA_NEIGHBORHOOD,
    DATASET_REPEAT, DATASET_NUM_WORKERS, FP8_TEACHER,
    TRAINING_STAGES, get_tokenizer_path, build_model_paths_json,
    get_diffsynth_script_path, print_config
)


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STUDENT_PATH = os.path.join(THIS_DIR, "output", "student_model_1p5b", "student_1p5b.safetensors")
DEFAULT_STUDENT_CONFIG_PATH = os.path.join(THIS_DIR, "output", "student_model_1p5b", "student_1p5b_config.json")
DEFAULT_OUTPUT_BASE = os.path.join(THIS_DIR, "output", "distill_train_1p5b")


def build_optional_args():
    opts = []
    if USE_GRADIENT_CHECKPOINTING:
        opts.append("--use_gradient_checkpointing")
    if USE_GRADIENT_CHECKPOINTING_OFFLOAD:
        opts.append("--use_gradient_checkpointing_offload")
    if FP8_TEACHER:
        opts.extend(["--fp8_models", FP8_TEACHER])
    return opts


def run_stage(stage_name, student_path, student_config_path, output_path, prev_stage_path=None, resume=False):
    stage_config = TRAINING_STAGES[stage_name]

    print("\n" + "=" * 60)
    print(f"{stage_config['name']} (1.5B)")
    print(stage_config["description"])
    print("=" * 60)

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

    if stage_name == "stage2":
        cmd.extend([
            "--num_double_align", str(stage_config.get("num_double_align", 2)),
            "--num_single_align", str(stage_config.get("num_single_align", 3)),
        ])

    cmd.extend(build_optional_args())

    print("\n运行命令:")
    print(f"  {' '.join(cmd[:10])} ...")
    print(f"\n完整参数: {len(cmd)} 个")

    subprocess.run(cmd, check=True)
    print(f"✓ {stage_name} 完成")
    return output_path


def find_latest_checkpoint(stage_dir):
    if not os.path.exists(stage_dir):
        return None
    checkpoints = []
    for f in os.listdir(stage_dir):
        if f.endswith(".safetensors") and "epoch" in f:
            try:
                epoch = int(f.split("epoch-")[1].split(".")[0])
                checkpoints.append((epoch, os.path.join(stage_dir, f)))
            except Exception:
                pass
    if checkpoints:
        checkpoints.sort(reverse=True)
        return checkpoints[0][1]
    return None


def main():
    parser = argparse.ArgumentParser(description="FLUX.2-Klein 1.5B 学生模型蒸馏训练")
    parser.add_argument("--stage", type=str, required=True, choices=["1", "2", "3", "all"], help="训练阶段")
    parser.add_argument("--resume", action="store_true", help="从上一个 epoch 继续训练")
    parser.add_argument("--student_path", type=str, default=DEFAULT_STUDENT_PATH, help="学生模型路径")
    parser.add_argument("--student_config", type=str, default=DEFAULT_STUDENT_CONFIG_PATH, help="学生配置路径")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_BASE, help="训练输出目录")
    args = parser.parse_args()

    print_config()
    print("\n[1.5B 默认路径]")
    print(f"学生模型: {args.student_path}")
    print(f"学生配置: {args.student_config}")
    print(f"输出目录: {args.output_dir}")

    if not os.path.exists(args.student_path):
        print(f"\n✗ 错误: 学生模型不存在: {args.student_path}")
        print("请先运行: python 02_create_student_1.5B.py")
        sys.exit(1)
    if not os.path.exists(args.student_config):
        print(f"\n✗ 错误: 学生配置不存在: {args.student_config}")
        print("请先运行: python 02_create_student_1.5B.py")
        sys.exit(1)

    try:
        if args.stage == "all":
            stages_to_run = ["stage1", "stage2", "stage3"]
        else:
            stages_to_run = [f"stage{args.stage}"]

        prev_checkpoint = None
        for i, stage_name in enumerate(stages_to_run):
            stage_output = os.path.join(args.output_dir, stage_name)
            if i > 0 and not args.resume:
                prev_stage_dir = os.path.join(args.output_dir, stages_to_run[i - 1])
                prev_checkpoint = find_latest_checkpoint(prev_stage_dir)
                if prev_checkpoint:
                    print(f"\n找到上一阶段检查点: {prev_checkpoint}")

            run_stage(
                stage_name=stage_name,
                student_path=args.student_path,
                student_config_path=args.student_config,
                output_path=stage_output,
                prev_stage_path=prev_checkpoint,
                resume=args.resume,
            )

        print("\n" + "=" * 60)
        print("✓ 1.5B 蒸馏训练完成")
        print(f"输出目录: {args.output_dir}")
        for stage_name in stages_to_run:
            stage_dir = os.path.join(args.output_dir, stage_name)
            checkpoint = find_latest_checkpoint(stage_dir)
            if checkpoint:
                print(f"  {stage_name}: {checkpoint}")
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
