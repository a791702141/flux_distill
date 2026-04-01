#!/usr/bin/env python
"""
V4: timestep-aware dynamic distillation schedule for 1.5B student.

目标:
- 近似实现 "per-timestep loss reweighting" 的效果（在不改底层 train_distill.py 的前提下）。
- 通过多子阶段 curriculum，在不同 timestep/sigma 区域采用不同损失配比。

说明:
- 由于当前 train_distill.py 的 loss 权重是全局常数，本脚本采用 phase-wise 动态策略逼近:
  1) broad_uniform: 近似全时域学习
  2) mid_focus: 中间噪声区重点蒸馏
  3) low_noise_focus: 低噪声/细节区重点蒸馏
  4) polish: 监督收敛打磨
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "DiffSynth-Studio-main"))

from config import (
    DATASET_BASE_PATH, DATASET_METADATA_PATH,
    NUM_GPUS, GRADIENT_ACCUMULATION_STEPS, MAX_PIXELS,
    USE_GRADIENT_CHECKPOINTING, USE_GRADIENT_CHECKPOINTING_OFFLOAD,
    DATASET_REPEAT, DATASET_NUM_WORKERS, FP8_TEACHER,
    get_tokenizer_path, build_model_paths_json, get_diffsynth_script_path,
    print_config,
)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STUDENT_PATH = os.path.join(THIS_DIR, "output", "student_model_1p5b", "student_1p5b.safetensors")
DEFAULT_STUDENT_CONFIG = os.path.join(THIS_DIR, "output", "student_model_1p5b", "student_1p5b_config.json")
DEFAULT_OUTPUT_DIR = os.path.join(THIS_DIR, "output", "distill_v4_timestep_dynamic")

# 每个 phase 的超参对应一种 timestep 区域偏置与 loss 强调
V4_PHASES = {
    "broad_uniform": {
        "lambda_sft": 0.9, "lambda_out": 0.4, "lambda_feat": 0.3,
        "lr": 2e-5, "epochs": 2,
        "num_double_align": 2, "num_single_align": 3,
        "inference_timestep_prob": 0.15, "sigma_neighborhood": 0.04,
        "desc": "全时域粗对齐，建立稳定基础",
    },
    "mid_focus": {
        "lambda_sft": 0.5, "lambda_out": 1.0, "lambda_feat": 0.7,
        "lr": 1e-5, "epochs": 3,
        "num_double_align": 3, "num_single_align": 5,
        "inference_timestep_prob": 0.55, "sigma_neighborhood": 0.03,
        "desc": "中噪声区间强化输出+特征蒸馏",
    },
    "low_noise_focus": {
        "lambda_sft": 0.8, "lambda_out": 0.9, "lambda_feat": 0.8,
        "lr": 7e-6, "epochs": 2,
        "num_double_align": 4, "num_single_align": 6,
        "inference_timestep_prob": 0.9, "sigma_neighborhood": 0.015,
        "desc": "低噪声细节区重点优化纹理与结构",
    },
    "polish": {
        "lambda_sft": 1.0, "lambda_out": 0.05, "lambda_feat": 0.1,
        "lr": 3e-6, "epochs": 1,
        "num_double_align": 2, "num_single_align": 3,
        "inference_timestep_prob": 0.9, "sigma_neighborhood": 0.015,
        "desc": "最终收敛与保真打磨",
    },
}


def build_optional_args():
    opts = []
    if USE_GRADIENT_CHECKPOINTING:
        opts.append("--use_gradient_checkpointing")
    if USE_GRADIENT_CHECKPOINTING_OFFLOAD:
        opts.append("--use_gradient_checkpointing_offload")
    if FP8_TEACHER:
        opts.extend(["--fp8_models", FP8_TEACHER])
    return opts


def find_latest_checkpoint(stage_dir):
    if not os.path.exists(stage_dir):
        return None
    checkpoints = []
    for f in os.listdir(stage_dir):
        if f.endswith(".safetensors") and "epoch-" in f:
            try:
                epoch = int(f.split("epoch-")[1].split(".")[0])
                checkpoints.append((epoch, os.path.join(stage_dir, f)))
            except Exception:
                pass
    return sorted(checkpoints, reverse=True)[0][1] if checkpoints else None


def run_phase(name, cfg, student_path, student_config_path, output_path):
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
        "--lambda_sft", str(cfg["lambda_sft"]),
        "--lambda_out", str(cfg["lambda_out"]),
        "--lambda_feat", str(cfg["lambda_feat"]),
        "--learning_rate", str(cfg["lr"]),
        "--num_epochs", str(cfg["epochs"]),
        "--gradient_accumulation_steps", str(GRADIENT_ACCUMULATION_STEPS),
        "--trainable_models", "dit",
        "--find_unused_parameters",
        "--remove_prefix_in_ckpt", "pipe.dit.",
        "--output_path", output_path,
        "--num_double_align", str(cfg["num_double_align"]),
        "--num_single_align", str(cfg["num_single_align"]),
        "--inference_timestep_prob", str(cfg["inference_timestep_prob"]),
        "--sigma_neighborhood", str(cfg["sigma_neighborhood"]),
    ]
    cmd.extend(build_optional_args())

    print("\n" + "=" * 70)
    print(f"[V4::{name}] {cfg['desc']}")
    print(
        f"loss=(sft={cfg['lambda_sft']}, out={cfg['lambda_out']}, feat={cfg['lambda_feat']}), "
        f"timestep_bias=(prob={cfg['inference_timestep_prob']}, sigma_std={cfg['sigma_neighborhood']})"
    )
    print("=" * 70)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="V4 timestep-aware dynamic distillation")
    parser.add_argument(
        "--stage",
        default=None,
        choices=["1", "2", "3", "4", "all"],
        help="兼容旧接口: 1=broad_uniform, 2=mid_focus, 3=low_noise_focus, 4=polish, all=全流程",
    )
    parser.add_argument(
        "--phase",
        default=None,
        choices=["broad_uniform", "mid_focus", "low_noise_focus", "polish", "all"],
        help="运行单阶段或全流程（新接口）",
    )
    parser.add_argument("--student_path", default=DEFAULT_STUDENT_PATH, help="初始学生模型路径")
    parser.add_argument("--student_config", default=DEFAULT_STUDENT_CONFIG, help="学生配置路径")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, help="输出目录")
    args = parser.parse_args()

    print_config()
    if not os.path.exists(args.student_path):
        print(f"\n✗ 学生模型不存在: {args.student_path}")
        print("请先运行: python 02_create_student_1.5B.py")
        sys.exit(1)
    if not os.path.exists(args.student_config):
        print(f"\n✗ 学生配置不存在: {args.student_config}")
        print("请先运行: python 02_create_student_1.5B.py")
        sys.exit(1)

    if args.stage is None and args.phase is None:
        parser.error("请提供 --stage 或 --phase")

    stage_map = {
        "1": "broad_uniform",
        "2": "mid_focus",
        "3": "low_noise_focus",
        "4": "polish",
        "all": "all",
    }
    selected = args.phase if args.phase is not None else stage_map[args.stage]
    plan = ["broad_uniform", "mid_focus", "low_noise_focus", "polish"] if selected == "all" else [selected]
    current_student = args.student_path

    for i, name in enumerate(plan):
        if i > 0:
            prev_dir = os.path.join(args.output_dir, plan[i - 1])
            prev_ckpt = find_latest_checkpoint(prev_dir)
            if prev_ckpt:
                current_student = prev_ckpt
                print(f"\n使用上一阶段检查点: {current_student}")
        run_phase(
            name=name,
            cfg=V4_PHASES[name],
            student_path=current_student,
            student_config_path=args.student_config,
            output_path=os.path.join(args.output_dir, name),
        )

    print("\n" + "=" * 60)
    print("✓ V4 训练流程完成")
    print(f"输出目录: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
