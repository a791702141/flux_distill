#!/usr/bin/env python
"""
创建约 1.5B 的 FLUX.2-Klein 学生模型。

默认使用平衡配置:
- double blocks: 3
- single blocks: 5
- 预估参数量: 1.545B

Usage:
    python 02_create_student_1.5B.py
    python 02_create_student_1.5B.py --skip_verify
    python 02_create_student_1.5B.py --kept_double 0,2,4 --kept_single 0,5,10,15,19
"""

import argparse
import os
import sys
import subprocess

# 添加 DiffSynth-Studio 到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "DiffSynth-Studio-main"))

from config import (
    get_teacher_transformer_path,
    get_diffsynth_script_path,
    print_config,
)


# 基于 analyze_layer_params.py 的统计常量
SHARED_PARAMS = 195_035_136
DOUBLE_BLOCK_PARAMS = 245_367_296
SINGLE_BLOCK_PARAMS = 122_683_648


def estimate_params(num_double: int, num_single: int) -> int:
    return SHARED_PARAMS + num_double * DOUBLE_BLOCK_PARAMS + num_single * SINGLE_BLOCK_PARAMS


def parse_indices(value: str):
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def create_student_model(output_path, kept_double, kept_single):
    script_path = get_diffsynth_script_path("create_student_model.py")
    cmd = [
        sys.executable, script_path,
        "--teacher_model_path", get_teacher_transformer_path(),
        "--output_path", output_path,
        "--kept_double_indices", ",".join(str(i) for i in kept_double),
        "--kept_single_indices", ",".join(str(i) for i in kept_single),
    ]

    print("\n运行命令:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def verify_student_model(model_path, device="cuda"):
    script_path = get_diffsynth_script_path("verify_student.py")
    cmd = [
        sys.executable, script_path,
        "--student_model_path", model_path,
        "--device", device
    ]
    print("\n验证学生模型:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="创建约 1.5B 的 FLUX.2-Klein 学生模型")
    parser.add_argument(
        "--output_path",
        type=str,
        default="./output/student_model_1p5b/student_1p5b.safetensors",
        help="学生模型输出路径",
    )
    parser.add_argument(
        "--kept_double",
        type=str,
        default="0,2,4",
        help="保留的 double block 索引，默认 0,2,4 (3 层)",
    )
    parser.add_argument(
        "--kept_single",
        type=str,
        default="0,5,10,15,19",
        help="保留的 single block 索引，默认 0,5,10,15,19 (5 层)",
    )
    parser.add_argument("--skip_verify", action="store_true", help="跳过验证")
    args = parser.parse_args()

    print_config()

    kept_double = parse_indices(args.kept_double)
    kept_single = parse_indices(args.kept_single)

    if not kept_double or not kept_single:
        raise ValueError("kept_double 和 kept_single 至少各保留 1 层。")

    est_params = estimate_params(len(kept_double), len(kept_single))

    print("\n" + "=" * 60)
    print("1.5B 学生模型结构")
    print("=" * 60)
    print(f"Double blocks ({len(kept_double)}): {kept_double}")
    print(f"Single blocks ({len(kept_single)}): {kept_single}")
    print(f"总层数: {len(kept_double) + len(kept_single)}")
    print(f"预估参数量: {est_params:,} ({est_params / 1e9:.3f}B)")
    print("=" * 60)

    output_path = args.output_path
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        create_student_model(output_path, kept_double, kept_single)

        if not args.skip_verify:
            verify_student_model(output_path)

        config_path = output_path.replace(".safetensors", "_config.json")
        print("\n" + "=" * 60)
        print("✓ 1.5B 学生模型创建完成")
        print(f"模型: {output_path}")
        print(f"配置: {config_path}")
        print("=" * 60)
    except subprocess.CalledProcessError as e:
        print(f"\n✗ 创建失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
