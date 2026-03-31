#!/usr/bin/env python
"""
步骤 1: 层重要性分析

分析 FLUX.2-Klein-4B 的各层重要性，为剪枝提供依据。
支持真实标定数据或合成数据。

Usage:
    python 01_analyze_layers.py
    python 01_analyze_layers.py --skip_calibration  # 跳过标定数据准备
"""

import argparse
import os
import sys
import json
import subprocess

# 添加 DiffSynth-Studio 到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "DiffSynth-Studio-main"))

from config import (
    TEACHER_MODEL_DIR, CALIBRATION_DATA_DIR, OUTPUT_DIR,
    TARGET_PARAMS, TARGET_TOLERANCE, MAX_CONSECUTIVE_REMOVED,
    POSITION_BONUS_SCALE, W_MSE, W_REDUNDANCY, W_GRADIENT,
    get_analysis_output_dir, get_teacher_transformer_path, get_diffsynth_script_path,
    print_config
)


def run_param_statistics(output_dir):
    """步骤 1: 参数量统计"""
    print("\n" + "=" * 60)
    print("步骤 1: 参数量统计分析")
    print("=" * 60)
    
    script_path = get_diffsynth_script_path("analyze_layer_params.py")
    output_path = os.path.join(output_dir, "param_stats.json")
    
    cmd = [
        sys.executable, script_path,
        "--target_params", str(TARGET_PARAMS),
        "--tolerance", str(TARGET_TOLERANCE),
        "--output_path", output_path
    ]
    
    print(f"运行: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    
    print(f"✓ 参数量统计已保存: {output_path}")
    return output_path


def prepare_calibration_data(output_dir):
    """步骤 1.5: 准备标定数据 (可选)"""
    if not CALIBRATION_DATA_DIR or not os.path.exists(CALIBRATION_DATA_DIR):
        print("\n" + "=" * 60)
        print("步骤 1.5: 跳过标定数据准备")
        print("原因: CALIBRATION_DATA_DIR 未设置或不存在")
        print("将使用合成随机数据进行分析")
        print("=" * 60)
        return None
    
    print("\n" + "=" * 60)
    print("步骤 1.5: 准备真实标定数据")
    print("=" * 60)
    
    script_path = get_diffsynth_script_path("prepare_calibration.py")
    output_path = os.path.join(output_dir, "calibration_data.pt")
    
    cmd = [
        sys.executable, script_path,
        "--model_dir", TEACHER_MODEL_DIR,
        "--data_source", CALIBRATION_DATA_DIR,
        "--output_path", output_path,
        "--num_images", "10",
        "--timesteps", "0.1,0.3,0.5,0.7,0.9",
        "--resolution", "1024x1024"
    ]
    
    print(f"运行: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    
    print(f"✓ 标定数据已保存: {output_path}")
    return output_path


def run_importance_analysis(output_dir, calibration_path=None):
    """步骤 2: 层重要性分析"""
    print("\n" + "=" * 60)
    print("步骤 2: 层重要性分析")
    print("=" * 60)
    
    script_path = get_diffsynth_script_path("analyze_layer_importance.py")
    output_path = os.path.join(output_dir, "importance_report.json")
    
    cmd = [
        sys.executable, script_path,
        "--model_path", get_teacher_transformer_path(),
        "--methods", "all",
        "--num_calibration", "4",
        "--max_consecutive_removed", str(MAX_CONSECUTIVE_REMOVED),
        "--position_bonus_scale", str(POSITION_BONUS_SCALE),
        "--w_mse", str(W_MSE),
        "--w_redundancy", str(W_REDUNDANCY),
        "--w_gradient", str(W_GRADIENT),
        "--target_params", str(TARGET_PARAMS),
        "--output_path", output_path
    ]
    
    if calibration_path and os.path.exists(calibration_path):
        cmd.extend(["--calibration_data", calibration_path])
    
    print(f"运行: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    
    print(f"✓ 重要性分析报告已保存: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="FLUX.2-Klein-4B 层重要性分析")
    parser.add_argument("--skip_calibration", action="store_true",
                        help="跳过标定数据准备，使用合成数据")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="输出目录")
    
    args = parser.parse_args()
    
    # 打印配置
    print_config()
    
    # 确定输出目录
    output_dir = args.output_dir or get_analysis_output_dir()
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n输出目录: {output_dir}")
    
    # 执行分析流程
    try:
        # 步骤 1: 参数量统计
        run_param_statistics(output_dir)
        
        # 步骤 1.5: 准备标定数据 (可选)
        calibration_path = None
        if not args.skip_calibration:
            calibration_path = prepare_calibration_data(output_dir)
        
        # 步骤 2: 重要性分析
        report_path = run_importance_analysis(output_dir, calibration_path)
        
        # 完成
        print("\n" + "=" * 60)
        print("✓ 层分析完成!")
        print(f"结果保存于: {output_dir}")
        print("\n下一步: 创建学生模型")
        print(f"  python 02_create_student.py")
        print("=" * 60)
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ 分析失败: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
