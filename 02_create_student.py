#!/usr/bin/env python
"""
步骤 2: 创建学生模型

基于层分析结果，从教师模型(FLUX.2-Klein-4B)创建小型学生模型(~2.5B)。

Usage:
    python 02_create_student.py
    python 02_create_student.py --config_name B
    python 02_create_student.py --kept_double 0,1,2,3,4 --kept_single 0,2,5,7,10,12,15,17,19
"""

import argparse
import os
import sys
import subprocess

# 添加 DiffSynth-Studio 到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "DiffSynth-Studio-main"))

from config import (
    TEACHER_MODEL_DIR, get_student_model_path, get_student_config_path,
    get_analysis_output_dir, get_teacher_transformer_path, get_diffsynth_script_path,
    print_config
)


def create_student_model(output_path, config_path, analysis_report=None, 
                         config_name=None, kept_double=None, kept_single=None):
    """创建学生模型"""
    print("\n" + "=" * 60)
    print("创建学生模型")
    print("=" * 60)
    
    script_path = get_diffsynth_script_path("create_student_model.py")
    
    cmd = [
        sys.executable, script_path,
        "--teacher_model_path", get_teacher_transformer_path(),
        "--output_path", output_path
    ]
    
    # 使用手动指定的层索引 (优先级最高)
    if kept_double and kept_single:
        print(f"使用手动层选择:")
        print(f"  Double blocks: {kept_double}")
        print(f"  Single blocks: {kept_single}")
        cmd.extend(["--kept_double_indices", kept_double])
        cmd.extend(["--kept_single_indices", kept_single])
    
    # 使用分析报告
    elif analysis_report and os.path.exists(analysis_report):
        print(f"使用分析报告: {analysis_report}")
        cmd.extend(["--analysis_report", analysis_report])
        if config_name:
            print(f"配置名称: {config_name}")
            cmd.extend(["--config_name", config_name])
    
    # 使用默认配置
    else:
        print("使用默认配置: 5 double + 9 single (~2527M params)")
        print("建议先运行分析脚本以获得更好的配置")
    
    print(f"\n运行: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    
    print(f"✓ 学生模型已保存: {output_path}")
    print(f"✓ 配置文件: {config_path}")
    return output_path


def verify_student_model(model_path, device="cuda"):
    """验证学生模型"""
    print("\n" + "=" * 60)
    print("验证学生模型")
    print("=" * 60)
    
    script_path = get_diffsynth_script_path("verify_student.py")
    
    cmd = [
        sys.executable, script_path,
        "--student_model_path", model_path,
        "--device", device
    ]
    
    print(f"运行: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    
    print("✓ 学生模型验证通过")


def main():
    parser = argparse.ArgumentParser(description="创建 FLUX.2-Klein 学生模型")
    
    # 层选择方式 (三选一)
    parser.add_argument("--analysis_report", type=str, default=None,
                        help="层分析报告路径 (importance_report.json)")
    parser.add_argument("--config_name", type=str, default="B",
                        help="分析报告中的配置名称 (A, B, C 等)")
    parser.add_argument("--kept_double", type=str, default=None,
                        help="保留的 double block 索引，如 '0,1,2,3,4'")
    parser.add_argument("--kept_single", type=str, default=None,
                        help="保留的 single block 索引，如 '0,2,5,7,10,12,15,17,19'")
    
    # 输出选项
    parser.add_argument("--output_path", type=str, default=None,
                        help="学生模型输出路径")
    parser.add_argument("--skip_verify", action="store_true",
                        help="跳过验证")
    
    args = parser.parse_args()
    
    # 打印配置
    print_config()
    
    # 确定输出路径
    output_path = args.output_path or get_student_model_path()
    config_path = get_student_config_path()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 如果未指定分析报告，使用默认路径
    analysis_report = args.analysis_report
    if analysis_report is None:
        default_report = os.path.join(get_analysis_output_dir(), "importance_report.json")
        if os.path.exists(default_report):
            analysis_report = default_report
            print(f"\n使用默认分析报告: {analysis_report}")
    
    print(f"\n输出路径: {output_path}")
    
    # 执行创建流程
    try:
        # 创建学生模型
        create_student_model(
            output_path=output_path,
            config_path=config_path,
            analysis_report=analysis_report,
            config_name=args.config_name,
            kept_double=args.kept_double,
            kept_single=args.kept_single
        )
        
        # 验证模型
        if not args.skip_verify:
            verify_student_model(output_path)
        
        # 完成
        print("\n" + "=" * 60)
        print("✓ 学生模型创建完成!")
        print(f"模型: {output_path}")
        print(f"配置: {config_path}")
        print("\n下一步: 蒸馏训练")
        print(f"  python 03_train_distill.py --stage all")
        print("=" * 60)
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ 创建失败: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
