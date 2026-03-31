#!/usr/bin/env python
"""
FLUX.2-Klein-4B 蒸馏完整流程控制脚本

一键运行完整的蒸馏流程: 分析 -> 创建学生模型 -> 训练 -> 推理

Usage:
    # 完整流程
    python run_pipeline.py --stage all
    
    # 仅分析
    python run_pipeline.py --stage analyze
    
    # 分析和创建学生模型
    python run_pipeline.py --stage create
    
    # 仅训练
    python run_pipeline.py --stage train --train_stage all
    
    # 仅推理
    python run_pipeline.py --stage inference --prompt "a beautiful cat"
    
    # 从已有检查点继续
    python run_pipeline.py --stage train --train_stage 2
"""

import argparse
import os
import sys
import subprocess

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(THIS_DIR), "DiffSynth-Studio-main"))

from config import print_config


def run_step(script_name, *args):
    """运行单个步骤脚本"""
    script_path = os.path.join(THIS_DIR, script_name)
    cmd = [sys.executable, script_path] + list(args)
    print(f"\n{'='*60}")
    print(f"运行: {script_name}")
    print(f"{'='*60}")
    print(f"命令: {' '.join(cmd)}")
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"✗ {script_name} 失败")
        sys.exit(1)
    print(f"✓ {script_name} 完成")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="FLUX.2-Klein-4B 蒸馏完整流程",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 1. 完整流程 (分析 -> 创建 -> 训练 -> 推理)
  python run_pipeline.py --stage all --prompt "a beautiful sunset"
  
  # 2. 仅层分析
  python run_pipeline.py --stage analyze
  
  # 3. 创建学生模型 (基于分析结果)
  python run_pipeline.py --stage create
  
  # 4. 完整训练 (3 个阶段)
  python run_pipeline.py --stage train --train_stage all
  
  # 5. 仅 Stage 2 (核心蒸馏)
  python run_pipeline.py --stage train --train_stage 2
  
  # 6. 推理测试
  python run_pipeline.py --stage inference --prompt "a cat sitting on a chair"
        """
    )
    
    parser.add_argument("--stage", type=str, required=True,
                        choices=["all", "analyze", "create", "train", "inference"],
                        help="执行的阶段")
    
    # 训练阶段选项
    parser.add_argument("--train_stage", type=str, default="all",
                        choices=["1", "2", "3", "all"],
                        help="训练阶段 (仅用于 --stage train)")
    
    # 推理选项
    parser.add_argument("--prompt", type=str, default="a beautiful sunset over mountains",
                        help="推理提示词")
    parser.add_argument("--student_model", type=str, default=None,
                        help="指定学生模型路径")
    
    # 分析和创建选项
    parser.add_argument("--skip_calibration", action="store_true",
                        help="跳过度分析的标定数据准备")
    parser.add_argument("--config_name", type=str, default="B",
                        help="学生模型配置名称 (A, B, C)")
    
    # 通用选项
    parser.add_argument("--yes", action="store_true",
                        help="跳过确认提示")
    
    args = parser.parse_args()
    
    # 打印配置
    print_config()
    
    # 确认提示
    if not args.yes and args.stage in ["all", "train"]:
        print("\n" + "="*60)
        print("确认执行?")
        print("="*60)
        if args.stage == "all":
            print("这将运行完整的蒸馏流程，可能需要数小时时间和大量显存。")
        elif args.stage == "train":
            print(f"这将运行训练阶段 {args.train_stage}，需要较长时间。")
        response = input("继续? [y/N]: ")
        if response.lower() != 'y':
            print("已取消")
            sys.exit(0)
    
    # 执行流程
    try:
        if args.stage == "all":
            # 完整流程
            run_step("01_analyze_layers.py", 
                     *(["--skip_calibration"] if args.skip_calibration else []))
            run_step("02_create_student.py", "--config_name", args.config_name)
            run_step("03_train_distill.py", "--stage", "all")
            run_step("04_inference.py", "--prompt", args.prompt)
            
            print("\n" + "="*60)
            print("✓ 完整流程执行完毕!")
            print("="*60)
            
        elif args.stage == "analyze":
            run_step("01_analyze_layers.py",
                     *(["--skip_calibration"] if args.skip_calibration else []))
            
        elif args.stage == "create":
            run_step("02_create_student.py", "--config_name", args.config_name)
            
        elif args.stage == "train":
            run_step("03_train_distill.py", "--stage", args.train_stage)
            
        elif args.stage == "inference":
            extra_args = ["--prompt", args.prompt]
            if args.student_model:
                extra_args.extend(["--student_model", args.student_model])
            run_step("04_inference.py", *extra_args)
        
        print("\n" + "="*60)
        print("✓ 流程执行完毕!")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\n\n用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()