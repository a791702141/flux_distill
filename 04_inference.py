#!/usr/bin/env python
"""
步骤 4: 推理测试

使用训练好的学生模型生成图像。

Usage:
    # 使用默认配置推理
    python 04_inference.py --prompt "a cat laying on the ground"
    
    # 指定模型路径
    python 04_inference.py \
        --student_model ./output/distill_train/stage2/epoch-1.safetensors \
        --prompt "a beautiful sunset"
    
    # 批量推理
    python 04_inference.py --prompts_file prompts.txt --output_dir ./batch_output
"""

import argparse
import os
import sys
import subprocess

# 添加 DiffSynth-Studio 到路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "DiffSynth-Studio-main"))

from config import (
    TEACHER_MODEL_DIR, INFERENCE_CONFIG,
    get_student_model_path, get_student_config_path,
    get_training_output_dir, get_inference_output_dir, get_diffsynth_script_path,
    print_config
)


def find_best_checkpoint():
    """自动查找最佳检查点"""
    # 按优先级: stage3 > stage2 > stage1 > 原始学生模型
    candidates = [
        ("stage3", os.path.join(get_training_output_dir("stage3"), "epoch-0.safetensors")),
        ("stage2", os.path.join(get_training_output_dir("stage2"), "epoch-4.safetensors")),
        ("stage2", os.path.join(get_training_output_dir("stage2"), "epoch-1.safetensors")),
        ("stage1", os.path.join(get_training_output_dir("stage1"), "epoch-4.safetensors")),
        ("original", get_student_model_path()),
    ]
    
    for name, path in candidates:
        if os.path.exists(path):
            print(f"自动选择 {name} 检查点: {path}")
            return path
    
    return None


def run_inference(student_model_path, student_config_path, teacher_model_path,
                    prompt, output_path, **kwargs):
    """运行推理"""
    print("\n" + "=" * 60)
    print("推理生成")
    print("=" * 60)
    
    script_path = get_diffsynth_script_path("inference_student.py")
    
    cmd = [
        sys.executable, script_path,
        "--student_model_path", student_model_path,
        "--student_config_path", student_config_path,
        "--teacher_model_path", teacher_model_path,
        "--prompt", prompt,
        "--output_image", output_path
    ]
    
    # 添加可选参数
    if "height" in kwargs:
        cmd.extend(["--height", str(kwargs["height"])])
    if "width" in kwargs:
        cmd.extend(["--width", str(kwargs["width"])])
    if "num_inference_steps" in kwargs:
        cmd.extend(["--num_inference_steps", str(kwargs["num_inference_steps"])])
    if "cfg_scale" in kwargs:
        cmd.extend(["--cfg_scale", str(kwargs["cfg_scale"])])
    if "seed" in kwargs:
        cmd.extend(["--seed", str(kwargs["seed"])])
    
    print(f"提示词: {prompt}")
    print(f"输出: {output_path}")
    print(f"\n运行: {' '.join(cmd[:8])} ...")
    
    result = subprocess.run(cmd, check=True)
    
    print(f"✓ 图像已生成: {output_path}")
    return output_path


def batch_inference(student_model_path, student_config_path, teacher_model_path,
                      prompts_file, output_dir, **kwargs):
    """批量推理"""
    print("\n" + "=" * 60)
    print(f"批量推理: {prompts_file}")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取提示词
    with open(prompts_file, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    
    print(f"共 {len(prompts)} 个提示词")
    
    results = []
    for i, prompt in enumerate(prompts, 1):
        print(f"\n[{i}/{len(prompts)}] {prompt[:50]}...")
        output_path = os.path.join(output_dir, f"batch_{i:03d}.png")
        
        try:
            run_inference(
                student_model_path, student_config_path, teacher_model_path,
                prompt, output_path, **kwargs
            )
            results.append((prompt, output_path, True))
        except Exception as e:
            print(f"✗ 生成失败: {e}")
            results.append((prompt, None, False))
    
    # 打印总结
    print("\n" + "=" * 60)
    print("批量推理完成")
    print("=" * 60)
    success = sum(1 for _, _, ok in results if ok)
    print(f"成功: {success}/{len(prompts)}")
    print(f"输出目录: {output_dir}")
    
    return results


def compare_with_teacher(student_model_path, student_config_path, prompt, output_dir):
    """与学生模型和教师模型对比"""
    print("\n" + "=" * 60)
    print("师生对比")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 学生模型生成
    student_output = os.path.join(output_dir, "student.png")
    run_inference(
        student_model_path, student_config_path, TEACHER_MODEL_DIR,
        prompt, student_output
    )
    
    # 使用测试脚本中的教师模型推理
    print("\n教师模型生成...")
    # 这里可以直接调用 test_flux_klein.py 中的函数，或者单独实现
    
    print(f"\n对比结果保存于: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="FLUX.2-Klein 学生模型推理")
    
    # 模型路径
    parser.add_argument("--student_model", type=str, default=None,
                        help="学生模型路径 (默认自动查找)")
    parser.add_argument("--student_config", type=str, default=None,
                        help="学生模型配置路径")
    parser.add_argument("--teacher_model", type=str, default=TEACHER_MODEL_DIR,
                        help="教师模型路径")
    
    # 推理参数
    parser.add_argument("--prompt", type=str, default=None,
                        help="生成提示词")
    parser.add_argument("--prompts_file", type=str, default=None,
                        help="批量提示词文件 (每行一个)")
    parser.add_argument("--output", type=str, default=None,
                        help="输出图像路径")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="批量输出目录")
    
    # 生成参数
    parser.add_argument("--height", type=int, default=INFERENCE_CONFIG["height"])
    parser.add_argument("--width", type=int, default=INFERENCE_CONFIG["width"])
    parser.add_argument("--steps", type=int, default=INFERENCE_CONFIG["num_inference_steps"])
    parser.add_argument("--cfg_scale", type=float, default=INFERENCE_CONFIG["cfg_scale"])
    parser.add_argument("--seed", type=int, default=INFERENCE_CONFIG["seed"])
    
    # 特殊模式
    parser.add_argument("--compare", action="store_true",
                        help="与学生模型和教师模型对比")
    
    args = parser.parse_args()
    
    # 检查参数
    if not args.prompt and not args.prompts_file:
        print("✗ 错误: 请提供 --prompt 或 --prompts_file")
        parser.print_help()
        sys.exit(1)
    
    # 打印配置
    print_config()
    
    # 确定模型路径
    student_model_path = args.student_model
    if student_model_path is None:
        student_model_path = find_best_checkpoint()
    
    if student_model_path is None or not os.path.exists(student_model_path):
        print(f"\n✗ 错误: 找不到学生模型")
        print("请指定 --student_model 或先完成训练")
        sys.exit(1)
    
    student_config_path = args.student_config or get_student_config_path()
    
    print(f"\n学生模型: {student_model_path}")
    print(f"学生配置: {student_config_path}")
    print(f"教师模型: {args.teacher_model}")
    
    # 推理参数
    inference_kwargs = {
        "height": args.height,
        "width": args.width,
        "num_inference_steps": args.steps,
        "cfg_scale": args.cfg_scale,
        "seed": args.seed
    }
    
    # 执行推理
    try:
        if args.compare:
            # 对比模式
            output_dir = args.output_dir or get_inference_output_dir()
            compare_with_teacher(
                student_model_path, student_config_path,
                args.prompt, output_dir
            )
        elif args.prompts_file:
            # 批量模式
            output_dir = args.output_dir or get_inference_output_dir()
            batch_inference(
                student_model_path, student_config_path, args.teacher_model,
                args.prompts_file, output_dir, **inference_kwargs
            )
        else:
            # 单张模式
            output_path = args.output or os.path.join(
                get_inference_output_dir(), "output.png"
            )
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            run_inference(
                student_model_path, student_config_path, args.teacher_model,
                args.prompt, output_path, **inference_kwargs
            )
            
            print("\n" + "=" * 60)
            print("✓ 推理完成!")
            print(f"图像: {output_path}")
            print("=" * 60)
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ 推理失败: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
