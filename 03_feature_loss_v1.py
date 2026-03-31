#!/usr/bin/env python
"""
V1: Feature-level enhanced distillation for 1.5B student.

Idea:
- Add stronger feature-level supervision in all stages.
- Increase alignment points in stage 2 for richer intermediate guidance.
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
    INFERENCE_TIMESTEP_PROB, SIGMA_NEIGHBORHOOD,
    DATASET_REPEAT, DATASET_NUM_WORKERS, FP8_TEACHER,
    get_tokenizer_path, build_model_paths_json, get_diffsynth_script_path,
    print_config,
)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STUDENT_PATH = os.path.join(THIS_DIR, "output", "student_model_1p5b", "student_1p5b.safetensors")
DEFAULT_STUDENT_CONFIG = os.path.join(THIS_DIR, "output", "student_model_1p5b", "student_1p5b_config.json")
DEFAULT_OUTPUT_DIR = os.path.join(THIS_DIR, "output", "distill_v1_feature")

V1_STAGES = {
    "stage1": {"name": "Feature Warmup", "lambda_sft": 1.0, "lambda_out": 0.2, "lambda_feat": 0.3, "lr": 3e-5, "epochs": 3},
    "stage2": {"name": "Feature-heavy Distill", "lambda_sft": 0.4, "lambda_out": 1.0, "lambda_feat": 0.9, "lr": 1e-5, "epochs": 5, "num_double_align": 3, "num_single_align": 5},
    "stage3": {"name": "Feature-preserving Finetune", "lambda_sft": 1.0, "lambda_out": 0.0, "lambda_feat": 0.2, "lr": 5e-6, "epochs": 1},
}


def optional_args():
    args = []
    if USE_GRADIENT_CHECKPOINTING:
        args.append("--use_gradient_checkpointing")
    if USE_GRADIENT_CHECKPOINTING_OFFLOAD:
        args.append("--use_gradient_checkpointing_offload")
    if FP8_TEACHER:
        args.extend(["--fp8_models", FP8_TEACHER])
    return args


def latest_ckpt(stage_dir):
    if not os.path.exists(stage_dir):
        return None
    cks = []
    for f in os.listdir(stage_dir):
        if f.endswith(".safetensors") and "epoch-" in f:
            try:
                ep = int(f.split("epoch-")[1].split(".")[0])
                cks.append((ep, os.path.join(stage_dir, f)))
            except Exception:
                pass
    return sorted(cks, reverse=True)[0][1] if cks else None


def run_stage(stage_key, cfg, student_path, student_config, output_dir):
    script_path = get_diffsynth_script_path("train_distill.py")
    cmd = [
        sys.executable, "-m", "accelerate.commands.launch",
        f"--num_processes={NUM_GPUS}", "--mixed_precision=bf16",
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
        "--student_config_path", student_config,
        "--lambda_sft", str(cfg["lambda_sft"]),
        "--lambda_out", str(cfg["lambda_out"]),
        "--lambda_feat", str(cfg["lambda_feat"]),
        "--learning_rate", str(cfg["lr"]),
        "--num_epochs", str(cfg["epochs"]),
        "--gradient_accumulation_steps", str(GRADIENT_ACCUMULATION_STEPS),
        "--trainable_models", "dit",
        "--find_unused_parameters",
        "--remove_prefix_in_ckpt", "pipe.dit.",
        "--output_path", output_dir,
        "--inference_timestep_prob", str(INFERENCE_TIMESTEP_PROB),
        "--sigma_neighborhood", str(SIGMA_NEIGHBORHOOD),
    ]
    if "num_double_align" in cfg:
        cmd.extend(["--num_double_align", str(cfg["num_double_align"])])
    if "num_single_align" in cfg:
        cmd.extend(["--num_single_align", str(cfg["num_single_align"])])
    cmd.extend(optional_args())
    print(f"\n[{stage_key}] {cfg['name']}")
    print(f"loss=(sft={cfg['lambda_sft']}, out={cfg['lambda_out']}, feat={cfg['lambda_feat']})")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="V1 feature-level enhanced distillation")
    parser.add_argument("--stage", required=True, choices=["1", "2", "3", "all"])
    parser.add_argument("--student_path", default=DEFAULT_STUDENT_PATH)
    parser.add_argument("--student_config", default=DEFAULT_STUDENT_CONFIG)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    print_config()
    stage_map = {"1": ["stage1"], "2": ["stage2"], "3": ["stage3"], "all": ["stage1", "stage2", "stage3"]}
    run_list = stage_map[args.stage]

    current_student = args.student_path
    for idx, stage_key in enumerate(run_list):
        if idx > 0:
            prev = latest_ckpt(os.path.join(args.output_dir, run_list[idx - 1]))
            if prev:
                current_student = prev
        run_stage(stage_key, V1_STAGES[stage_key], current_student, args.student_config, os.path.join(args.output_dir, stage_key))

    print(f"\nV1 completed. Output: {args.output_dir}")


if __name__ == "__main__":
    main()
