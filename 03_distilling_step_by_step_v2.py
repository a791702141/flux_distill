#!/usr/bin/env python
"""
V2: Distilling Step by Step inspired strategy (Google paper style).

Adaptation for diffusion distillation:
- Step 1 (Hint): mostly feature-level mimicry.
- Step 2 (Response): output/logit-style mimicry dominates.
- Step 3 (Refine): supervised refinement.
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
DEFAULT_OUTPUT_DIR = os.path.join(THIS_DIR, "output", "distill_v2_step_by_step")

V2_PHASES = {
    "hint": {
        "lambda_sft": 0.2, "lambda_out": 0.2, "lambda_feat": 1.2,
        "lr": 2e-5, "epochs": 2, "num_double_align": 4, "num_single_align": 6,
        "inference_timestep_prob": 0.2, "sigma_neighborhood": 0.02,
    },
    "response": {
        "lambda_sft": 0.4, "lambda_out": 1.1, "lambda_feat": 0.5,
        "lr": 1e-5, "epochs": 5, "num_double_align": 3, "num_single_align": 5,
        "inference_timestep_prob": 0.6, "sigma_neighborhood": 0.03,
    },
    "refine": {
        "lambda_sft": 1.0, "lambda_out": 0.1, "lambda_feat": 0.1,
        "lr": 5e-6, "epochs": 1, "num_double_align": 2, "num_single_align": 3,
        "inference_timestep_prob": 0.7, "sigma_neighborhood": 0.03,
    },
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


def run_phase(name, cfg, student_path, student_config, output_dir):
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
        "--num_double_align", str(cfg["num_double_align"]),
        "--num_single_align", str(cfg["num_single_align"]),
        "--inference_timestep_prob", str(cfg["inference_timestep_prob"]),
        "--sigma_neighborhood", str(cfg["sigma_neighborhood"]),
    ]
    cmd.extend(optional_args())
    print(f"\n[{name}] loss=(sft={cfg['lambda_sft']}, out={cfg['lambda_out']}, feat={cfg['lambda_feat']})")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description="V2 Step-by-Step inspired distillation")
    parser.add_argument("--phase", required=True, choices=["hint", "response", "refine", "all"])
    parser.add_argument("--student_path", default=DEFAULT_STUDENT_PATH)
    parser.add_argument("--student_config", default=DEFAULT_STUDENT_CONFIG)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    print_config()
    plan = ["hint", "response", "refine"] if args.phase == "all" else [args.phase]
    current_student = args.student_path

    for idx, name in enumerate(plan):
        if idx > 0:
            prev = latest_ckpt(os.path.join(args.output_dir, plan[idx - 1]))
            if prev:
                current_student = prev
        run_phase(name, V2_PHASES[name], current_student, args.student_config, os.path.join(args.output_dir, name))

    print(f"\nV2 completed. Output: {args.output_dir}")


if __name__ == "__main__":
    main()
