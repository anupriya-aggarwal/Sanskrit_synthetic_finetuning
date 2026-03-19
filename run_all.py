from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys

def run(cmd):
    print("RUN:", " ".join(cmd))
    subprocess.run(cmd, check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_jsonl", required=True)
    parser.add_argument("--eval_prompts", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--use_4bit", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    sft_train = os.path.join(args.output_dir, "sft_train.jsonl")
    train_dir = os.path.join(args.output_dir, "training")
    eval_dir = os.path.join(args.output_dir, "evaluation")

    run([sys.executable, "prepare_sft_data.py", "--input_jsonl", args.dataset_jsonl, "--output_jsonl", sft_train])

    finetune_cmd = [
        sys.executable, "finetune_qwen_lora.py",
        "--train_jsonl", sft_train,
        "--output_dir", train_dir,
        "--model_name", args.model_name,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--grad_accum", str(args.grad_accum),
        "--lr", str(args.lr),
        "--max_seq_len", str(args.max_seq_len),
    ]
    if args.use_4bit:
        finetune_cmd.append("--use_4bit")
    run(finetune_cmd)

    run([
        sys.executable, "evaluate_before_after.py",
        "--base_model", args.model_name,
        "--finetuned_model", train_dir,
        "--eval_prompts", args.eval_prompts,
        "--output_dir", eval_dir,
    ])

    with open(os.path.join(args.output_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_jsonl": args.dataset_jsonl,
                "eval_prompts": args.eval_prompts,
                "base_model": args.model_name,
                "finetuned_model_path": train_dir,
                "evaluation_dir": eval_dir,
                "training_dir": train_dir,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"End-to-end run complete. See {args.output_dir}")

if __name__ == "__main__":
    main()
