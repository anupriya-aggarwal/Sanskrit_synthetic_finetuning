from __future__ import annotations
import argparse
import json
import math
import os
from typing import Dict, List

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
)

def format_example(messages: List[Dict[str, str]], tokenizer) -> Dict[str, str]:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": text}

def tokenize_function(batch, tokenizer, max_seq_len: int):
    return tokenizer(batch["text"], truncation=True, max_length=max_seq_len, padding="max_length")

def read_log_history(trainer_state_path: str):
    with open(trainer_state_path, "r", encoding="utf-8") as f:
        state = json.load(f)
    return state.get("log_history", [])

def save_train_metrics(output_dir: str):
    state_path = os.path.join(output_dir, "trainer_state.json")
    metrics_path = os.path.join(output_dir, "train_metrics.json")
    if not os.path.exists(state_path):
        return
    log_history = read_log_history(state_path)
    summary = {"log_history": log_history}
    eval_rows = [r for r in log_history if "eval_loss" in r]
    if eval_rows:
        best = min(eval_rows, key=lambda x: x["eval_loss"])
        summary["best_eval"] = {
            "epoch": best.get("epoch"),
            "eval_loss": best.get("eval_loss"),
            "eval_perplexity": math.exp(best["eval_loss"]) if best["eval_loss"] < 20 else float("inf"),
        }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--val_split_ratio", type=float, default=0.1)
    parser.add_argument("--use_4bit", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if args.use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="auto",
        quantization_config=quant_config,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.use_cache = False

    dataset = load_dataset("json", data_files=args.train_jsonl, split="train")
    dataset = dataset.train_test_split(test_size=args.val_split_ratio, seed=42)

    train_ds = dataset["train"].map(lambda x: format_example(x["messages"], tokenizer))
    val_ds = dataset["test"].map(lambda x: format_example(x["messages"], tokenizer))
    train_ds = train_ds.map(lambda x: tokenize_function(x, tokenizer, args.max_seq_len), batched=True)
    val_ds = val_ds.map(lambda x: tokenize_function(x, tokenizer, args.max_seq_len), batched=True)

    keep_cols = ["input_ids", "attention_mask"]
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep_cols])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep_cols])

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to=[],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        bf16=False,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    with open(os.path.join(args.output_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "eval_loss": eval_metrics["eval_loss"],
                "eval_perplexity": math.exp(eval_metrics["eval_loss"]) if eval_metrics["eval_loss"] < 20 else float("inf"),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    save_train_metrics(args.output_dir)
    print(f"Saved model and metrics to {args.output_dir}")

if __name__ == "__main__":
    main()
