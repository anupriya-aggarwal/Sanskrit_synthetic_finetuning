from __future__ import annotations
import argparse
import json
import os
from typing import Dict, List

import pandas as pd
from rouge_score import rouge_scorer
from sacrebleu import corpus_bleu
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

SYSTEM_PROMPT = "You are a helpful multilingual assistant. Respond in Sanskrit when asked for Sanskrit."

def load_prompts(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def load_model_and_tokenizer(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval()
    return model, tokenizer

def generate_one(model, tokenizer, prompt: str, max_new_tokens: int = 128) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

def run_inference(model_name_or_path: str, prompts_path: str, output_jsonl: str) -> List[Dict]:
    model, tokenizer = load_model_and_tokenizer(model_name_or_path)
    prompts = load_prompts(prompts_path)
    results = []
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for row in prompts:
            pred = generate_one(model, tokenizer, row["prompt"])
            rec = {"id": row["id"], "prompt": row["prompt"], "reference": row.get("reference", ""), "prediction": pred}
            results.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\\n")
    return results

def compute_metrics(records: List[Dict]) -> Dict:
    usable = [r for r in records if r.get("reference", "").strip()]
    if not usable:
        return {"num_scored_prompts": 0, "bleu": None, "avg_rouge1_f": None, "avg_rougeL_f": None}
    refs = [[r["reference"]] for r in usable]
    preds = [r["prediction"] for r in usable]
    bleu = corpus_bleu(preds, list(map(list, zip(*refs)))).score
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=False)
    rouge1_scores, rougeL_scores = [], []
    for r in usable:
        scores = scorer.score(r["reference"], r["prediction"])
        rouge1_scores.append(scores["rouge1"].fmeasure)
        rougeL_scores.append(scores["rougeL"].fmeasure)
    return {
        "num_scored_prompts": len(usable),
        "bleu": bleu,
        "avg_rouge1_f": sum(rouge1_scores) / len(rouge1_scores),
        "avg_rougeL_f": sum(rougeL_scores) / len(rougeL_scores),
    }

def save_comparison(before_records: List[Dict], after_records: List[Dict], output_csv: str) -> None:
    before_map = {r["id"]: r for r in before_records}
    after_map = {r["id"]: r for r in after_records}
    rows = []
    for k in before_map:
        rows.append({
            "id": k,
            "prompt": before_map[k]["prompt"],
            "reference": before_map[k].get("reference", ""),
            "before_output": before_map[k]["prediction"],
            "after_output": after_map[k]["prediction"],
        })
    pd.DataFrame(rows).to_csv(output_csv, index=False)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--finetuned_model", required=True)
    parser.add_argument("--eval_prompts", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    before_jsonl = os.path.join(args.output_dir, "before_outputs.jsonl")
    after_jsonl = os.path.join(args.output_dir, "after_outputs.jsonl")
    comparison_csv = os.path.join(args.output_dir, "comparison.csv")
    metrics_path = os.path.join(args.output_dir, "metrics_summary.json")

    before_records = run_inference(args.base_model, args.eval_prompts, before_jsonl)
    after_records = run_inference(args.finetuned_model, args.eval_prompts, after_jsonl)

    metrics = {
        "base_model": args.base_model,
        "finetuned_model": args.finetuned_model,
        "before_metrics": compute_metrics(before_records),
        "after_metrics": compute_metrics(after_records),
    }

    save_comparison(before_records, after_records, comparison_csv)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"Saved:\\n- {before_jsonl}\\n- {after_jsonl}\\n- {comparison_csv}\\n- {metrics_path}")

if __name__ == "__main__":
    main()
