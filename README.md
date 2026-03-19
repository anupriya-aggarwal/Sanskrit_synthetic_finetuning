# Sanskrit Before/After Fine-Tuning Project (Qwen2.5)

This project evaluates the same open-source LLM before and after LoRA fine-tuning on a Sanskrit dataset.

## Model
Default base model:
- `Qwen/Qwen2.5-1.5B-Instruct`

## What it does
1. Converts your validated Sanskrit dataset into SFT chat format
2. Runs baseline inference on a fixed evaluation prompt set
3. Fine-tunes the model with LoRA
4. Runs inference again on the same prompts
5. Computes automatic metrics and writes everything to files

## Expected dataset
Input file:
- `final_dataset.jsonl`

Each line should contain at least:
```json
{"final_sentence": "बालकः पुस्तकं पठति।"}
```

## Evaluation prompts
Edit:
- `prompts/eval_prompts.jsonl`

Each line:
```json
{"id":"p1","prompt":"Translate to Sanskrit: The boy reads a book.","reference":"बालकः पुस्तकं पठति।"}
```

## Install
```bash
pip install -r requirements.txt
```

## Run end-to-end
```bash
python run_all.py \
  --dataset_jsonl final_dataset.jsonl \
  --eval_prompts prompts/eval_prompts.jsonl \
  --output_dir experiment_qwen \
  --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --epochs 3 \
  --batch_size 4 \
  --max_seq_len 256
```

## Main outputs
- `output_dir/evaluation/before_outputs.jsonl`
- `output_dir/evaluation/after_outputs.jsonl`
- `output_dir/evaluation/comparison.csv`
- `output_dir/evaluation/metrics_summary.json`
- `output_dir/training/train_metrics.json`
- `output_dir/training/trainer_state.json`
