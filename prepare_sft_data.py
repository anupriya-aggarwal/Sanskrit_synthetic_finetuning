from __future__ import annotations
import argparse
import json
from typing import Dict

SYSTEM_PROMPT = (
    "You are a helpful multilingual assistant. "
    "When asked for Sanskrit, respond in grammatical Sanskrit in Devanagari script."
)

def sentence_to_record(sentence: str, idx: int) -> Dict:
    sentence = sentence.strip()
    return {
        "id": f"sanskrit_{idx:06d}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Write one grammatical Sanskrit sentence in Devanagari."},
            {"role": "assistant", "content": sentence},
        ],
    }

def convert_final_dataset(input_jsonl: str, output_jsonl: str) -> int:
    count = 0
    with open(input_jsonl, "r", encoding="utf-8") as fin, open(output_jsonl, "w", encoding="utf-8") as fout:
        for i, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sentence = obj.get("final_sentence", "").strip()
            if not sentence:
                continue
            fout.write(json.dumps(sentence_to_record(sentence, i), ensure_ascii=False) + "\\n")
            count += 1
    return count

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    args = parser.parse_args()
    count = convert_final_dataset(args.input_jsonl, args.output_jsonl)
    print(f"Wrote {count} SFT records to {args.output_jsonl}")

if __name__ == "__main__":
    main()
