
import json
from pathlib import Path

DATA_DIR = Path("data")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def prepare_file(filename):
    source = DATA_DIR / filename
    destination = OUTPUT_DIR / filename

    count = 0

    with source.open("r", encoding="utf-8") as f_in, \
         destination.open("w", encoding="utf-8") as f_out:

        for line in f_in:
            example = json.loads(line)

            # Convertir l'instruction, l'entrée et la sortie
            # au format conversationnel Qwen.
            messages = [
                {
                    "role": "system",
                    "content": example["instruction"]
                },
                {
                    "role": "user",
                    "content": example["input"]
                },
                {
                    "role": "assistant",
                    "content": example["output"]
                }
            ]

            f_out.write(json.dumps(
                {"messages": messages},
                ensure_ascii=False
            ) + "\n")

            count += 1

    print(f"{filename}: {count} exemples préparés")

for filename in ["train.jsonl", "val.jsonl", "test.jsonl"]:
    prepare_file(filename)

print("Préparation terminée !")
