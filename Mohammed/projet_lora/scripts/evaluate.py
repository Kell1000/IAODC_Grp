
import json
import time
import gc
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import f1_score, accuracy_score


BASE_PATH = "models/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "outputs/lora_v2"
TEST_FILE = "data/processed/test.jsonl"
REPORT_DIR = Path("reports")

MAX_NEW_TOKENS = 180


def extract_json(text):
    """Extrait un objet JSON depuis la réponse du modèle."""
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        return json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        return None


def load_test_data():
    records = []

    with open(TEST_FILE, "r", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)

            if "messages" not in item:
                raise ValueError(
                    "Le fichier test doit contenir le champ messages."
                )

            messages = item["messages"]
            assistant_messages = [
                m for m in messages if m["role"] == "assistant"
            ]

            if not assistant_messages:
                raise ValueError("Réponse attendue absente du test.")

            prompt_messages = [
                m for m in messages if m["role"] != "assistant"
            ]

            expected_text = assistant_messages[-1]["content"]
            expected = extract_json(expected_text)

            if expected is None:
                raise ValueError(
                    "Une réponse de référence n'est pas un JSON valide."
                )

            prompt = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True
            )

            records.append({
                "prompt": prompt,
                "expected": expected
            })

    return records


def evaluate_model(model, records, model_name):
    true_labels = []
    predicted_labels = []
    valid_json = 0
    total_time = 0

    for index, record in enumerate(records, start=1):
        inputs = tokenizer(
            record["prompt"],
            return_tensors="pt"
        )

        start = time.perf_counter()

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        total_time += time.perf_counter() - start

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        )

        prediction = extract_json(response)
        expected = record["expected"]

        true_labels.append(expected.get("category", ""))

        if prediction is not None:
            valid_json += 1
            predicted_labels.append(
                prediction.get("category", "")
            )
        else:
            predicted_labels.append("__JSON_INVALIDE__")

        print(f"{model_name} : test {index}/{len(records)}")

    accuracy = accuracy_score(true_labels, predicted_labels)

    f1 = f1_score(
        true_labels,
        predicted_labels,
        average="macro",
        zero_division=0
    )

    result = {
        "model": model_name,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(f1, 4),
        "valid_json_rate": round(valid_json / len(records), 4),
        "average_latency_seconds": round(
            total_time / len(records), 3
        )
    }

    return result


print("Chargement du tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_PATH)

print("Chargement des données de test...")
records = load_test_data()
print("Nombre de tests :", len(records))

if len(records) < 30:
    raise ValueError("Le jeu Test doit contenir au moins 30 exemples.")

results = []

print("\n===== EVALUATION DU MODELE DE BASE =====")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_PATH,
    dtype=torch.float32
)
base_model.eval()

results.append(
    evaluate_model(base_model, records, "Base")
)

del base_model
gc.collect()

print("\n===== EVALUATION DU MODELE LoRA =====")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_PATH,
    dtype=torch.float32
)

lora_model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)
lora_model.eval()

results.append(
    evaluate_model(lora_model, records, "LoRA")
)

del lora_model, base_model
gc.collect()

print("\n===== RESULTATS FINAUX =====")

for result in results:
    print(result)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

with open(
    REPORT_DIR / "evaluation.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(results, file, ensure_ascii=False, indent=4)

print("\nRapport enregistre dans reports/evaluation.json")
print("Evaluation terminee !")
