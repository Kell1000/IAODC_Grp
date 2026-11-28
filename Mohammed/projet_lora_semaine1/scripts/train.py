
import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

MODEL_PATH = "models/Qwen2.5-0.5B-Instruct"

TRAIN_FILE = "data/processed/train.jsonl"
VAL_FILE = "data/processed/val.jsonl"

OUTPUT_DIR = "outputs/lora_v2"

MAX_LENGTH = 512


# ==========================================
# 2. REPRODUCTIBILITE
# ==========================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 3. VERIFICATION DES FICHIERS
# ==========================================

for file_path in [MODEL_PATH, TRAIN_FILE, VAL_FILE]:
    if not Path(file_path).exists():
        raise FileNotFoundError(
            f"Fichier ou dossier introuvable : {file_path}"
        )

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


# ==========================================
# 4. CHARGEMENT DU TOKENIZER
# ==========================================

print("\nChargement du tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    use_fast=True
)

if not tokenizer.is_fast:
    raise ValueError(
        "Le tokenizer doit etre rapide pour utiliser les offsets."
    )

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"


# ==========================================
# 5. PREPARATION DES DONNEES
# ==========================================

def load_dataset(file_path):

    prepared_data = []

    print(f"\nPreparation de : {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            example = json.loads(line)

            messages = example.get("messages")

            if not messages or len(messages) < 2:
                raise ValueError(
                    f"Exemple {line_number} : messages invalides."
                )

            if messages[-1].get("role") != "assistant":
                raise ValueError(
                    f"Exemple {line_number} : "
                    "la derniere partie doit etre assistant."
                )

            # Conversation complete
            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

            # Conversation sans la reponse
            prompt_text = tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=False,
                add_generation_prompt=True
            )

            # Verification du debut de conversation
            if not full_text.startswith(prompt_text):
                raise ValueError(
                    f"Exemple {line_number} : "
                    "le prompt ne correspond pas au debut "
                    "de la conversation."
                )

            # Tokenisation de la conversation complete
            encoded = tokenizer(
                full_text,
                truncation=True,
                max_length=MAX_LENGTH,
                add_special_tokens=False,
                return_offsets_mapping=True
            )

            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            offsets = encoded["offset_mapping"]

            # Trouver le debut de la reponse assistant
            prompt_length = len(prompt_text)

            response_start = None

            for index, (start, end) in enumerate(offsets):

                if end > start and start >= prompt_length:
                    response_start = index
                    break

            if response_start is None:
                raise ValueError(
                    f"Exemple {line_number} : "
                    "aucune reponse a apprendre. "
                    "Verifie MAX_LENGTH et le format des donnees."
                )

            # On ignore les tokens du prompt dans le calcul de perte
            labels = input_ids.copy()

            for index in range(response_start):
                labels[index] = -100

            # Verification
            if all(label == -100 for label in labels):
                raise ValueError(
                    f"Exemple {line_number} : aucun token de reponse."
                )

            prepared_data.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels
            })

    print(f"{len(prepared_data)} exemples prepares.")

    return prepared_data


# ==========================================
# 6. CHARGEMENT TRAIN ET VALIDATION
# ==========================================

train_data = load_dataset(TRAIN_FILE)
val_data = load_dataset(VAL_FILE)


class TicketDataset(Dataset):

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


train_dataset = TicketDataset(train_data)
val_dataset = TicketDataset(val_data)


# ==========================================
# 7. COLLATEUR PERSONNALISE
# ==========================================

def custom_collator(features):

    max_length = max(
        len(feature["input_ids"])
        for feature in features
    )

    input_ids = []
    attention_masks = []
    labels = []

    for feature in features:

        padding_length = max_length - len(feature["input_ids"])

        input_ids.append(
            feature["input_ids"]
            + [tokenizer.pad_token_id] * padding_length
        )

        attention_masks.append(
            feature["attention_mask"]
            + [0] * padding_length
        )

        labels.append(
            feature["labels"]
            + [-100] * padding_length
        )

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(
            attention_masks, dtype=torch.long
        ),
        "labels": torch.tensor(labels, dtype=torch.long)
    }


# ==========================================
# 8. CHARGEMENT DU MODELE QWEN
# ==========================================

print("\nChargement du modele Qwen...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32
)

model.config.use_cache = False
model.config.pad_token_id = tokenizer.pad_token_id


# ==========================================
# 9. CONFIGURATION LoRA
# ==========================================

print("\nConfiguration LoRA...")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()


# ==========================================
# 10. PARAMETRES D'ENTRAINEMENT
# ==========================================

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    num_train_epochs=5,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,

    gradient_accumulation_steps=4,
    learning_rate=5e-5,
    weight_decay=0.01,

    warmup_steps=10,

    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,

    report_to="none",
    use_cpu=True,
    seed=SEED
)

# ==========================================
# 11. CREATION DU TRAINER
# ==========================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    data_collator=custom_collator
)


# ==========================================
# 12. ENTRAINEMENT
# ==========================================

print("\n====================================")
print("DEBUT DE L'ENTRAINEMENT LoRA")
print("====================================")

trainer.train()


# ==========================================
# 13. SAUVEGARDE DU MODELE
# ==========================================

print("\nSauvegarde du modele LoRA...")

trainer.save_model(OUTPUT_DIR)

tokenizer.save_pretrained(OUTPUT_DIR)


# ==========================================
# 14. RESULTAT FINAL
# ==========================================

print("\n====================================")
print("ENTRAINEMENT TERMINE !")
print("====================================")

print(f"Modele sauvegarde dans : {OUTPUT_DIR}")

print("\nTu peux maintenant utiliser ce nouvel adaptateur.")
