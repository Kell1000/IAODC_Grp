
import json
import re
import torch

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ==========================================
# CONFIGURATION
# ==========================================

BASE_PATH = "models/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "outputs/lora_v2"

CATEGORIES = [
    "compte_acces",
    "reseau",
    "materiel",
    "logiciel",
    "messagerie",
    "imprimante"
]

# Ce prompt doit correspondre à celui du dataset d'entraînement.
SYSTEM_PROMPT = (
    "Analyse le ticket de support informatique. "
    "Retourne une classification et une réponse structurée en JSON."
)

app = FastAPI(title="Projet Fine-Tuning LoRA")

# ==========================================
# CHARGEMENT DU MODELE
# ==========================================

print("Chargement du tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(BASE_PATH)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Chargement du modèle de base...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_PATH,
    dtype=torch.float32
)

print("Chargement de l'adaptateur LoRA V2...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

model.eval()

print("Modèle LoRA V2 chargé avec succès !")


# ==========================================
# MODELE DE REQUETE
# ==========================================

class Ticket(BaseModel):
    message: str


# ==========================================
# GENERATION DE REPONSE
# ==========================================

def generate_answer(message, use_lora=True):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": message
        }
    ]

    # Même format de conversation que pendant l'entraînement.
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )

    with torch.no_grad():

        if use_lora:
            outputs = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        else:
            with model.disable_adapter():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=220,
                    do_sample=False,
                    num_beams=1,
                    repetition_penalty=1.05,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )

    # Récupérer uniquement la réponse générée.
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    ).strip()

    # Extraire le JSON.
    try:
        match = re.search(r"\{.*\}", answer, re.DOTALL)

        if not match:
            raise ValueError("JSON introuvable")

        result = json.loads(match.group())

        required_fields = [
            "category",
            "urgency",
            "normalized_request",
            "response"
        ]

        for field in required_fields:
            if field not in result:
                raise ValueError(f"Champ manquant : {field}")

        # Vérifier la catégorie.
        if result["category"] not in CATEGORIES:
            raise ValueError(
                f"Catégorie inconnue : {result['category']}"
            )

        # Vérifier que les champs sont des textes.
        for field in required_fields:
            if not isinstance(result[field], str):
                raise ValueError(
                    f"Le champ {field} doit être un texte."
                )

        return {
            "success": True,
            "result": result
        }

    except (ValueError, json.JSONDecodeError) as error:

        return {
            "success": False,
            "raw_response": answer,
            "message": str(error)
        }


# ==========================================
# ROUTES API
# ==========================================

@app.get("/")
def accueil():
    return {
        "message": "API de comparaison Base / LoRA opérationnelle",
        "model": "Qwen2.5-0.5B-Instruct + LoRA V2"
    }


@app.post("/predict")
def predict(ticket: Ticket):
    return generate_answer(
        ticket.message,
        use_lora=True
    )


@app.post("/predict_base")
def predict_base(ticket: Ticket):
    return generate_answer(
        ticket.message,
        use_lora=False
    )
