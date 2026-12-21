
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_PATH = "models/Qwen2.5-0.5B-Instruct"

print("Chargement du tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Chargement du modele...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.float32
)

model.eval()

messages = [
    {
        "role": "system",
        "content": (
            "Tu es un assistant informatique. "
            "Analyse les tickets informatiques et reponds "
            "uniquement avec un JSON contenant les champs "
            "category, urgency, normalized_request et response."
        )
    },
    {
        "role": "user",
        "content": "Je n'arrive pas a acceder a mon compte informatique."
    }
]

print("Preparation du message...")

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

print("Generation de la reponse...")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

response = tokenizer.decode(
    new_tokens,
    skip_special_tokens=True
)

print("\n===== REPONSE DU MODELE =====")
print(response)
print("\n===== TEST TERMINE =====")
