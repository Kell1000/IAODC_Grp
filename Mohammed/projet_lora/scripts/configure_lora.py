
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import torch

MODEL_PATH = "models/Qwen2.5-0.5B-Instruct"

print("Chargement du modèle...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32
)

print("Configuration LoRA...")

config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, config)

print("\nParamètres du modèle :")
model.print_trainable_parameters()

print("\nConfiguration LoRA terminée !")
