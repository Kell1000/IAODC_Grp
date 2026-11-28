
from huggingface_hub import snapshot_download

model_id = "Qwen/Qwen2.5-0.5B-Instruct"

model_path = snapshot_download(
    repo_id=model_id,
    local_dir="models/Qwen2.5-0.5B-Instruct"
)

print("Modele telecharge avec succes !")
print("Emplacement :", model_path)
