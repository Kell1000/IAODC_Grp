
from huggingface_hub import snapshot_download

model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"

print("Telechargement de SmolLM2 en cours...")

model_path = snapshot_download(
    repo_id=model_id,
    local_dir="models/SmolLM2-360M-Instruct"
)

print("Telechargement termine !")
print("Modele enregistre dans :", model_path)
