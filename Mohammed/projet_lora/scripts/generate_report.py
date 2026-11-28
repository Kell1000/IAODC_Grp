import json
from pathlib import Path

RESULT_FILE = Path("reports/evaluation.json")
REPORT_FILE = Path("reports/benchmark_report.md")

if not RESULT_FILE.exists():
    raise FileNotFoundError(
        "Le fichier reports/evaluation.json est introuvable."
    )

with RESULT_FILE.open("r", encoding="utf-8") as file:
    results = json.load(file)

models = {item["model"]: item for item in results}

if "Base" not in models or "LoRA" not in models:
    raise ValueError("Les résultats Base et LoRA sont nécessaires.")

base = models["Base"]
lora = models["LoRA"]

gain_accuracy = (lora["accuracy"] - base["accuracy"]) * 100
gain_f1 = (lora["macro_f1"] - base["macro_f1"]) * 100
gain_json = (
    lora["valid_json_rate"] - base["valid_json_rate"]
) * 100

report = f"""
# Rapport de benchmark — Projet Fine-Tuning LoRA

## 1. Résultats comparatifs

| Indicateur | Modèle Base | Modèle LoRA |
|---|---:|---:|
| Accuracy | {base['accuracy']:.2%} | {lora['accuracy']:.2%} |
| Macro F1 | {base['macro_f1']:.4f} | {lora['macro_f1']:.4f} |
| JSON valides | {base['valid_json_rate']:.2%} | {lora['valid_json_rate']:.2%} |
| Latence moyenne | {base['average_latency_seconds']:.3f} s | {lora['average_latency_seconds']:.3f} s |

## 2. Gains du modèle LoRA

- Gain Accuracy : {gain_accuracy:+.2f} points
- Gain Macro F1 : {gain_f1:+.2f} points
- Gain JSON valides : {gain_json:+.2f} points

## 3. Vérification des objectifs

- Macro F1 >= 0.80 : {"ATTEINT" if lora["macro_f1"] >= 0.80 else "NON ATTEINT"}
- JSON valides >= 90 % : {"ATTEINT" if lora["valid_json_rate"] >= 0.90 else "NON ATTEINT"}
- Latence < 3 secondes : {"ATTEINT" if lora["average_latency_seconds"] < 3 else "NON ATTEINT"}
- Gain Accuracy >= 20 points : {"ATTEINT" if gain_accuracy >= 20 else "NON ATTEINT"}
- Gain JSON valides >= 20 points : {"ATTEINT" if gain_json >= 20 else "NON ATTEINT"}

## 4. Conclusion

Les résultats ci-dessus permettent de comparer le modèle de base
et le modèle adapté avec LoRA sur le même jeu de test indépendant.

Les objectifs non atteints devront être analysés et pourront nécessiter
une amélioration du dataset ou des paramètres d'entraînement.
"""

REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
REPORT_FILE.write_text(report, encoding="utf-8")

print("Rapport créé :", REPORT_FILE)
print("Génération terminée !")
