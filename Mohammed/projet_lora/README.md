# Projet LoRA — Kit de démarrage Semaine 1


#MON_Prompt

1. Aide-moi à réaliser mon projet de Fine-Tuning léger d'un modèle open-source avec LoRA, étape par étape.

2. Aide-moi à préparer et organiser un dataset de 210 exemples de tickets de support informatique.

3. Aide-moi à créer les catégories de classification : compte_acces, reseau, materiel, logiciel, messagerie et imprimante.

4. Aide-moi à préparer les fichiers train.jsonl, val.jsonl et test.jsonl.

5. Aide-moi à installer et configurer Qwen2.5-0.5B-Instruct dans mon environnement Python sur VS Code.

6. Aide-moi à configurer LoRA et à entraîner mon modèle avec le dataset préparé.

7. Corrige les erreurs dans mon code Python et donne-moi le code complet corrigé.

8. Aide-moi à comparer les résultats du modèle de base et du modèle après Fine-Tuning.

9. Aide-moi à créer une API FastAPI avec les routes /predict et /predict_base.

10. Aide-moi à tester les prédictions du chatbot et à corriger les erreurs de classification.

11. Aide-moi à créer une interface Streamlit pour utiliser mon modèle.

12. Aide-moi à préparer les documents du projet : MODEL_CARD.md, MANUEL_EXPLOITATION.md, RAPPORT_FINAL.md et TESTS_FINAUX.md.

13. Aide-moi à préparer le rapport de benchmark et à évaluer les performances du modèle.

14. Aide-moi à organiser le projet dans GitHub, à renommer le dossier projet_lora et à envoyer les modifications avec Git.

15. Explique-moi chaque étape avec des mots simples pour que je puisse comprendre et présenter mon travail au professeur.

## Contenu
- `data/train.jsonl` : 147 exemples
- `data/val.jsonl` : 32 exemples
- `data/test.jsonl` : 31 exemples
- `scripts/audit_dataset.py` : vérification JSON et anti-fuite
- `docs/data_dictionary.md` : dictionnaire de données
- `docs/dossier_conception_semaine1.md` : première version du dossier de conception
- `docs/dataset_metadata.json` : version, split, graine et empreinte SHA-256

## Lancer l'audit
Depuis le dossier du projet :
```bash
python scripts/audit_dataset.py
```

## Important
Les 210 tickets sont synthétiques et servent de base de travail. Faites valider le domaine, les catégories, les niveaux d'urgence et les réponses par votre encadrant avant de considérer le dataset comme définitif.
