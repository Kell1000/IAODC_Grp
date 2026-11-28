# Projet LoRA — Kit de démarrage Semaine 1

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
