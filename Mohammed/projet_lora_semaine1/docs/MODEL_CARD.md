# MODEL CARD
## Assistant de Support Informatique — Qwen2.5 + LoRA

### 1. Informations générales

- **Nom :** Assistant de Support Informatique LoRA
- **Modèle de base :** Qwen2.5-0.5B-Instruct
- **Technique d'adaptation :** LoRA
- **Bibliothèque :** Hugging Face Transformers et PEFT
- **Domaine :** Support informatique

### 2. Objectif du modèle

Ce modèle est conçu pour analyser des tickets de support informatique.

Il doit :
- Identifier la catégorie du problème.
- Déterminer le niveau d'urgence.
- Normaliser la demande.
- Proposer une réponse adaptée.

### 3. Données d'entraînement

Le modèle utilise un dataset de 210 exemples synthétiques.

Répartition :
- Train : 147 exemples.
- Validation : 32 exemples.
- Test : 31 exemples.

Les données sont organisées au format JSONL.

### 4. Catégories prises en charge

- compte_acces
- reseau
- materiel
- logiciel
- messagerie
- imprimante

### 5. Méthode d'entraînement

Le modèle de base est adapté avec LoRA.

Cette technique permet d'entraîner des matrices supplémentaires sans modifier la majorité des poids du modèle original.

Les adaptateurs entraînés sont enregistrés dans le dossier `outputs/lora`.

### 6. Évaluation

Le modèle est évalué sur un jeu Test indépendant.

Les métriques utilisées sont :
- Accuracy
- Macro F1-score
- Taux de JSON valide
- Latence moyenne

Les résultats réels sont disponibles dans `reports/evaluation.json`.

### 7. Utilisation prévue

Le modèle est destiné à une démonstration locale et à l'assistance à la classification de tickets informatiques.

Il ne remplace pas un technicien informatique.

### 8. Limites

- Le dataset contient seulement 210 exemples.
- Le modèle peut produire des classifications incorrectes.
- Les réponses doivent être vérifiées par un humain.
- Les performances ne sont pas garanties pour des problèmes inconnus du dataset.

### 9. Sécurité et confidentialité

Les données du projet sont synthétiques.

Pour une utilisation réelle, les tickets doivent être anonymisés et les informations sensibles protégées.

### 10. Statut du projet

Projet académique de fine-tuning léger avec LoRA.

Les performances finales doivent être confirmées par les résultats de l'évaluation.
