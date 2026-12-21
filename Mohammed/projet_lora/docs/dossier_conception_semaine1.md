# Dossier de conception — Semaine 1
## Projet
Pipeline reproductible de fine-tuning léger (LoRA) d'un modèle open-source sur des tickets de support informatique.

## 1. Problème métier
Les demandes de support sont souvent rédigées en langage naturel. Le système doit identifier la catégorie et l'urgence, reformuler le problème et proposer une première réponse structurée.

## 2. Objectif
Adapter un petit modèle open-source avec LoRA, puis comparer ses résultats à ceux du modèle de base sur un jeu de test indépendant.

## 3. Entrées et sorties
Entrée : description libre d'un ticket.
Sortie attendue : JSON avec `category`, `urgency`, `normalized_request`, `response`.

## 4. Architecture proposée
Utilisateur / interface de test
→ API locale (FastAPI ou script)
→ préparation et validation du texte
→ modèle causal compact + adaptateur LoRA (phase ultérieure)
→ validation du JSON
→ affichage de la catégorie, urgence et réponse.

Pipeline de données et d'expériences :
JSONL → nettoyage/anonymisation → déduplication → split Train/Validation/Test
→ entraînement LoRA → tracking des runs → évaluation Base vs LoRA → service local.

## 5. Données
210 exemples synthétiques dans cette version de démarrage : 147 Train, 32 Validation, 31 Test.
Catégories : compte_acces, reseau, materiel, logiciel, messagerie, imprimante.
Les exemples ne contiennent aucune donnée personnelle réelle.

## 6. Environnement technique envisagé
Python, PyTorch CPU, Transformers, Datasets, PEFT/LoRA, YAML, Git, MLflow ou SQLite, FastAPI ou Streamlit. Ollama peut servir à tester des modèles localement, mais ne remplace pas à lui seul l'entraînement LoRA.

## 7. Protocole d'évaluation prévu
- Sélection du checkpoint sur Validation uniquement.
- Test final indépendant, utilisé une seule fois pour mesurer les résultats.
- Mesures : exactitude de catégorie, F1, taux de JSON valide, latence.
- Comparaison du modèle de base et du modèle adapté avec les mêmes entrées.

## 8. Risques et mesures
- Petit dataset : enrichir et faire relire les exemples.
- Déséquilibre des classes : contrôler les effectifs par catégorie.
- Fuite de données : audit des intersections et déduplication avant le split.
- Réponses incorrectes : validation JSON et revue humaine.
- Confidentialité : données synthétiques/anonymisées et exécution locale.

## 9. Limites
Le dataset fourni est un jeu de départ synthétique, pas une preuve de performance. Les scores et le gain demandé ne peuvent être annoncés qu'après entraînement et évaluation réels.
