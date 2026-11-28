# RAPPORT FINAL
## Pipeline de Fine-Tuning Léger avec LoRA
### Assistant de Support Informatique

**Formation :** CMC / OFPPT  
**Filière :** Intelligence Artificielle  
**Projet :** Fine-Tuning LoRA d'un modèle open-source

---

## 1. Introduction

Ce projet consiste à spécialiser un modèle de langage open-source pour l'analyse des tickets de support informatique.

L'objectif est de classer les demandes, identifier leur niveau d'urgence et proposer une réponse normalisée.

## 2. Problématique

Un service informatique reçoit plusieurs demandes d'assistance. Leur traitement manuel peut prendre du temps.

Nous proposons un assistant intelligent capable d'analyser automatiquement ces demandes.

## 3. Objectifs du projet

- Préparer un dataset métier de 210 exemples.
- Utiliser un modèle open-source.
- Adapter le modèle avec la technique LoRA.
- Comparer les résultats du modèle de base et du modèle adapté.
- Développer une API et une interface de démonstration.
- Documenter et rendre le projet reproductible.

## 4. Architecture générale

Le système comprend les composants suivants :

1. Dataset : exemples de tickets informatiques.
2. Préparation : nettoyage et transformation des données.
3. Modèle de base : Qwen2.5-0.5B-Instruct.
4. Fine-Tuning : adaptation avec PEFT / LoRA.
5. Évaluation : comparaison sur le jeu Test.
6. Déploiement : API FastAPI et interface utilisateur.

## 5. Préparation des données

Le dataset comprend 210 exemples répartis comme suit :

- Train : 147 exemples.
- Validation : 32 exemples.
- Test : 31 exemples.

Les données sont organisées au format JSONL.

## 6. Entraînement du modèle

Le modèle utilisé est Qwen2.5-0.5B-Instruct.

La technique LoRA permet d'adapter une petite partie des paramètres du modèle sans réentraîner tous ses poids.

Les adaptateurs entraînés sont enregistrés dans le dossier outputs/lora.

## 7. Évaluation

L'évaluation compare le modèle de base et le modèle LoRA sur le même jeu Test indépendant.

Les résultats réels doivent être ajoutés ici :

| Métrique | Modèle de base | Modèle LoRA |
|---|---|---|
| Accuracy | À compléter | À compléter |
| Macro F1 | À compléter | À compléter |
| JSON valide | À compléter | À compléter |
| Latence moyenne | À compléter | À compléter |

## 8. Application et démonstration

L'application permet de saisir un ticket informatique et de comparer les réponses des deux modèles.

L'API utilise FastAPI et l'interface utilisateur permet de visualiser les résultats.

## 9. Limites du projet

- Le dataset est de taille limitée.
- Les réponses générées peuvent contenir des erreurs.
- Les performances dépendent des données et des paramètres d'entraînement.
- Une validation humaine reste nécessaire avant une utilisation réelle.

## 10. Conclusion

Ce projet nous a permis de mettre en place une première solution de spécialisation d'un modèle de langage avec LoRA.

Il combine la préparation des données, l'entraînement, l'évaluation et le déploiement local.

Les performances finales doivent être confirmées par les résultats du benchmark.

