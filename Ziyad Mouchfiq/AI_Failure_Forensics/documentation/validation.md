# Rapport de validation technique

## 1. Informations générales

- Projet : AI Failure Forensics
- Référence : CDC-IA-2026-P03
- Réalisé par : Ziyad Mouchfiq
- Établissement : OFPPT - CMC

## 2. Validation du dataset

| Indicateur | Résultat |
|---|---:|
| Exécutions testées | 30 |
| Spans enregistrés | 90 |
| Spans exécutés | 82 |
| Spans non exécutés (SKIPPED) | 8 |
| Exécutions réussies | 23 |
| Exécutions échouées | 7 |
| Défaillances contrôlées | 12 |

## 3. Validation du diagnostic automatique

- Causes racines correctement identifiées : 12/12
- Types d'anomalies correctement identifiés : 12/12
- Précision sur les défaillances contrôlées : 100 %
- Objectif de précision : au moins 85 %

Résultat : PASS

## 4. Performance du SDK

Benchmark réalisé sur 100 itérations.

| Indicateur | Résultat |
|---|---:|
| Surcoût moyen initial | 13,8800 ms |
| Surcoût moyen optimisé | 0,7182 ms |
| P95 optimisé | 1,9567 ms |
| Surcoût maximal optimisé | 2,9881 ms |
| Réduction du surcoût moyen | 94,83 % |

Objectif : surcoût inférieur à 15 ms par étape.

Résultat : PASS dans les conditions du benchmark.

## 5. Capture des traces

- Traces complètes du dataset : 30/30
- Exceptions capturées : 7/7
- Taux de capture : 100 %

Résultat : PASS

## 6. Anonymisation

Les tests vérifient le masquage des données sensibles
dans les entrées, les sorties et les exceptions.

- Tests réussis : 5/5
- Taux de réussite : 100 %

Résultat : PASS

## 7. Résilience du SDK

- Continuité du traitement malgré une panne SQLite.
- Préservation de l'exception originale du pipeline.
- Tests réussis : 2/2

Résultat : PASS

## 8. Health Check

- SQLite : PASS
- Connexion Ollama : PASS
- Disponibilité de Llama 3.2 1B : PASS

Résultat : 3/3 - SYSTEM READY

## 9. Validation de l'interface

État du dashboard au 21 décembre 2026 :

- Total des traces : 38
- Exécutions réussies : 26
- Exécutions échouées : 12
- Anomalies détectées : 17
- Cas annotés : 2

L'interface permet de consulter les traces, visualiser
les étapes, identifier les anomalies et enregistrer
les corrections humaines.

L'export JSONL et CSV a été vérifié.

## 10. Déploiement

Le script start.ps1 permet :

- La préparation de l'environnement Python.
- L'installation des dépendances.
- L'initialisation de SQLite.
- La vérification des composants.
- Le lancement du dashboard Streamlit.

Résultat : déploiement local réussi.

## 11. Limites

- La précision de 100 % concerne uniquement les
  12 défaillances contrôlées.
- Le diagnostic sémantique repose sur des règles limitées.
- Le benchmark utilise une fonction de test légère.
- L'anonymisation dépend des formats reconnus par Regex.
- Le déploiement sur une autre machine reste à vérifier.

## 12. Conclusion

Les tests réalisés confirment le fonctionnement
des principaux composants du projet dans
l'environnement local de développement.