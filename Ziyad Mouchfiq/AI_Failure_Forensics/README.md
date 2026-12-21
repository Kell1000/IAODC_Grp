# AI Failure Forensics

## Présentation

Outil d'investigation et de traçabilité des défaillances
pour pipelines d'intelligence artificielle.

- Référence : CDC-IA-2026-P03
- Réalisé par : Ziyad Mouchfiq
- Établissement : OFPPT - CMC
- Filière : Intelligence Artificielle

## Fonctionnalités

- Traçabilité des exécutions IA.
- Anonymisation des données sensibles.
- Stockage des traces dans SQLite.
- Diagnostic automatique basé sur des règles.
- Identification de la première étape défaillante.
- Interface interactive Streamlit.
- Annotation et validation humaine.
- Exportation JSONL et CSV.

## Technologies

Python, Ollama, Llama 3.2 1B, SQLite,
Regex, Streamlit, Pandas et Python-dotenv.

## Prérequis

- Python 3.13
- Ollama
- Windows PowerShell

## Installation et lancement

Télécharger le modèle :

```powershell
ollama pull llama3.2:1b
```

Démarrer Ollama si nécessaire :

```powershell
ollama serve
```

Dans un autre terminal, depuis le dossier du projet :

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\start.ps1
```

Accéder à l'application :

http://localhost:8501

## Résultats de validation

- 30 exécutions du dataset de test.
- 90 spans enregistrés : 82 exécutés et 8 non exécutés.
- 12 scénarios de défaillance contrôlés.
- 100 % de précision sur ces 12 scénarios.
- Surcoût moyen du SDK : 0,718 ms.
- Capture des traces : 100 % sur le dataset testé.
- Anonymisation : 5/5 tests réussis.
- Résilience : 2/2 tests réussis.
- Health Check : 3/3 vérifications réussies.

## Limites

Le diagnostic repose sur des règles prédéfinies.
Certaines incohérences sémantiques peuvent ne pas
être détectées.

Le déploiement a été testé sur la machine de développement.

## Coût

Solution locale utilisant des outils gratuits,
sans recours à une API IA payante.