# Guide d'intégration du SDK

## 1. Objectif

Le SDK AI Failure Forensics permet de tracer les étapes
d'un pipeline IA sans modifier leur logique métier.

Il enregistre les entrées, les sorties, les durées
d'exécution, les statuts et les exceptions.

## 2. Importation du SDK

```python
from sdk.database import init_db
from sdk.tracer import start_trace, end_trace, trace_step
```

## 3. Initialisation de la base de données

```python
init_db()
```

## 4. Instrumentation d'une fonction

Pour tracer une fonction, utiliser le décorateur
@trace_step en précisant le nom et l'ordre de l'étape.

```python
@trace_step("extraction", 1)
def extraction(message):
    return {"intent": "retour"}
```

## 5. Exécution avec traçabilité

```python
message = "Je souhaite retourner un produit."

trace_id = start_trace(message)

try:
    result = extraction(trace_id, message)
    end_trace(trace_id, "SUCCESS")
    print(result)

except Exception:
    end_trace(trace_id, "FAILURE")
    raise
```

Le trace_id permet de regrouper les étapes appartenant
à une même exécution.

## 6. Données enregistrées

Pour chaque étape, le SDK enregistre :

- Identifiant de la trace.
- Identifiant du span.
- Nom et ordre de l'étape.
- Données d'entrée et de sortie.
- Date de début et de fin.
- Durée d'exécution.
- Statut.
- Exception éventuelle.

## 7. Protection des données

Le module d'anonymisation masque les formats reconnus
avant leur stockage dans SQLite :

- Adresses e-mail : [EMAIL]
- Numéros de téléphone : [PHONE]
- Identifiants personnels : [ID]
- Numéros de commande : [ORDER_ID]

Cette protection repose sur des expressions régulières
et ne couvre pas toutes les formes de données personnelles.

## 8. Gestion des erreurs

Les erreurs de stockage du SDK sont journalisées
sans interrompre la logique métier.

Les exceptions originales du pipeline sont conservées.

## 9. Diagnostic automatique

Pour le pipeline témoin à trois étapes :

```python
from diagnosis.engine import save_diagnosis

diagnosis = save_diagnosis(trace_id)
print(diagnosis)
```

Le moteur analyse les étapes dans leur ordre d'exécution
et identifie la première anomalie détectée.

Les règles doivent être adaptées pour un autre pipeline.

## 10. Visualisation

Lancer le dashboard :

```powershell
python -m streamlit run explorer/app.py
```

Accéder à :

http://localhost:8501

## 11. Bonnes pratiques

- Utiliser un trace_id unique par exécution.
- Respecter l'ordre des étapes.
- Terminer chaque trace avec end_trace.
- Conserver la même exécution dans le même thread.
- Adapter les règles d'anonymisation et de diagnostic
  aux données et au pipeline utilisés.
- Ne pas enregistrer de mots de passe ou de secrets.