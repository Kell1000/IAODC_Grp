# Dictionnaire de données — Pipeline Fine-Tuning LoRA

Chaque ligne des fichiers JSONL est un objet JSON UTF-8.

| Champ | Type | Description |
|---|---|---|
| id | string | Identifiant synthétique unique du ticket |
| instruction | string | Consigne donnée au modèle |
| input | string | Description du ticket métier |
| output | string | Chaîne JSON contenant category, urgency, normalized_request et response |

## Valeurs autorisées
- category : compte_acces, reseau, materiel, logiciel, messagerie, imprimante
- urgency : faible, moyenne, haute, critique
- normalized_request : reformulation courte et neutre du problème
- response : première réponse proposée au demandeur

## Confidentialité
Les exemples sont entièrement synthétiques. Aucun nom, email, numéro de téléphone ou identifiant réel n'est utilisé.
