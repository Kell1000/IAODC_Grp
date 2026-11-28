
# TESTS FINAUX DU MODÈLE LoRA V2

## 1. Objectif des tests

L'objectif est de vérifier le bon fonctionnement du modèle Qwen2.5-0.5B-Instruct adapté avec LoRA V2 pour la classification et le traitement des tickets de support informatique.

## 2. Résultats des tests

| N° | Catégorie | Ticket testé | Classification |
|---|---|---|---|
| 1 | compte_acces | Impossible d'accéder à mon compte informatique. | RÉUSSI |
| 2 | reseau | Le Wi-Fi du bureau ne fonctionne plus. | RÉUSSI |
| 3 | materiel | Mon clavier ne répond plus. | RÉUSSI |
| 4 | logiciel | Excel se ferme automatiquement. | RÉUSSI |
| 5 | messagerie | Impossible d'envoyer des courriels. | RÉUSSI |
| 6 | imprimante | L'imprimante ne veut plus imprimer. | RÉUSSI |

## 3. Vérifications fonctionnelles

| Élément vérifié | Résultat |
|---|---|
| Reconnaissance des 6 catégories | Réussi |
| Génération d'une réponse | Vérifiée |
| Génération du JSON | Vérifiée |
| Fonctionnement de l'API FastAPI | Réussi |
| Chargement du modèle LoRA V2 | Réussi |

## 4. Architecture testée

- Modèle de base : Qwen2.5-0.5B-Instruct
- Technique d'adaptation : LoRA
- Adaptateur : outputs/lora_v2
- API : FastAPI
- Format de sortie : JSON
- Interface de test : Swagger UI

## 5. Conclusion

Les tests fonctionnels réalisés sur les six catégories montrent que le modèle LoRA V2 reconnaît correctement les catégories des tickets informatiques testés.

L'API FastAPI permet d'envoyer un ticket et de recevoir un résultat structuré en JSON contenant la catégorie, l'urgence, la demande normalisée et une réponse proposée.

Le projet dispose maintenant d'une version fonctionnelle pour la démonstration.

Une évaluation quantitative complémentaire reste nécessaire pour mesurer précisément l'Accuracy, le Macro F1-score, le taux de JSON valides et la latence.
