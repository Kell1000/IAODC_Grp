import ollama

schema = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": [
                "retour",
                "livraison",
                "remboursement",
                "garantie",
                "annulation",
                "paiement"
            ]
        }
    },
    "required": ["intent"],
    "additionalProperties": False
}

response = ollama.chat(
    model="llama3.2:1b",
    messages=[
        {
            "role": "system",
            "content": (
                "Classifie l'intention du client. "
                "Retourne uniquement l'intention demandée. "
                "N'invente aucune information."
            )
        },
        {
            "role": "user",
            "content": "Bonjour, je souhaite retourner un produit."
        }
    ],
    format=schema,
    options={"temperature": 0}
)

print(response.message.content)