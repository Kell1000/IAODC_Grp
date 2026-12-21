import json
import ollama

from sdk.tracer import trace_step
from pipeline.failure_injection import inject_failure

from config import OLLAMA_HOST, OLLAMA_MODEL

MODEL = OLLAMA_MODEL
client = ollama.Client(host=OLLAMA_HOST)

INTENTS = [
    "retour",
    "livraison",
    "remboursement",
    "garantie",
    "annulation",
    "paiement"
]

SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": INTENTS
        }
    },
    "required": ["intent"],
    "additionalProperties": False
}


@trace_step("extraction", 1)
def extraction(message, failure_type=None):

    if failure_type is not None:
        return inject_failure(
            "extraction",
            failure_type
        )

    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu es un classificateur d'intentions "
                    "pour un service client e-commerce. "
                    "Identifie l'intention du client. "
                    "Retourne uniquement l'intention demandée. "
                    "N'invente aucune information."
                )
            },
            {
                "role": "user",
                "content": message
            }
        ],
        format=SCHEMA,
        options={"temperature": 0}
    )

    return json.loads(response.message.content)