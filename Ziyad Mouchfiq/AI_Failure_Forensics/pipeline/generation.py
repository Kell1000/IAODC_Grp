import ollama

from sdk.tracer import trace_step
from pipeline.failure_injection import inject_failure

MODEL = "llama3.2:1b"


@trace_step("generation", 3)
def generation(message, contexts, failure_type=None):

    if failure_type is not None:
        return inject_failure(
            "generation",
            failure_type
        )

    context_text = "\n".join(
        item["context"] for item in contexts
    )

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Tu es un assistant de service client "
                    "e-commerce. Réponds en français en utilisant "
                    "uniquement le contexte fourni. "
                    "N'invente aucune information. "
                    "Si le contexte est insuffisant, indique-le."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Contexte :\n{context_text}\n\n"
                    f"Question du client :\n{message}"
                )
            }
        ],
        options={"temperature": 0}
    )

    return response.message.content