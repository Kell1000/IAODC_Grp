import json


def inject_failure(step_name, failure_type, output=None):

    if failure_type is None:
        return output

    # Failures common to all components
    if failure_type == "timeout":
        raise TimeoutError(
            f"Simulated timeout in {step_name}"
        )

    if failure_type == "exception":
        raise RuntimeError(
            f"Simulated execution error in {step_name}"
        )

    # Extraction failures
    if step_name == "extraction":

        if failure_type == "invalid_json":
            return json.loads('{"intent":')

        if failure_type == "missing_field":
            return {}

    # Context Search failures
    elif step_name == "context_search":

        if failure_type == "empty_search":
            return []

        if failure_type == "irrelevant_context":
            return [
                {
                    "id": "KB006",
                    "intent": "paiement",
                    "title": "Moyens de paiement",
                    "context": (
                        "Les moyens de paiement acceptés "
                        "sont la carte bancaire et le "
                        "paiement en espèces à la livraison."
                    )
                }
            ]

    # Generation failures
    elif step_name == "generation":

        if failure_type == "inconsistency":
            return (
                "Votre remboursement sera effectué "
                "dans un délai de 60 jours."
            )

        if failure_type == "empty_output":
            return ""

    return output