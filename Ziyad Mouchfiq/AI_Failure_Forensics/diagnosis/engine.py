import json
import re

from sdk.database import get_connection


VALID_INTENTS = [
    "retour",
    "livraison",
    "remboursement",
    "garantie",
    "annulation",
    "paiement"
]


def parse_json(value):

    if value is None:
        return None

    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None


def detect_anomaly(span, extracted_intent):

    step = span["step_name"]
    status = span["status"]
    error = span["error"] or ""
    output = parse_json(span["output"])

    if status == "SKIPPED":
        return None

    # Rule 1: Execution exceptions
    if status == "FAILURE":

        if "JSONDecodeError" in error:
            return "invalid_json"

        if "TimeoutError" in error:
            return "timeout"

        return "exception"

    # Rule 2: Extraction validation
    if step == "extraction":

        if not isinstance(output, dict):
            return "invalid_json"

        if "intent" not in output:
            return "missing_field"

        if output["intent"] not in VALID_INTENTS:
            return "invalid_intent"

        if set(output.keys()) != {"intent"}:
            return "invalid_schema"

    # Rule 3: Context Search validation
    elif step == "context_search":

        if not isinstance(output, list):
            return "invalid_context"

        if not output:
            return "empty_search"

        for document in output:

            if not isinstance(document, dict):
                return "invalid_context"

            if document.get("intent") != extracted_intent:
                return "irrelevant_context"

            if not document.get("context"):
                return "empty_context"

    # Rule 4: Generation validation
    elif step == "generation":

        if not isinstance(output, str):
            return "invalid_output"

        if not output.strip():
            return "empty_output"

        span_input = parse_json(span["input"]) or {}
        args = span_input.get("args", [])

        contexts = args[1] if len(args) > 1 else []

        context_text = " ".join(
            item.get("context", "")
            for item in contexts
            if isinstance(item, dict)
        )

        context_numbers = set(
            re.findall(r"\b\d+\b", context_text)
        )

                # Ignore numbered list markers
        cleaned_output = re.sub(
            r"(?m)^\s*\d+[.)]\s+",
            "",
            output
        )

        response_numbers = set(
            re.findall(r"\b\d+\b", cleaned_output)
        )

        if response_numbers - context_numbers:
            return "inconsistency"

    return None


def diagnose_trace(trace_id):

    conn = get_connection()

    try:

        spans = conn.execute(
            """
            SELECT * FROM spans
            WHERE trace_id = ?
            ORDER BY step_order
            """,
            (trace_id,)
        ).fetchall()

        extracted_intent = None

        for span in spans:

            anomaly = detect_anomaly(
                span,
                extracted_intent
            )

            if anomaly is not None:

                return {
                    "trace_id": trace_id,
                    "root_cause": span["step_name"],
                    "anomaly": anomaly,
                    "status": "ANOMALY_DETECTED"
                }

            if span["step_name"] == "extraction":

                output = parse_json(span["output"])

                if isinstance(output, dict):
                    extracted_intent = output.get("intent")

        if len(spans) != 3:

            return {
                "trace_id": trace_id,
                "root_cause": None,
                "anomaly": "incomplete_trace",
                "status": "INCOMPLETE_TRACE"
            }

        return {
            "trace_id": trace_id,
            "root_cause": None,
            "anomaly": None,
            "status": "NO_ANOMALY"
        }

    finally:
        conn.close()
def save_diagnosis(trace_id):

    result = diagnose_trace(trace_id)

    if result["status"] == "INCOMPLETE_TRACE":
        return result

    conn = get_connection()

    try:

        conn.execute(
            """
            UPDATE traces
            SET root_cause = ?
            WHERE trace_id = ?
            """,
            (
                result["root_cause"],
                trace_id
            )
        )

        conn.commit()

    finally:
        conn.close()

    return result       