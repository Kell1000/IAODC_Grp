import logging

from sdk.database import init_db
from sdk.tracer import (
    start_trace,
    end_trace,
    record_skipped_span
)

from pipeline.extraction import extraction
from pipeline.context_search import context_search
from pipeline.generation import generation

from diagnosis.engine import save_diagnosis


logger = logging.getLogger(__name__)

STEPS = [
    "extraction",
    "context_search",
    "generation"
]


def run_pipeline(message, failure_step=None, failure_type=None):

    trace_id = start_trace(message)
    current_step = 1

    try:

        extraction_result = extraction(
            trace_id,
            message,
            failure_type=(
                failure_type
                if failure_step == "extraction"
                else None
            )
        )

        current_step = 2

        contexts = context_search(
            trace_id,
            extraction_result,
            failure_type=(
                failure_type
                if failure_step == "context_search"
                else None
            )
        )

        current_step = 3

        response = generation(
            trace_id,
            message,
            contexts,
            failure_type=(
                failure_type
                if failure_step == "generation"
                else None
            )
        )

        end_trace(trace_id, "SUCCESS")

        result = {
            "trace_id": trace_id,
            "status": "SUCCESS",
            "response": response
        }

    except Exception as error:

        for step_order in range(current_step + 1, 4):

            record_skipped_span(
                trace_id,
                STEPS[step_order - 1],
                step_order
            )

        end_trace(trace_id, "FAILURE")

        result = {
            "trace_id": trace_id,
            "status": "FAILURE",
            "error": str(error)
        }

    try:

        diagnosis = save_diagnosis(trace_id)

        result["diagnosis"] = diagnosis

    except Exception:

        logger.error("Automatic diagnosis failed.")

        result["diagnosis"] = None

    return result


if __name__ == "__main__":

    init_db()

    message = "Bonjour, je souhaite retourner un produit."

    result = run_pipeline(
        message,
        failure_step="extraction",
        failure_type="invalid_json"
    )

    print("\nPIPELINE RESULT:")
    print(result)