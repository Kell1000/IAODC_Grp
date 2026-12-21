import tempfile
from pathlib import Path

import sdk.database as database

from sdk.tracer import (
    start_trace,
    end_trace,
    trace_step
)


SENSITIVE_VALUES = [
    "client@example.com",
    "0612345678",
    "AB123456",
    "CMD-98765"
]

EXPECTED_MASKS = [
    "[EMAIL]",
    "[PHONE]",
    "[ID]",
    "[ORDER_ID]"
]

MESSAGE = (
    "Email : client@example.com, "
    "Téléphone : 0612345678, "
    "CIN : AB123456, "
    "Commande : CMD-98765"
)


@trace_step("extraction", 1)
def successful_step(message):

    return {"message": message}


@trace_step("context_search", 2)
def failing_step(message):

    raise ValueError(message)


def main():

    original_db = database.DB_PATH

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            database.DB_PATH = (
                Path(temp_dir) / "anonymization.db"
            )

            database.init_db()

            trace_id = start_trace(MESSAGE)

            successful_step(trace_id, MESSAGE)

            try:

                failing_step(trace_id, MESSAGE)

            except ValueError:

                end_trace(trace_id, "FAILURE")

            conn = database.get_connection()

            try:

                trace = conn.execute(
                    """
                    SELECT *
                    FROM traces
                    WHERE trace_id = ?
                    """,
                    (trace_id,)
                ).fetchone()

                spans = conn.execute(
                    """
                    SELECT *
                    FROM spans
                    WHERE trace_id = ?
                    ORDER BY step_order
                    """,
                    (trace_id,)
                ).fetchall()

                fields = {
                    "Trace input": trace["input"],
                    "Span input": spans[0]["input"],
                    "Span output": spans[0]["output"],
                    "Exception input": spans[1]["input"],
                    "Exception message": spans[1]["error"]
                }

                passed = 0

                print(
                    "\n========== ANONYMIZATION VALIDATION =========="
                )

                for name, content in fields.items():

                    no_sensitive_data = all(
                        value not in content
                        for value in SENSITIVE_VALUES
                    )

                    masks_present = all(
                        mask in content
                        for mask in EXPECTED_MASKS
                    )

                    valid = (
                        no_sensitive_data
                        and masks_present
                    )

                    if valid:
                        passed += 1

                    print("\nFIELD:", name)
                    print("STORED VALUE:", content)

                    print(
                        "RESULT:",
                        "PASS" if valid else "FAIL"
                    )

                print("\n========== SUMMARY ==========")

                print("Fields tested:", len(fields))
                print("Fields passed:", passed)

                accuracy = passed / len(fields) * 100

                print(
                    f"Anonymization success rate: "
                    f"{accuracy:.2f}%"
                )

                if passed == len(fields):

                    print("RESULT: PASS")

                else:

                    print("RESULT: FAIL")

                print("=============================")

            finally:

                conn.close()

    finally:

        database.DB_PATH = original_db


if __name__ == "__main__":
    main()