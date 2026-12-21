import json
from pathlib import Path

from sdk.database import get_connection


ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT_DIR / "data" / "test_cases.json"

FIRST_TRACE_ID = "b1ac6086-5e3f-487a-93e5-97ddffb685cb"

LAST_TRACE_ID = "23c15bbf-aa9e-4509-afd6-42c94133cf01"

EXPECTED_STEPS = [
    "extraction",
    "context_search",
    "generation"
]


def main():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        cases = json.load(file)

    conn = get_connection()

    try:

        traces = conn.execute(
            """
            SELECT *
            FROM traces
            WHERE start_time BETWEEN
                (SELECT start_time FROM traces
                 WHERE trace_id = ?)
            AND
                (SELECT start_time FROM traces
                 WHERE trace_id = ?)
            ORDER BY start_time
            """,
            (FIRST_TRACE_ID, LAST_TRACE_ID)
        ).fetchall()

        complete_traces = 0
        total_spans = 0
        executed_spans = 0
        skipped_spans = 0
        failed_spans = 0
        captured_exceptions = 0

        print("\n========== TRACE VALIDATION ==========")

        for trace in traces:

            spans = conn.execute(
                """
                SELECT *
                FROM spans
                WHERE trace_id = ?
                ORDER BY step_order
                """,
                (trace["trace_id"],)
            ).fetchall()

            total_spans += len(spans)

            valid = (
                len(spans) == 3
                and trace["end_time"] is not None
                and trace["status"] in ["SUCCESS", "FAILURE"]
                and [s["step_name"] for s in spans]
                == EXPECTED_STEPS
                and [s["step_order"] for s in spans]
                == [1, 2, 3]
            )

            for span in spans:

                if span["status"] == "SKIPPED":

                    skipped_spans += 1

                else:

                    executed_spans += 1

                if span["status"] == "FAILURE":

                    failed_spans += 1

                    if span["error"]:
                        captured_exceptions += 1
                    else:
                        valid = False

                if (
                    not span["start_time"]
                    or not span["end_time"]
                    or span["duration_ms"] is None
                    or span["duration_ms"] < 0
                    or span["end_time"] < span["start_time"]
                ):
                    valid = False

            if valid:
                complete_traces += 1

            result = "PASS" if valid else "FAIL"

            print(trace["trace_id"], "|", result)

        capture_rate = (
            complete_traces / len(cases) * 100
        )

        print("\n========== VALIDATION SUMMARY ==========")

        print("Expected traces:", len(cases))
        print("Recorded traces:", len(traces))
        print("Complete traces:", complete_traces)
        print("Total recorded spans:", total_spans)
        print("Executed spans:", executed_spans)
        print("Skipped spans:", skipped_spans)
        print("Failed spans:", failed_spans)
        print("Captured exceptions:", captured_exceptions)

        print(f"Trace capture rate: {capture_rate:.2f}%")

        if (
            len(traces) == len(cases)
            and complete_traces == len(cases)
            and total_spans >= 90
            and failed_spans == captured_exceptions
            and failed_spans > 0
        ):
            print("RESULT: PASS")

        else:
            print("RESULT: FAIL")

        print("========================================")

    finally:

        conn.close()


if __name__ == "__main__":
    main()