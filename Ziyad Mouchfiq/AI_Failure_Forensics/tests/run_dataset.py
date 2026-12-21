import json
from pathlib import Path

from sdk.database import init_db, get_connection
from pipeline.runner import run_pipeline


DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "test_cases.json"
)


def main():

    init_db()

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    results = []

    print("\nSTARTING DATASET EXECUTION")
    print("Total test cases:", len(test_cases))

    for index, case in enumerate(test_cases, start=1):

        print(f"\n[{index}/{len(test_cases)}] {case['id']}")

        result = run_pipeline(
            message=case["input"],
            failure_step=case["expected_root_cause"],
            failure_type=case["failure_type"]
        )

        results.append({
            "case_id": case["id"],
            "trace_id": result["trace_id"],
            "status": result["status"]
        })

        print("Trace ID:", result["trace_id"])
        print("Status:", result["status"])

    success_count = sum(
        item["status"] == "SUCCESS"
        for item in results
    )

    failure_count = sum(
        item["status"] == "FAILURE"
        for item in results
    )

    conn = get_connection()

    try:
        total_spans = 0
        skipped_spans = 0

        for result in results:

            spans = conn.execute(
                """
                SELECT status FROM spans
                WHERE trace_id = ?
                """,
                (result["trace_id"],)
            ).fetchall()

            total_spans += len(spans)

            skipped_spans += sum(
                span["status"] == "SKIPPED"
                for span in spans
            )

    finally:
        conn.close()

    print("\n========== EXECUTION SUMMARY ==========")
    print("Total test cases:", len(test_cases))
    print("Successful executions:", success_count)
    print("Failed executions:", failure_count)
    print("Total recorded spans:", total_spans)
    print("Executed spans:", total_spans - skipped_spans)
    print("Skipped spans:", skipped_spans)
    print("=======================================")


if __name__ == "__main__":
    main()