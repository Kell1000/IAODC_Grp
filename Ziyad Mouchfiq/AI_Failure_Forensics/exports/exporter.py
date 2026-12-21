
import json
import csv
from pathlib import Path

from sdk.database import get_connection
from sdk.anonymizer import anonymize


EXPORT_DIR = (
    Path(__file__).resolve().parent
)


def load_evaluation_dataset():

    conn = get_connection()

    try:

        rows = conn.execute(
            """
            SELECT
                t.trace_id,
                t.input,
                t.root_cause AS automatic_root_cause,
                a.corrected_root_cause,
                a.diagnosis_validated,
                a.comment,
                a.expected_output,
                a.updated_at
            FROM annotations a
            JOIN traces t
                ON a.trace_id = t.trace_id
            ORDER BY a.created_at
            """
        ).fetchall()

    finally:

        conn.close()

    dataset = []

    for row in rows:

        record = dict(row)

        record["input"] = json.loads(record["input"])

        record["diagnosis_validated"] = bool(
            record["diagnosis_validated"]
        )

        dataset.append(anonymize(record))

    return dataset


def export_jsonl():

    dataset = load_evaluation_dataset()

    EXPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = EXPORT_DIR / "eval_dataset.jsonl"

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:

        for record in dataset:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    return file_path, len(dataset)


def export_csv():

    dataset = load_evaluation_dataset()

    EXPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = EXPORT_DIR / "eval_dataset.csv"

    fields = [
        "trace_id",
        "input",
        "automatic_root_cause",
        "corrected_root_cause",
        "diagnosis_validated",
        "comment",
        "expected_output",
        "updated_at"
    ]

    with open(
        file_path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(dataset)

    return file_path, len(dataset)


if __name__ == "__main__":

    jsonl_path, jsonl_count = export_jsonl()

    csv_path, csv_count = export_csv()

    print("JSONL export:", jsonl_path)
    print("JSONL records:", jsonl_count)

    print("CSV export:", csv_path)
    print("CSV records:", csv_count)
