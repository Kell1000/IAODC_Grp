import json
import csv
from pathlib import Path

from exports.exporter import export_jsonl, export_csv


ROOT_DIR = Path(__file__).resolve().parent.parent

JSONL_PATH = ROOT_DIR / "exports" / "eval_dataset.jsonl"

CSV_PATH = ROOT_DIR / "exports" / "eval_dataset.csv"


def main():

    # Export twice to test duplicate prevention

    for _ in range(2):

        export_jsonl()
        export_csv()

    with open(JSONL_PATH, "r", encoding="utf-8") as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    required_fields = [
        "trace_id",
        "input",
        "corrected_root_cause",
        "expected_output"
    ]

    valid_records = 0

    for record in records:

        if all(
            field in record and record[field]
            for field in required_fields
        ):

            valid_records += 1

    trace_ids = [
        record["trace_id"]
        for record in records
    ]

    duplicates = len(trace_ids) - len(set(trace_ids))

    with open(
        CSV_PATH,
        "r",
        encoding="utf-8-sig"
    ) as file:

        csv_records = list(csv.DictReader(file))

    validity = (
        valid_records / len(records) * 100
        if records
        else 0
    )

    print("\n========== EXPORT VALIDATION ==========")

    print("JSONL records:", len(records))

    print("CSV records:", len(csv_records))

    print("Valid records:", valid_records)

    print(f"Dataset validity: {validity:.2f}%")

    print("Duplicate records:", duplicates)

    if (
        validity == 100
        and duplicates == 0
        and len(records) == len(csv_records)
    ):

        print("RESULT: PASS")

    else:

        print("RESULT: FAIL")

    print("=======================================")


if __name__ == "__main__":

    main()