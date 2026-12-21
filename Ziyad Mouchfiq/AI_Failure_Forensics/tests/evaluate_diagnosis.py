import json
from pathlib import Path

from diagnosis.engine import diagnose_trace


DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "test_cases.json"
)


TRACE_IDS = {
    "TC019": "cc5239ff-65b5-45fc-866b-a412889152f4",
    "TC020": "52bc7e9f-6781-4443-a2fa-e56784fbf5c1",
    "TC021": "961fc27b-34a1-44e0-aedb-bfd86bd7a176",
    "TC022": "e82e5fc6-ee0e-4d2e-8e72-b4694d7b9640",
    "TC023": "6a333db0-2431-4ab0-bf8d-ce5a1002643a",
    "TC024": "f9eb6b35-06a0-45dd-a17b-e4f837b7db4b",
    "TC025": "893c1c66-fb36-402f-a3c8-04642b64fc9e",
    "TC026": "3eaf155b-e733-4eb7-8504-e7991affcd72",
    "TC027": "c6c38f28-37a8-42a0-b984-a97afc3ed753",
    "TC028": "90c2b631-1784-46d1-9a33-bcbdcac5bade",
    "TC029": "b5f1722c-09f3-4c35-bbdb-1c4c0a691d31",
    "TC030": "23c15bbf-aa9e-4509-afd6-42c94133cf01"
}


def main():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        test_cases = json.load(file)

    failure_cases = [
        case for case in test_cases
        if case["expected_root_cause"] is not None
    ]

    correct_root_causes = 0
    correct_anomalies = 0

    print("\n========== DIAGNOSTIC EVALUATION ==========")

    for case in failure_cases:

        trace_id = TRACE_IDS[case["id"]]

        result = diagnose_trace(trace_id)

        expected_root = case["expected_root_cause"]
        detected_root = result["root_cause"]

        expected_anomaly = case["failure_type"]
        detected_anomaly = result["anomaly"]

        root_correct = expected_root == detected_root
        anomaly_correct = expected_anomaly == detected_anomaly

        if root_correct:
            correct_root_causes += 1

        if anomaly_correct:
            correct_anomalies += 1

        print(f"\nCASE: {case['id']}")
        print("Expected root cause:", expected_root)
        print("Detected root cause:", detected_root)
        print("Expected anomaly:", expected_anomaly)
        print("Detected anomaly:", detected_anomaly)
        print("Root cause result:", "PASS" if root_correct else "FAIL")
        print("Anomaly result:", "PASS" if anomaly_correct else "FAIL")

    total = len(failure_cases)

    root_accuracy = correct_root_causes / total * 100
    anomaly_accuracy = correct_anomalies / total * 100

    print("\n========== EVALUATION SUMMARY ==========")

    print("Total failure cases:", total)
    print("Correct root causes:", correct_root_causes)
    print("Correct anomalies:", correct_anomalies)
    print(f"Root cause accuracy: {root_accuracy:.2f}%")
    print(f"Anomaly accuracy: {anomaly_accuracy:.2f}%")

    print(
        "85% accuracy requirement:",
        "PASS" if root_accuracy >= 85 else "FAIL"
    )

    print("========================================")


if __name__ == "__main__":
    main()