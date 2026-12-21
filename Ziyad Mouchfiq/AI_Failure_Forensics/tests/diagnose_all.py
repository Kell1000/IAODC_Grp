from sdk.database import get_connection
from diagnosis.engine import save_diagnosis


def main():

    conn = get_connection()

    try:

        traces = conn.execute(
            """
            SELECT trace_id FROM traces
            WHERE status IN ('SUCCESS', 'FAILURE')
            """
        ).fetchall()

    finally:
        conn.close()

    anomalies = 0
    normal = 0
    incomplete = 0

    print("\n========== AUTOMATIC DIAGNOSIS ==========")

    for trace in traces:

        result = save_diagnosis(trace["trace_id"])

        if result["status"] == "ANOMALY_DETECTED":
            anomalies += 1

        elif result["status"] == "NO_ANOMALY":
            normal += 1

        else:
            incomplete += 1

        print(
            result["trace_id"],
            "|",
            result["status"],
            "|",
            result["root_cause"]
        )

    print("\n========== DIAGNOSIS SUMMARY ==========")

    print("Total traces:", len(traces))
    print("Anomalies detected:", anomalies)
    print("No anomaly detected:", normal)
    print("Incomplete traces:", incomplete)

    print("=======================================")


if __name__ == "__main__":
    main()