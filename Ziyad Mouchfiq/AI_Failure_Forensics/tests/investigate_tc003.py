from sdk.database import get_connection
from diagnosis.engine import diagnose_trace


TRACE_ID = "fb7c9b30-a276-49d8-9c70-cbc5adbe260d"


conn = get_connection()

try:

    trace = conn.execute(
        """
        SELECT *
        FROM traces
        WHERE trace_id = ?
        """,
        (TRACE_ID,)
    ).fetchone()

    print("\n========== TRACE TC003 ==========")

    print(dict(trace))

    spans = conn.execute(
        """
        SELECT *
        FROM spans
        WHERE trace_id = ?
        ORDER BY step_order
        """,
        (TRACE_ID,)
    ).fetchall()

    for span in spans:

        print("\n----------------------------")

        print("STEP:", span["step_name"])
        print("INPUT:", span["input"])
        print("OUTPUT:", span["output"])
        print("STATUS:", span["status"])
        print("ERROR:", span["error"])

finally:

    conn.close()


print("\n========== DIAGNOSIS ==========")

print(diagnose_trace(TRACE_ID))