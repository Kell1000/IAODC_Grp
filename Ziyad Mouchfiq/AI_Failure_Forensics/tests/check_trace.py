from sdk.database import get_connection

conn = get_connection()

try:
    trace = conn.execute("""
        SELECT * FROM traces
        ORDER BY start_time DESC
        LIMIT 1
    """).fetchone()

    print("\nTRACE:")
    print(dict(trace))

    spans = conn.execute("""
        SELECT * FROM spans
        WHERE trace_id = ?
        ORDER BY step_order
    """, (trace["trace_id"],)).fetchall()

    print("\nNUMBER OF SPANS:", len(spans))

    for span in spans:
        print("\n----------------------------")
        print("STEP:", span["step_name"])
        print("ORDER:", span["step_order"])
        print("INPUT:", span["input"])
        print("OUTPUT:", span["output"])
        print("DURATION:", span["duration_ms"], "ms")
        print("STATUS:", span["status"])
        print("ERROR:", span["error"])

finally:
    conn.close()