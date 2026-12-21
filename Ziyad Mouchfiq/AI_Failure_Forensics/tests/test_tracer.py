from sdk.database import init_db, get_connection
from sdk.tracer import start_trace, end_trace, trace_step


@trace_step("extraction", 1)
def extraction(message):
    return {"intent": "retour"}


def main():
    init_db()

    message = (
        "Bonjour, je souhaite retourner un produit. "
        "Mon email est client@example.com."
    )

    trace_id = start_trace(message)

    try:
        result = extraction(trace_id, message)
        end_trace(trace_id, "SUCCESS")

        print("Extraction result:", result)

    except Exception:
        end_trace(trace_id, "FAILURE")
        raise

    conn = get_connection()

    try:
        trace = conn.execute(
            "SELECT * FROM traces WHERE trace_id = ?",
            (trace_id,)
        ).fetchone()

        spans = conn.execute(
            "SELECT * FROM spans WHERE trace_id = ?",
            (trace_id,)
        ).fetchall()

        print("\nTRACE:")
        print(dict(trace))

        print("\nSPANS:")
        for span in spans:
            print(dict(span))

    finally:
        conn.close()


if __name__ == "__main__":
    main()