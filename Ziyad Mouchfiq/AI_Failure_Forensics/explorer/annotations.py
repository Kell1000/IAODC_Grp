import uuid
from datetime import datetime, timezone

from sdk.database import get_connection
from sdk.anonymizer import anonymize


VALID_STEPS = [
    "extraction",
    "context_search",
    "generation"
]


def get_annotation(trace_id):

    conn = get_connection()

    try:

        annotation = conn.execute(
            """
            SELECT *
            FROM annotations
            WHERE trace_id = ?
            """,
            (trace_id,)
        ).fetchone()

        return dict(annotation) if annotation else None

    finally:

        conn.close()


def save_annotation(
    trace_id,
    diagnosis_validated,
    corrected_root_cause,
    comment,
    expected_output
):

    if corrected_root_cause not in VALID_STEPS:

        raise ValueError("Invalid root cause.")

    if not expected_output.strip():

        raise ValueError("Expected output is required.")

    now = datetime.now(timezone.utc).isoformat()

    annotation_id = str(uuid.uuid4())

    conn = get_connection()

    try:

        conn.execute(
            """
            INSERT INTO annotations (
                annotation_id,
                trace_id,
                diagnosis_validated,
                corrected_root_cause,
                comment,
                expected_output,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT(trace_id)
            DO UPDATE SET
                diagnosis_validated =
                    excluded.diagnosis_validated,
                corrected_root_cause =
                    excluded.corrected_root_cause,
                comment = excluded.comment,
                expected_output =
                    excluded.expected_output,
                updated_at = excluded.updated_at
            """,
            (
                annotation_id,
                trace_id,
                int(diagnosis_validated),
                corrected_root_cause,
                anonymize(comment),
                anonymize(expected_output),
                now,
                now
            )
        )

        conn.commit()

    finally:

        conn.close()

    return get_annotation(trace_id)