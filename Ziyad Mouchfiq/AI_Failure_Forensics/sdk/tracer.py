import json
import uuid
import time
import traceback
import logging

from datetime import datetime, timezone
from functools import wraps
from threading import local

from sdk.database import get_connection
from sdk.anonymizer import anonymize


logger = logging.getLogger(__name__)

# Connections are isolated by thread
_thread_state = local()


def get_active_connections():

    if not hasattr(_thread_state, "connections"):
        _thread_state.connections = {}

    return _thread_state.connections


def timestamp():

    return datetime.now(timezone.utc).isoformat()


def serialize(data):

    return json.dumps(
        anonymize(data),
        ensure_ascii=False,
        default=str
    )


def execute_query(query, parameters, trace_id):

    conn = None

    try:

        connections = get_active_connections()

        conn = connections.get(trace_id)

        if conn is None:

            conn = get_connection()

            connections[trace_id] = conn

        conn.execute(query, parameters)

        conn.commit()

    except Exception:

        logger.error("Tracing database operation failed.")

        if conn is not None:

            try:
                conn.rollback()

            except Exception:
                logger.error("Database rollback failed.")

            close_trace_connection(trace_id)


def close_trace_connection(trace_id):

    connections = get_active_connections()

    conn = connections.pop(trace_id, None)

    if conn is not None:

        try:
            conn.close()

        except Exception:
            logger.error("Database connection close failed.")


def start_trace(user_input):

    trace_id = str(uuid.uuid4())

    try:

        execute_query(
            """
            INSERT INTO traces
            (trace_id, input, start_time, status)
            VALUES (?, ?, ?, ?)
            """,
            (
                trace_id,
                serialize(user_input),
                timestamp(),
                "RUNNING"
            ),
            trace_id
        )

    except Exception:

        logger.error("Trace initialization failed.")

        close_trace_connection(trace_id)

    return trace_id


def end_trace(trace_id, status):

    try:

        execute_query(
            """
            UPDATE traces
            SET end_time = ?, status = ?
            WHERE trace_id = ?
            """,
            (timestamp(), status, trace_id),
            trace_id
        )

    finally:

        close_trace_connection(trace_id)


def trace_step(step_name, step_order):

    def decorator(func):

        @wraps(func)
        def wrapper(trace_id, *args, **kwargs):

            span_id = str(uuid.uuid4())

            start_time = timestamp()

            start = time.perf_counter()

            output = None
            error = None
            status = "SUCCESS"

            try:

                output = func(*args, **kwargs)

                return output

            except Exception:

                status = "FAILURE"

                error = traceback.format_exc()

                raise

            finally:

                duration = (
                    time.perf_counter() - start
                ) * 1000

                try:

                    execute_query(
                        """
                        INSERT INTO spans (
                            span_id,
                            trace_id,
                            step_name,
                            step_order,
                            input,
                            output,
                            start_time,
                            end_time,
                            duration_ms,
                            error,
                            status
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            span_id,
                            trace_id,
                            step_name,
                            step_order,
                            serialize({
                                "args": list(args),
                                "kwargs": kwargs
                            }),
                            serialize(output),
                            start_time,
                            timestamp(),
                            duration,
                            anonymize(error),
                            status
                        ),
                        trace_id
                    )

                except Exception:

                    logger.error("Span recording failed.")

        return wrapper

    return decorator


def record_skipped_span(trace_id, step_name, step_order):

    now = timestamp()

    execute_query(
        """
        INSERT INTO spans (
            span_id,
            trace_id,
            step_name,
            step_order,
            input,
            output,
            start_time,
            end_time,
            duration_ms,
            error,
            status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(uuid.uuid4()),
            trace_id,
            step_name,
            step_order,
            None,
            None,
            now,
            now,
            0.0,
            None,
            "SKIPPED"
        ),
        trace_id
    )