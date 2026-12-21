
import sqlite3
from config import DB_PATH


def get_connection():

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")

    return conn


def init_db():

    conn = get_connection()

    try:

        conn.execute("PRAGMA journal_mode = WAL")

        conn.executescript("""
            CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY,
                input TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                status TEXT NOT NULL,
                root_cause TEXT
            );

            CREATE TABLE IF NOT EXISTS spans (
                span_id TEXT PRIMARY KEY,
                trace_id TEXT NOT NULL,
                step_name TEXT NOT NULL,
                step_order INTEGER NOT NULL,
                input TEXT,
                output TEXT,
                start_time TEXT NOT NULL,
                end_time TEXT,
                duration_ms REAL,
                error TEXT,
                status TEXT NOT NULL,

                FOREIGN KEY (trace_id)
                    REFERENCES traces(trace_id),

                UNIQUE (trace_id, step_order)
            );

            CREATE TABLE IF NOT EXISTS annotations (
                annotation_id TEXT PRIMARY KEY,
                trace_id TEXT NOT NULL UNIQUE,
                diagnosis_validated INTEGER NOT NULL
                    CHECK (diagnosis_validated IN (0, 1)),
                corrected_root_cause TEXT NOT NULL
                    CHECK (corrected_root_cause IN (
                        'extraction',
                        'context_search',
                        'generation'
                    )),
                comment TEXT,
                expected_output TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,

                FOREIGN KEY (trace_id)
                    REFERENCES traces(trace_id)
            );
        """)

        conn.commit()

    finally:

        conn.close()

    print("Database initialized successfully.")


if __name__ == "__main__":

    init_db()
