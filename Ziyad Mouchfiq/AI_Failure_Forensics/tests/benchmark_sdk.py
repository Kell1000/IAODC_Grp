import time
import statistics
import tempfile
from pathlib import Path

import sdk.database as database

from sdk.tracer import (
    trace_step,
    start_trace,
    end_trace
)


ITERATIONS = 100
LIMIT_MS = 15


def sample_step(message):
    return {"intent": "retour"}


traced_step = trace_step(
    "extraction", 1
)(sample_step)


def main():

    original_db = database.DB_PATH

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            database.DB_PATH = (
                Path(temp_dir) / "benchmark.db"
            )

            database.init_db()

            baseline_times = []
            traced_times = []
            overheads = []

            message = (
                "Je souhaite retourner un produit. "
                "Email : client@example.com"
            )

            for _ in range(ITERATIONS):

                trace_id = start_trace(message)

                start = time.perf_counter()

                sample_step(message)

                baseline = (
                    time.perf_counter() - start
                ) * 1000

                start = time.perf_counter()

                traced_step(trace_id, message)

                traced = (
                    time.perf_counter() - start
                ) * 1000

                end_trace(trace_id, "SUCCESS")

                baseline_times.append(baseline)
                traced_times.append(traced)
                overheads.append(traced - baseline)

            average = statistics.mean(overheads)

            p95 = statistics.quantiles(
                overheads, n=100
            )[94]

            maximum = max(overheads)

            print("\n========== SDK BENCHMARK ==========")

            print("Iterations:", ITERATIONS)

            print(
                f"Average without tracing: "
                f"{statistics.mean(baseline_times):.4f} ms"
            )

            print(
                f"Average with tracing: "
                f"{statistics.mean(traced_times):.4f} ms"
            )

            print(f"Average overhead: {average:.4f} ms")
            print(f"P95 overhead: {p95:.4f} ms")
            print(f"Maximum overhead: {maximum:.4f} ms")

            print(f"Required limit: {LIMIT_MS} ms")

            if maximum < LIMIT_MS:
                print("RESULT: PASS")
            else:
                print("RESULT: FAIL")

            print("===================================")

    finally:

        database.DB_PATH = original_db


if __name__ == "__main__":
    main()