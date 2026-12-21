import sqlite3
from unittest.mock import patch

from sdk.tracer import start_trace, end_trace, trace_step


@trace_step("extraction", 1)
def successful_step(message):
    return {"intent": "retour"}


@trace_step("extraction", 1)
def failing_step(message):
    raise ValueError("Original pipeline error")


def validate_resilience():
    print("=== SDK RESILIENCE VALIDATION ===")

    passed = 0

    with patch(
        "sdk.tracer.get_connection",
        side_effect=sqlite3.OperationalError(
            "Simulated database failure"
        )
    ):
        # Test 1 : le pipeline continue malgré une erreur SQLite
        trace_id = start_trace("Test resilience")

        result = successful_step(trace_id, "Retour produit")

        end_trace(trace_id, "SUCCESS")

        if result == {"intent": "retour"}:
            print("[PASS] Pipeline continues despite database failure")
            passed += 1
        else:
            print("[FAIL] Pipeline result modified")

        # Test 2 : l'exception originale reste intacte
        trace_id = start_trace("Test exception")

        try:
            failing_step(trace_id, "Test error")

        except ValueError as error:
            if str(error) == "Original pipeline error":
                print("[PASS] Original exception preserved")
                passed += 1
            else:
                print("[FAIL] Original exception modified")

        finally:
            end_trace(trace_id, "FAILURE")

    print("\n=== FINAL RESULTS ===")
    print(f"Passed tests: {passed}/2")
    print(f"Success rate: {passed / 2 * 100:.2f}%")
    print("RESILIENCE:", "PASS" if passed == 2 else "FAIL")


if __name__ == "__main__":
    validate_resilience()