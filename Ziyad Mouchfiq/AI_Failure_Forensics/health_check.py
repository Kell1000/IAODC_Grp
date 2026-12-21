import ollama

from config import OLLAMA_HOST, OLLAMA_MODEL
from sdk.database import get_connection


def check_database():
    try:
        conn = get_connection()

        try:
            conn.execute("SELECT 1").fetchone()
        finally:
            conn.close()

        print("[PASS] SQLite database")
        return True

    except Exception as error:
        print(f"[FAIL] SQLite: {error}")
        return False


def check_ollama():
    try:
        client = ollama.Client(host=OLLAMA_HOST)
        client.list()

        print("[PASS] Ollama connection")
        return True

    except Exception as error:
        print(f"[FAIL] Ollama: {error}")
        return False


def check_model():
    try:
        client = ollama.Client(host=OLLAMA_HOST)
        client.show(OLLAMA_MODEL)

        print(f"[PASS] Model: {OLLAMA_MODEL}")
        return True

    except Exception as error:
        print(f"[FAIL] Model: {error}")
        return False


def main():
    print("=== AI FAILURE FORENSICS HEALTH CHECK ===\n")

    results = [
        check_database(),
        check_ollama(),
        check_model()
    ]

    passed = sum(results)

    print("\n=== FINAL RESULTS ===")
    print(f"Checks passed: {passed}/{len(results)}")

    if all(results):
        print("SYSTEM STATUS: READY")
        return 0

    print("SYSTEM STATUS: NOT READY")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())