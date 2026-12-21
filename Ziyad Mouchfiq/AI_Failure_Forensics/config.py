import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

OLLAMA_HOST = os.getenv(
    "OLLAMA_HOST", "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL", "llama3.2:1b"
)

DB_PATH = BASE_DIR / os.getenv(
    "DB_PATH", "data/forensics.db"
)

STREAMLIT_SERVER_PORT = int(
    os.getenv("STREAMLIT_SERVER_PORT", "8501")
)


if __name__ == "__main__":
    print("=== PROJECT CONFIGURATION ===")
    print(f"Ollama host: {OLLAMA_HOST}")
    print(f"Ollama model: {OLLAMA_MODEL}")
    print(f"Database: {DB_PATH}")
    print(f"Streamlit port: {STREAMLIT_SERVER_PORT}")