"""Environment-backed project configuration."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

def setting(name: str, default: str) -> str:
    return os.getenv(name, default)

def project_path(name: str, default: str) -> Path:
    path = Path(setting(name, default)).expanduser()
    return path if path.is_absolute() else ROOT / path

DATABASE_URL = setting("DATABASE_URL", "sqlite:///data/midstone2.db")
FAISS_INDEX_PATH = project_path("FAISS_INDEX_PATH", "indexes/faiss.index")
FAISS_CHUNKS_PATH = project_path("FAISS_CHUNKS_PATH", "indexes/chunks.json")
LLM_BASE_URL = setting("LLM_BASE_URL", "").strip() or setting(
    "OLLAMA_BASE_URL", "").strip() or "http://localhost:11434/v1"
LLM_API_KEY = setting("LLM_API_KEY", "").strip() or "ollama"
LLM_MODEL = setting("LLM_MODEL", "").strip() or setting("OLLAMA_MODEL", "").strip() or "llama3.2:3b"

def chat_model(temperature: float = 0):
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError("Install dependencies with: python -m pip install -r requirements.txt") from exc
    return ChatOpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, model=LLM_MODEL,
                      temperature=temperature, timeout=120, max_retries=1)
