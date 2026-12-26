from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://clausecheck:clausecheck_dev@localhost:5432/clausecheck",
    )
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    embed_dim: int = int(os.getenv("EMBED_DIM", "384"))
    rerank_model: str = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    prompt_version: str = os.getenv("PROMPT_VERSION", "v1")
    # Bounds PyTorch/OpenMP CPU threads (keeps RAM/contention low on 16 GB laptops).
    cpu_threads: int = int(os.getenv("CPU_THREADS", "2"))


settings = Settings()
