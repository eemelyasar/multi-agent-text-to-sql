import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    app_name: str = "Text-to-SQL Multi-Agent System"

    groq_api_key: str = field(
        default=os.getenv("GROQ_API_KEY", ""),
        repr=False,
    )
    groq_model: str = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-120b",
    )

    database_path: Path = Path(
        os.getenv(
            "DATABASE_PATH",
            str(PROJECT_ROOT / "data" / "demo.db"),
        )
    )

    chroma_path: Path = Path(
        os.getenv(
            "CHROMA_PATH",
            str(PROJECT_ROOT / "data" / "chroma"),
        )
    )

    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    max_agent_iterations: int = 5
    query_timeout_seconds: int = 15
    llm_timeout_seconds: int = 60
    llm_max_retries: int = 0
    llm_rate_limit_retries: int = 2
    llm_rate_limit_wait_seconds: int = 60
    llm_rate_limit_max_wait_seconds: int = 120


settings = Settings()
