"""
forge/config.py
---------------
Centralised settings using pydantic-settings.
All values can be overridden via environment variables or a .env file.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── LLM provider ──────────────────────────────────────────────────────────
    forge_llm_provider: Literal["groq", "openai"] = "groq"
    groq_api_key: str = ""
    openai_api_key: str = ""

    forge_generator_model: str = "llama-3.3-70b-versatile"
    forge_judge_model: str = "llama-3.1-8b-instant"

    # ── Retrieval ──────────────────────────────────────────────────────────────
    forge_chroma_dir: str = ".chroma_db"
    forge_chunk_size: int = 512
    forge_chunk_overlap: int = 64
    forge_retrieval_k: int = 5

    # ── Pipeline ───────────────────────────────────────────────────────────────
    forge_max_iterations: int = 3
    forge_token_budget: int = 200_000

    # ── Misc ───────────────────────────────────────────────────────────────────
    log_level: str = "INFO"

    @property
    def project_root(self) -> Path:
        return Path(__file__).parent.parent

    @property
    def chroma_path(self) -> Path:
        p = self.project_root / self.forge_chroma_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def artifacts_dir(self) -> Path:
        p = self.project_root / "artifacts"
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
