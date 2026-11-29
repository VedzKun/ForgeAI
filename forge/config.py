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

    forge_generator_model: str = "openai/gpt-oss-120b"
    forge_judge_model: str = "openai/gpt-oss-20b"

    # ── Retrieval ──────────────────────────────────────────────────────────────
    forge_chroma_dir: str = ".chroma_db"
    forge_chunk_size: int = 512
    forge_chunk_overlap: int = 64
    forge_retrieval_k: int = 5

    # ── Pipeline ───────────────────────────────────────────────────────────────
    forge_max_iterations: int = 3
    forge_token_budget: int = 600_000

    # ── Misc ───────────────────────────────────────────────────────────────────
    log_level: str = "INFO"

    def refresh_from_env(self) -> None:
        """Reload mutable settings from environment variables (useful in UI reruns)."""
        import os

        if val := os.environ.get("GROQ_API_KEY"):
            self.groq_api_key = val
        if val := os.environ.get("OPENAI_API_KEY"):
            self.openai_api_key = val
        if val := os.environ.get("FORGE_LLM_PROVIDER"):
            self.forge_llm_provider = val  # type: ignore[assignment]
        if val := os.environ.get("FORGE_GENERATOR_MODEL"):
            self.forge_generator_model = val
        if val := os.environ.get("FORGE_JUDGE_MODEL"):
            self.forge_judge_model = val
        if val := os.environ.get("FORGE_MAX_ITERATIONS"):
            self.forge_max_iterations = int(val)
        if val := os.environ.get("FORGE_TOKEN_BUDGET"):
            self.forge_token_budget = int(val)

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
