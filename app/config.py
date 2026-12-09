"""Configuración centralizada (12-factor: todo por variables de entorno)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # "fake" = LLM simulado y determinista (sin API key). "anthropic" = Claude real.
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "fake"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-haiku-5-5"))
    llm_max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "800")))
    llm_timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "30")))
    llm_max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "2")))
    max_tool_iterations: int = field(default_factory=lambda: int(os.getenv("MAX_TOOL_ITERATIONS", "3")))

    docs_dir: Path = field(default_factory=lambda: Path(os.getenv("DOCS_DIR", BASE_DIR / "data" / "docs")))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "3")))
    min_retrieval_score: float = field(default_factory=lambda: float(os.getenv("MIN_RETRIEVAL_SCORE", "1.0")))

    max_input_chars: int = field(default_factory=lambda: int(os.getenv("MAX_INPUT_CHARS", "1000")))

    # Precios referenciales USD por millón de tokens, solo para estimar costo en logs.
    price_in_per_mtok: float = field(default_factory=lambda: float(os.getenv("PRICE_IN_PER_MTOK", "1.0")))
    price_out_per_mtok: float = field(default_factory=lambda: float(os.getenv("PRICE_OUT_PER_MTOK", "5.0")))


def get_settings() -> Settings:
    return Settings()
