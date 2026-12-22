"""Environment-driven endpoint configuration (no default URL or credentials)."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """OpenAI-compatible LLM endpoint settings read strictly from environment variables."""

    api_key: str
    api_base_url: str
    api_timeout: int = 120
    api_max_retries: int = 3


def resolve_settings() -> Settings:
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_ENDPOINT_URL")
    if not api_key or not base_url:
        raise RuntimeError(
            "Both LLM_API_KEY and LLM_ENDPOINT_URL must be set in the environment "
            "to query a live language model."
        )
    return Settings(api_key=api_key, api_base_url=base_url)
