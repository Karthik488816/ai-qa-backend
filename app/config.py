"""Server-side configuration for the AI Q&A Backend (FastAPI + Google Gemini)."""

from functools import lru_cache
import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load .env from the ai-qa-backend project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

def _parse_origins(raw: str) -> list[str]:
    items = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return items or ["http://localhost:3000", "http://localhost:5173"]


class Settings(BaseModel):
    """Runtime settings loaded strictly from server environment variables."""

    app_title: str = "AI Q&A Backend – FastAPI + Google Gemini"
    app_version: str = "1.0.0"
    gemini_api_key: str = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip(),
        repr=False,
    )
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        or "gemini-3.5-flash-lite"
    )
    gemini_fallback_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite").strip()
        or "gemini-3.1-flash-lite"
    )
    request_timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT_SECONDS", "28.0"))
    )
    max_question_length: int = Field(
        default_factory=lambda: int(os.getenv("MAX_QUESTION_LENGTH", "2000"))
    )
    rate_limit_max_requests: int = Field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "15"))
    )
    rate_limit_window_seconds: int = Field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
    )
    cors_origins: list[str] = Field(
        default_factory=lambda: _parse_origins(
            os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173")
        )
    )

    @property
    def is_gemini_configured(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def fallback_models(self) -> list[str]:
        if (
            self.gemini_fallback_model
            and self.gemini_fallback_model != self.gemini_model
        ):
            return [self.gemini_fallback_model]
        return []


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
