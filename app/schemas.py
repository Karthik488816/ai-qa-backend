"""Pydantic v2 request, response, and Gemini structured-output schemas."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ConversationTurn(BaseModel):
    """Single sanitized prior turn supplied for session context."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    text: str = Field(..., min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def validate_non_blank_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation turn text cannot be empty.")
        return cleaned


class AskRequest(BaseModel):
    """Incoming request body for POST /api/ask."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        description="User question submitted to the AI Q&A Assistant.",
    )
    history: list[ConversationTurn] = Field(
        default_factory=list,
        max_length=6,
        description="Optional prior session turns for contextual follow-up answers.",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty or whitespace only.")
        if len(cleaned) > 2000:
            raise ValueError("Question exceeds the maximum length of 2000 characters.")
        return cleaned


class StructuredGeminiPayload(BaseModel):
    """Schema enforced on and validated against Gemini's JSON response."""

    model_config = ConfigDict(extra="ignore")

    answer: str = Field(..., min_length=1, max_length=8000)
    summary: str = Field(..., min_length=1, max_length=500)
    keyPoints: list[str] = Field(default_factory=list, max_length=6)
    followUpQuestions: list[str] = Field(default_factory=list, max_length=4)

    @field_validator("answer", "summary")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("AI response field must not be blank.")
        return cleaned

    @field_validator("keyPoints", "followUpQuestions")
    @classmethod
    def clean_string_list(cls, items: list[str]) -> list[str]:
        return [item.strip() for item in items if isinstance(item, str) and item.strip()]


class TokenUsage(BaseModel):
    """Optional token usage reported by Gemini."""

    inputTokens: int | None = None
    outputTokens: int | None = None
    totalTokens: int | None = None


class AskResponse(BaseModel):
    """Validated JSON response returned by POST /api/ask."""

    requestId: str
    question: str
    answer: str
    summary: str
    keyPoints: list[str]
    followUpQuestions: list[str]
    modelUsed: str
    latencyMs: int
    tokenUsage: TokenUsage | None = None


class HealthResponse(BaseModel):
    """Response model for GET /api/health."""

    ok: bool
    status: Literal["healthy"]
    service: str
    version: str
    timestamp: str


class RateLimitConfig(BaseModel):
    """Public rate-limit metadata."""

    maxRequests: int
    windowSeconds: int


class ModelsResponse(BaseModel):
    """Public configuration summary for GET /api/models (never contains secrets)."""

    provider: str
    configured: bool
    primaryModel: str
    fallbackModels: list[str]
    timeoutSeconds: float
    maxQuestionLength: int
    rateLimit: RateLimitConfig


class ErrorResponse(BaseModel):
    """Safe structured error envelope."""

    error: str
    errorCategory: str
    requestId: str
    retryAfterSeconds: int | None = None
