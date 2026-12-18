"""Google Gemini SDK integration service with async timeouts, validation, and safe errors."""

import asyncio
import json
import re
import time
from typing import Any, Callable
import uuid

from google import genai
from google.genai import types
from pydantic import ValidationError

from .config import Settings
from .schemas import (
    AskRequest,
    AskResponse,
    StructuredGeminiPayload,
    TokenUsage,
)


class GeminiServiceError(Exception):
    """Typed service error mapped to clean HTTP responses without exposing internals."""

    def __init__(
        self,
        message: str,
        status_code: int,
        error_category: str,
        retry_after_seconds: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_category = error_category
        self.retry_after_seconds = retry_after_seconds


SYSTEM_INSTRUCTION = (
    "You are AI Q&A Assistant, a precise technical and general knowledge assistant. "
    "Answer the user's question clearly, accurately, and concisely in clean Markdown. "
    "Return valid JSON matching the requested schema with: "
    "'answer' (a thorough, well-formatted answer), "
    "'summary' (a 1-sentence executive takeaway), "
    "'keyPoints' (2 to 5 concise takeaways), and "
    "'followUpQuestions' (2 to 3 helpful next questions). "
    "Never invent credentials, URLs, or fake verification claims."
)


def _strip_markdown_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text

    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        collected = [
            getattr(part, "text", "")
            for part in parts
            if isinstance(getattr(part, "text", None), str)
        ]
        joined = "".join(collected).strip()
        if joined:
            return joined
    return ""


def _extract_token_usage(response: Any) -> TokenUsage | None:
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return None
    prompt_tokens = getattr(usage, "prompt_token_count", None)
    output_tokens = getattr(usage, "candidates_token_count", None)
    total_tokens = getattr(usage, "total_token_count", None)
    if prompt_tokens is None and output_tokens is None and total_tokens is None:
        return None
    return TokenUsage(
        inputTokens=prompt_tokens,
        outputTokens=output_tokens,
        totalTokens=total_tokens,
    )


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    msg = str(exc)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return 429
    if "504" in msg or "DEADLINE_EXCEEDED" in msg:
        return 504
    if "503" in msg or "UNAVAILABLE" in msg:
        return 503
    if "502" in msg or "BAD_GATEWAY" in msg:
        return 502
    if "500" in msg or "INTERNAL" in msg:
        return 500
    if "401" in msg or "UNAUTHENTICATED" in msg:
        return 401
    if "403" in msg or "PERMISSION_DENIED" in msg:
        return 403
    if "400" in msg or "INVALID_ARGUMENT" in msg:
        return 400
    return None


def classify_upstream_exception(exc: Exception) -> GeminiServiceError:
    """Map Gemini SDK / network exceptions to safe, actionable HTTP errors."""
    if isinstance(exc, GeminiServiceError):
        return exc

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return GeminiServiceError(
            message="The AI model timed out before completing the response. Please retry shortly.",
            status_code=504,
            error_category="timeout",
            retry_after_seconds=10,
        )

    msg_lower = str(exc).lower()
    status = _extract_status_code(exc)

    if "api_key_invalid" in msg_lower or "api key not valid" in msg_lower or status == 401:
        return GeminiServiceError(
            message="Server Gemini credentials were rejected. Verify GEMINI_API_KEY configuration.",
            status_code=401,
            error_category="auth_error",
        )

    if status == 403 or "permission_denied" in msg_lower:
        return GeminiServiceError(
            message="Gemini API access was denied for the configured server credentials.",
            status_code=403,
            error_category="permission_denied",
        )

    if status == 429 or "quota" in msg_lower or "rate limit" in msg_lower:
        return GeminiServiceError(
            message="Gemini API quota or rate limit exceeded. Please wait a moment and try again.",
            status_code=429,
            error_category="quota_exceeded",
            retry_after_seconds=30,
        )

    if status == 400:
        return GeminiServiceError(
            message="The request could not be processed by Gemini due to invalid parameters.",
            status_code=400,
            error_category="invalid_request",
        )

    if status == 504 or "timed out" in msg_lower or "timeout" in msg_lower:
        return GeminiServiceError(
            message="The AI model timed out before completing the response. Please retry shortly.",
            status_code=504,
            error_category="timeout",
            retry_after_seconds=10,
        )

    if status == 503 or "overloaded" in msg_lower or "unavailable" in msg_lower:
        return GeminiServiceError(
            message="The Gemini service is temporarily unavailable due to high demand. Please retry.",
            status_code=503,
            error_category="service_unavailable",
            retry_after_seconds=15,
        )

    if status == 500:
        return GeminiServiceError(
            message="Gemini encountered an internal upstream error. Please try again shortly.",
            status_code=500,
            error_category="upstream_500",
            retry_after_seconds=10,
        )

    return GeminiServiceError(
        message="Unable to generate an answer right now due to an upstream AI service failure.",
        status_code=502,
        error_category="upstream_error",
    )


def default_client_factory(api_key: str) -> Any:
    """Create official Google Gen AI SDK client using server-side credentials."""
    return genai.Client(api_key=api_key)


class GeminiQAService:
    """Handles validated Q&A generation using Google Gemini."""

    def __init__(
        self,
        settings: Settings,
        client_factory: Callable[[str], Any] = default_client_factory,
    ) -> None:
        self._settings = settings
        self._client_factory = client_factory

    def _build_prompt(self, payload: AskRequest) -> str:
        if not payload.history:
            return payload.question

        turns = []
        for turn in payload.history[-6:]:
            speaker = "User" if turn.role == "user" else "Assistant"
            turns.append(f"{speaker}: {turn.text}")
        history_block = "\n".join(turns)
        return (
            "Previous conversation context:\n"
            f"{history_block}\n\n"
            f"Current question:\n{payload.question}"
        )

    async def _invoke_model(
        self,
        client: Any,
        model_name: str,
        prompt: str,
        attempt_timeout: float,
    ) -> Any:
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=StructuredGeminiPayload,
        )
        return await asyncio.wait_for(
            client.aio.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            ),
            timeout=attempt_timeout,
        )

    async def ask(self, payload: AskRequest) -> AskResponse:
        request_id = f"qa-{uuid.uuid4().hex[:12]}"
        if not self._settings.is_gemini_configured:
            raise GeminiServiceError(
                message="GEMINI_API_KEY is not configured on the server. Set GEMINI_API_KEY in server environment variables.",
                status_code=503,
                error_category="missing_api_key",
            )

        client = self._client_factory(self._settings.gemini_api_key)
        prompt = self._build_prompt(payload)
        candidate_models = [self._settings.gemini_model, *self._settings.fallback_models][:2]

        started = time.perf_counter()
        total_budget = max(0.05, float(self._settings.request_timeout_seconds))
        per_attempt_cap = min(total_budget, 12.5)
        min_remaining_budget = min(2.5, total_budget * 0.25)
        max_transient_retries = 2
        base_backoff_sec = 0.35
        deadline = started + total_budget

        raw_response: Any = None
        used_model = candidate_models[0]
        primary_error: GeminiServiceError | None = None
        last_error: GeminiServiceError | None = None

        for model_idx, model_name in enumerate(candidate_models):
            remaining_before_model = deadline - time.perf_counter()
            if model_idx > 0 and remaining_before_model < min_remaining_budget:
                break

            used_model = model_name
            max_attempts_for_model = (max_transient_retries + 1) if model_idx == 0 else 1
            for retry_idx in range(max_attempts_for_model):
                remaining = deadline - time.perf_counter()
                if retry_idx > 0 and remaining < min_remaining_budget:
                    break

                attempt_timeout = max(0.01, min(per_attempt_cap, remaining))
                try:
                    raw_response = await self._invoke_model(
                        client, model_name, prompt, attempt_timeout
                    )
                    last_error = None
                    break
                except Exception as exc:  # noqa: BLE001
                    mapped = classify_upstream_exception(exc)
                    last_error = mapped
                    if model_idx == 0 and retry_idx == 0:
                        primary_error = mapped

                    if mapped.error_category in {
                        "missing_api_key",
                        "auth_error",
                        "permission_denied",
                        "invalid_request",
                    }:
                        raise mapped from exc

                    # Never retry 429 quota or timeouts on the same model
                    is_transient = mapped.error_category in {
                        "service_unavailable",
                        "upstream_500",
                        "upstream_error",
                    }
                    if not is_transient:
                        break

                    if retry_idx < max_attempts_for_model - 1:
                        delay_sec = base_backoff_sec * (2**retry_idx)
                        if (deadline - time.perf_counter()) - delay_sec < min_remaining_budget:
                            break
                        await asyncio.sleep(delay_sec)

            if raw_response is not None and last_error is None:
                break

        if last_error is not None or raw_response is None:
            if (
                primary_error is not None
                and last_error is not None
                and last_error.error_category == "quota_exceeded"
                and primary_error.error_category in {"timeout", "service_unavailable"}
            ):
                raise primary_error
            raise (last_error or GeminiServiceError(
                message="No AI model was able to complete the request.",
                status_code=503,
                error_category="service_unavailable",
            ))

        raw_text = _extract_response_text(raw_response)
        if not raw_text:
            raise GeminiServiceError(
                message="Gemini returned an empty response payload.",
                status_code=502,
                error_category="malformed_ai_response",
            )

        try:
            decoded = json.loads(_strip_markdown_fences(raw_text))
            structured = StructuredGeminiPayload.model_validate(decoded)
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            raise GeminiServiceError(
                message="Gemini returned a malformed response that failed schema validation.",
                status_code=502,
                error_category="malformed_ai_response",
            ) from exc

        latency_ms = max(1, int((time.perf_counter() - started) * 1000))
        return AskResponse(
            requestId=request_id,
            question=payload.question,
            answer=structured.answer,
            summary=structured.summary,
            keyPoints=structured.keyPoints,
            followUpQuestions=structured.followUpQuestions,
            modelUsed=used_model,
            latencyMs=latency_ms,
            tokenUsage=_extract_token_usage(raw_response),
        )
