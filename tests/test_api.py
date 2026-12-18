"""Pytest suite for AI Q&A Backend – FastAPI + Google Gemini (mocked Gemini SDK)."""

import asyncio
import json
from types import SimpleNamespace
from fastapi.testclient import TestClient

from app.config import Settings
from app.gemini_service import GeminiQAService
from app.main import create_app
from app.rate_limiter import SlidingWindowRateLimiter


def _make_settings(
    api_key: str = "test-server-secret-value",
    timeout_seconds: float = 2.0,
    rate_limit_max: int = 15,
) -> Settings:
    return Settings(
        gemini_api_key=api_key,
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-3.1-flash-lite",
        request_timeout_seconds=timeout_seconds,
        rate_limit_max_requests=rate_limit_max,
        rate_limit_window_seconds=60,
    )


def _build_mock_client(behavior):
    class _FakeAsyncModels:
        async def generate_content(self, **kwargs):
            return await behavior(**kwargs)

    class _FakeAsyncNamespace:
        def __init__(self):
            self.models = _FakeAsyncModels()

    class _FakeClient:
        def __init__(self):
            self.aio = _FakeAsyncNamespace()

    return lambda _api_key: _FakeClient()


def _make_test_client(behavior, **settings_kwargs) -> TestClient:
    settings = _make_settings(**settings_kwargs)
    service = GeminiQAService(
        settings=settings,
        client_factory=_build_mock_client(behavior),
    )
    limiter = SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_max_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    app = create_app(
        settings_override=settings,
        qa_service_override=service,
        rate_limiter_override=limiter,
    )
    return TestClient(app)


def test_health_endpoint():
    async def ok_behavior(**_kwargs):
        return None

    client = _make_test_client(ok_behavior)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["status"] == "healthy"
    assert data["service"] == "ai-qa-backend"


def test_models_endpoint_does_not_expose_secret():
    async def ok_behavior(**_kwargs):
        return None

    secret = "super-sensitive-server-key-12345"
    client = _make_test_client(ok_behavior, api_key=secret)
    resp = client.get("/api/models")
    assert resp.status_code == 200
    raw = resp.text
    assert secret not in raw
    data = resp.json()
    assert data["provider"] == "Google Gemini"
    assert data["configured"] is True
    assert data["primaryModel"] == "gemini-3.5-flash-lite"


def test_valid_question_gemini_success():
    async def success_behavior(**_kwargs):
        payload = {
            "answer": "FastAPI validates incoming JSON automatically using Pydantic models.",
            "summary": "FastAPI pairs Python type hints with Pydantic v2 for strict request validation.",
            "keyPoints": [
                "Automatic schema validation",
                "Interactive OpenAPI documentation",
            ],
            "followUpQuestions": [
                "How do Pydantic field validators work?",
            ],
        }
        return SimpleNamespace(
            text=json.dumps(payload),
            usage_metadata=SimpleNamespace(
                prompt_token_count=20,
                candidates_token_count=45,
                total_token_count=65,
            ),
        )

    client = _make_test_client(success_behavior)
    resp = client.post("/api/ask", json={"question": "How does FastAPI validate requests?"})
    assert resp.status_code == 200
    data = resp.json()
    assert "Pydantic" in data["answer"]
    assert data["modelUsed"] == "gemini-3.5-flash-lite"
    assert data["tokenUsage"]["totalTokens"] == 65


def test_empty_question_rejected():
    async def unused(**_kwargs):
        raise AssertionError("Gemini should not be invoked for empty input")

    client = _make_test_client(unused)
    resp = client.post("/api/ask", json={"question": "   "})
    assert resp.status_code == 422
    assert resp.json()["errorCategory"] == "validation_error"


def test_invalid_input_rejected():
    async def unused(**_kwargs):
        raise AssertionError("Gemini should not be invoked for invalid input")

    client = _make_test_client(unused)
    too_long = "x" * 2001
    resp_len = client.post("/api/ask", json={"question": too_long})
    assert resp_len.status_code == 422

    resp_extra = client.post("/api/ask", json={"question": "Hello", "unexpected": True})
    assert resp_extra.status_code == 422


def test_gemini_timeout_returns_504():
    async def slow_behavior(**_kwargs):
        await asyncio.sleep(0.2)
        return SimpleNamespace(text="{}")

    client = _make_test_client(slow_behavior, timeout_seconds=0.02)
    resp = client.post("/api/ask", json={"question": "Why did this time out?"})
    assert resp.status_code == 504
    assert resp.json()["errorCategory"] == "timeout"


def test_gemini_quota_exceeded_returns_429():
    class QuotaError(Exception):
        status_code = 429

    async def quota_behavior(**_kwargs):
        raise QuotaError("429 RESOURCE_EXHAUSTED: Quota exceeded")

    client = _make_test_client(quota_behavior)
    resp = client.post("/api/ask", json={"question": "Test quota failure"})
    assert resp.status_code == 429
    assert resp.json()["errorCategory"] == "quota_exceeded"
    assert resp.headers.get("retry-after") is not None


def test_malformed_gemini_response_returns_502():
    async def malformed_behavior(**_kwargs):
        return SimpleNamespace(text="not-valid-json{{{")

    client = _make_test_client(malformed_behavior)
    resp = client.post("/api/ask", json={"question": "Test malformed payload"})
    assert resp.status_code == 502
    assert resp.json()["errorCategory"] == "malformed_ai_response"


def test_missing_api_key_returns_503():
    async def unused(**_kwargs):
        raise AssertionError("Gemini client should not run when API key is missing")

    client = _make_test_client(unused, api_key="")
    resp = client.post("/api/ask", json={"question": "Can this work without a key?"})
    assert resp.status_code == 503
    data = resp.json()
    assert data["errorCategory"] == "missing_api_key"
    assert "GEMINI_API_KEY" in data["error"]


def test_request_throttling_returns_429():
    async def success_behavior(**_kwargs):
        return SimpleNamespace(
            text=json.dumps(
                {
                    "answer": "Ok",
                    "summary": "Ok",
                    "keyPoints": ["Ok"],
                    "followUpQuestions": ["Next?"],
                }
            )
        )

    client = _make_test_client(success_behavior, rate_limit_max=2)
    assert client.post("/api/ask", json={"question": "First"}).status_code == 200
    assert client.post("/api/ask", json={"question": "Second"}).status_code == 200
    third = client.post("/api/ask", json={"question": "Third"})
    assert third.status_code == 429
    assert third.json()["errorCategory"] == "rate_limited"


def test_primary_503_falls_back_to_secondary_model():
    called_models = []

    class ServiceUnavailable(Exception):
        status_code = 503

    async def fallback_behavior(**kwargs):
        model = kwargs["model"]
        called_models.append(model)
        if model == "gemini-3.5-flash-lite":
            raise ServiceUnavailable("503 UNAVAILABLE")
        return SimpleNamespace(
            text=json.dumps(
                {
                    "answer": "Answered from fallback model.",
                    "summary": "Fallback response succeeded.",
                    "keyPoints": ["Fallback worked cleanly"],
                    "followUpQuestions": ["Next?"],
                }
            )
        )

    client = _make_test_client(fallback_behavior)
    resp = client.post("/api/ask", json={"question": "Test fallback on 503"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["modelUsed"] == "gemini-3.1-flash-lite"
    assert called_models == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]


def test_invalid_api_key_fails_fast_without_fallback():
    called_models = []

    class AuthError(Exception):
        status_code = 401

    async def auth_behavior(**kwargs):
        called_models.append(kwargs["model"])
        raise AuthError("API key not valid")

    client = _make_test_client(auth_behavior)
    resp = client.post("/api/ask", json={"question": "Test invalid API key"})
    assert resp.status_code == 401
    assert resp.json()["errorCategory"] == "auth_error"
    assert called_models == ["gemini-3.5-flash-lite"]

