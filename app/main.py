"""FastAPI application entrypoint for AI Q&A Backend – FastAPI + Google Gemini."""

from datetime import datetime, timezone
import uuid

from fastapi import Depends, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Settings, get_settings
from .gemini_service import GeminiQAService, GeminiServiceError
from .rate_limiter import SlidingWindowRateLimiter
from .schemas import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    HealthResponse,
    ModelsResponse,
    RateLimitConfig,
)


def _client_identifier(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    if request.client and request.client.host:
        return request.client.host
    return "unknown-client"


def create_app(
    settings_override: Settings | None = None,
    qa_service_override: GeminiQAService | None = None,
    rate_limiter_override: SlidingWindowRateLimiter | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = settings_override or get_settings()
    rate_limiter = rate_limiter_override or SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_max_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    qa_service = qa_service_override or GeminiQAService(settings=settings)

    app = FastAPI(
        title=settings.app_title,
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {}
        msg = str(first_err.get("msg", "Invalid request payload.")).replace(
            "Value error, ", ""
        )
        body = ErrorResponse(
            error=msg,
            errorCategory="validation_error",
            requestId=f"qa-{uuid.uuid4().hex[:12]}",
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=body.model_dump(exclude_none=True),
        )

    @app.exception_handler(GeminiServiceError)
    async def gemini_service_exception_handler(
        _request: Request, exc: GeminiServiceError
    ) -> JSONResponse:
        headers = {}
        if exc.retry_after_seconds is not None:
            headers["Retry-After"] = str(exc.retry_after_seconds)
        body = ErrorResponse(
            error=exc.message,
            errorCategory=exc.error_category,
            requestId=f"qa-{uuid.uuid4().hex[:12]}",
            retryAfterSeconds=exc.retry_after_seconds,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=body.model_dump(exclude_none=True),
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request, _exc: Exception
    ) -> JSONResponse:
        body = ErrorResponse(
            error="An unexpected internal server error occurred.",
            errorCategory="internal_error",
            requestId=f"qa-{uuid.uuid4().hex[:12]}",
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=body.model_dump(exclude_none=True),
        )

    def get_current_settings() -> Settings:
        return settings

    def get_qa_service() -> GeminiQAService:
        return qa_service

    @app.get("/api/health", response_model=HealthResponse, tags=["System"])
    async def health_check(
        cfg: Settings = Depends(get_current_settings),
    ) -> HealthResponse:
        return HealthResponse(
            ok=True,
            status="healthy",
            service="ai-qa-backend",
            version=cfg.app_version,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    @app.get("/api/models", response_model=ModelsResponse, tags=["System"])
    async def list_models(
        cfg: Settings = Depends(get_current_settings),
    ) -> ModelsResponse:
        return ModelsResponse(
            provider="Google Gemini",
            configured=cfg.is_gemini_configured,
            primaryModel=cfg.gemini_model,
            fallbackModels=cfg.fallback_models,
            timeoutSeconds=cfg.request_timeout_seconds,
            maxQuestionLength=cfg.max_question_length,
            rateLimit=RateLimitConfig(
                maxRequests=cfg.rate_limit_max_requests,
                windowSeconds=cfg.rate_limit_window_seconds,
            ),
        )

    @app.post(
        "/api/ask",
        response_model=AskResponse,
        responses={
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            502: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
            504: {"model": ErrorResponse},
        },
        tags=["Q&A"],
    )
    async def ask_question(
        payload: AskRequest,
        request: Request,
        service: GeminiQAService = Depends(get_qa_service),
    ) -> AskResponse | JSONResponse:
        client_key = _client_identifier(request)
        limit_result = rate_limiter.check_and_consume(client_key)
        if not limit_result.allowed:
            body = ErrorResponse(
                error=(
                    "Too many requests. Please wait before submitting another question."
                ),
                errorCategory="rate_limited",
                requestId=f"qa-{uuid.uuid4().hex[:12]}",
                retryAfterSeconds=limit_result.retry_after_seconds,
            )
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content=body.model_dump(exclude_none=True),
                headers={"Retry-After": str(limit_result.retry_after_seconds)},
            )

        return await service.ask(payload)

    return app


app = create_app()
