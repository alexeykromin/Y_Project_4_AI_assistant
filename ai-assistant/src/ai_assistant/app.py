"""HTTP-приложение ИИ-сервиса.

Единая точка входа POST /chat, health-эндпоинт GET /health и метрики
GET /metrics. Частота POST /chat ограничивается через slowapi; отклонённый
запрос получает 429 с заголовком Retry-After и не доходит до LLM.
Каждый HTTP-запрос сопровождается структурным JSON-логом и метриками.
"""

import asyncio
import time

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from ai_assistant import __version__
from ai_assistant import metrics
from ai_assistant.agent.engine import FlightAgent
from ai_assistant.booking import (
    BookingClient,
    BookingError,
    BookingServiceUnavailable,
)
from ai_assistant.agent.nlu import NLUError
from ai_assistant.jsonlog import build_logger, log_event
from ai_assistant.llm.base import LLMError
from ai_assistant.llm.client import LLMClient
from ai_assistant.llm.fake import FakeLLMClient
from ai_assistant.memory import MemoryStore
from ai_assistant.settings import Settings, get_settings


class ChatRequest(BaseModel):
    """Запрос к POST /chat.

    user_id и session_id — 1—64 символа: латиница, цифры, _ и -.
    message — 1—4000 символов.
    """

    user_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$", min_length=1, max_length=64)
    session_id: str = Field(
        pattern=r"^[A-Za-z0-9_-]{1,64}$", min_length=1, max_length=64
    )
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    """Ответ POST /chat: сообщение агента и идентификатор диалога."""

    session_id: str
    answer: str


def _default_error_category(status_code: int) -> str | None:
    """Категория ошибки по статусу, если она не задана точнее на запросе."""

    if status_code < 400:
        return None
    if status_code == 429:
        return "rate_limit"
    if status_code < 500:
        return "validation"
    return "internal"


def _default_error_message(category: str | None) -> str:
    """Краткое описание по категории ошибки."""

    return {
        "validation": "Запрос не прошёл валидацию",
        "rate_limit": "Превышен лимит запросов к POST /chat",
        "llm_api": "Внешний LLM API недоступен",
        "booking_service": "Ошибка внутреннего сервиса бронирований",
        "internal": "Необработанная ошибка ИИ-сервиса",
    }.get(category or "", "Ошибка обработки запроса")


def create_app(
    settings: Settings | None = None,
    *,
    llm: LLMClient | FakeLLMClient | None = None,
    booking: BookingClient | None = None,
    store: MemoryStore | None = None,
) -> FastAPI:
    """Собирает приложение; настройки передаются компонентам при создании.

    Компоненты (LLM, клиент бронирований, хранилище) можно передать явно —
    это используется тестами для подмены без обращения к реальным сервисам.
    """

    if settings is None:
        settings = get_settings()
    logger = build_logger("ai-assistant", settings.log_level)

    limiter = Limiter(key_func=get_remote_address, default_limits=[])
    app = FastAPI(
        title="AI Flight Assistant",
        version=__version__,
        description="Диалоговый ИИ-ассистент для поиска и бронирования перелётов",
    )
    app.state.limiter = limiter
    app.state.settings = settings

    async def rate_limit_handler(
        request: Request, exc: RateLimitExceeded
    ) -> JSONResponse:
        """Ответ 429 на превышение лимита POST /chat.

        Заголовок Retry-After берётся из Settings; отклонённый запрос
        не доходит до LLM и до агента.
        """

        request.state.error_category = "rate_limit"
        metrics.record_rate_limit_rejection()
        retry_after = settings.rate_limit_retry_after_seconds
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(retry_after)},
            content={
                "detail": (
                    "Слишком много запросов к чату. "
                    f"Повторите через {retry_after} секунд."
                )
            },
        )

    app.add_exception_handler(RateLimitExceeded, rate_limit_handler)

    if store is None:
        store = MemoryStore(
            max_sessions=settings.memory_max_sessions,
            ttl_seconds=settings.memory_ttl_seconds,
        )
    if llm is None:
        if settings.llm_fake_enabled:
            llm = FakeLLMClient(model="fake-model")
        else:
            llm = LLMClient(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                model=settings.llm_model,
                timeout=settings.llm_timeout_seconds,
                max_concurrent=settings.llm_max_concurrent_requests,
            )
    if booking is None:
        booking = BookingClient(
            base_url=settings.booking_service_url,
            timeout=settings.booking_service_timeout_seconds,
        )
    agent = FlightAgent(llm=llm, booking=booking, store=store)

    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        """Лог и метрики одного HTTP-запроса.

        Данные о модели и токенах агент кладёт в request.state внутри
        эндпоинта; категория ошибки при 429 задаётся обработчиком лимита.
        """

        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log_event(
                logger,
                "ERROR",
                "http_request_failed",
                method=request.method,
                route=request.url.path,
                status_code=500,
                duration_ms=round((time.perf_counter() - start) * 1000, 1),
                model=None,
                tokens=None,
                error_category="internal",
                error_message="Необработанная ошибка ИИ-сервиса",
            )
            raise
        duration_s = time.perf_counter() - start
        route = request.scope.get("route")
        route_path = getattr(route, "path", None) or request.url.path
        # Метка метрики — только шаблон маршрута: сырой путь неизвестного
        # адреса создал бы новую серию гистограммы на каждый скан-запрос.
        # В логе остаётся сырой путь — он нужен для диагностики.
        metric_endpoint = getattr(route, "path", None) or "unmatched"
        metrics.ai_request_latency_seconds.labels(
            endpoint=metric_endpoint
        ).observe(duration_s)
        status_code = response.status_code
        model = getattr(request.state, "model", None)
        tokens = getattr(request.state, "tokens", None)
        if status_code >= 400:
            category = (
                getattr(request.state, "error_category", None)
                or _default_error_category(status_code)
            )
            message = getattr(
                request.state,
                "error_message",
                None,
            ) or _default_error_message(category)
            log_event(
                logger,
                "ERROR",
                "http_request_failed",
                method=request.method,
                route=route_path,
                status_code=status_code,
                duration_ms=round(duration_s * 1000, 1),
                model=model,
                tokens=tokens,
                error_category=category,
                error_message=message,
            )
        else:
            fields: dict[str, object] = {
                "method": request.method,
                "route": route_path,
                "status_code": status_code,
                "duration_ms": round(duration_s * 1000, 1),
                "model": model,
                "tokens": tokens,
                "error_category": None,
                "error_message": None,
            }
            booking_error_type = getattr(
                request.state, "booking_error_type", None
            )
            if booking_error_type is not None:
                fields["booking_error_type"] = booking_error_type
            log_event(logger, "INFO", "http_request_completed", **fields)
        return response

    @app.get("/health")
    async def health(request: Request) -> Response:
        """Проверка готовности: лёгкий GET /airports сервиса бронирований.

        Таймаут проверки — не более 2 секунд. Бизнес-ошибка или
        недоступность booking-service считаются деградацией и дают
        503 {"status": "degraded"}; успешный ответ — 200 {"status": "ok"}.
        Ошибка готовности не является ошибкой чата.
        """

        try:
            await asyncio.wait_for(booking.get_airports(), timeout=2.0)
        except (BookingError, BookingServiceUnavailable, asyncio.TimeoutError):
            request.state.error_category = "booking_service"
            request.state.error_message = (
                "Сервис бронирований недоступен для проверки готовности"
            )
            return JSONResponse(
                status_code=503, content={"status": "degraded"}
            )
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    @limiter.limit(settings.rate_limit)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        """Ответ агента на сообщение пользователя."""

        outcome = await agent.handle(
            payload.user_id, payload.session_id, payload.message
        )

        for tool in outcome.tools:
            metrics.record_tool_call(tool)
        input_tokens = sum(usage.input_tokens for usage in outcome.usages)
        output_tokens = sum(usage.output_tokens for usage in outcome.usages)
        if outcome.usages:
            metrics.record_llm_usage(
                outcome.model or settings.llm_model,
                "/chat",
                input_tokens + output_tokens,
            )
            request.state.model = outcome.model
            request.state.tokens = {
                "input": input_tokens,
                "output": output_tokens,
                "total": input_tokens + output_tokens,
            }

        if isinstance(outcome.error, BookingError):
            # Бизнес-исход booking: бизнес-исход booking остаётся HTTP 200, но тип ошибки
            # попадает в лог события http_request_completed для наблюдаемости.
            request.state.booking_error_type = outcome.error.error_type

        if outcome.http_status >= 400:
            if isinstance(outcome.error, BookingServiceUnavailable):
                request.state.error_category = "booking_service"
            elif isinstance(outcome.error, (LLMError, NLUError)):
                request.state.error_category = "llm_api"
            elif outcome.error is not None:
                request.state.error_category = "internal"
            request.state.error_message = _default_error_message(
                request.state.error_category
                or _default_error_category(outcome.http_status)
            )
            raise HTTPException(status_code=outcome.http_status, detail=outcome.answer)

        return ChatResponse(session_id=payload.session_id, answer=outcome.answer)

    from prometheus_fastapi_instrumentator import Instrumentator

    # Корзины латентности по handler — те же, что у собственной
    # ai_request_latency_seconds. Дефолт instrumentator (0.1 / 0.5 / 1 с) не
    # различает ни быстрые ответы (p95 читается как 95 мс при 2 мс), ни
    # ответы медленнее секунды (реальная LLM): квантили упираются в потолок
    # 1 с, и деградация модели на панели p95/p99 незаметна.
    Instrumentator(
        excluded_handlers=["/metrics"], should_group_status_codes=False
    ).instrument(
        app,
        latency_lowr_buckets=(
            0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
        ),
    ).expose(app, endpoint="/metrics", include_in_schema=False)

    return app
