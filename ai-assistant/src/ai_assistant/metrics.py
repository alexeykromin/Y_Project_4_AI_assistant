"""Метрики Prometheus для ИИ-сервиса.

Стандартные HTTP-метрики подключаются в app.py через
prometheus_fastapi_instrumentator; здесь определены собственные метрики
работы ИИ-сервиса, модели, инструментов агента и внутреннего сервиса
бронирований.
"""

from prometheus_client import Counter, Histogram

# Длительность обработки запроса в секундах, с меткой endpoint.
ai_request_latency_seconds = Histogram(
    "ai_request_latency_seconds",
    "Длительность обработки HTTP-запроса в секундах",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0),
)

# Количество использованных токенов, с метками model и endpoint.
llm_token_usage_total = Counter(
    "llm_token_usage_total",
    "Количество токенов, израсходованных на обращения к LLM",
    ["model", "endpoint"],
)

# Количество вызовов инструментов агента, с меткой tool.
agent_tool_calls_total = Counter(
    "agent_tool_calls_total",
    "Количество вызовов инструментов агента",
    ["tool"],
)

# Количество ошибок внутреннего сервиса бронирований, с меткой error_type.
booking_service_errors_total = Counter(
    "booking_service_errors_total",
    "Количество ошибок внутреннего сервиса бронирований",
    ["error_type"],
)


chat_rate_limit_rejected_total = Counter(
    "chat_rate_limit_rejected_total",
    "Запросы /chat, отклонённые ограничением частоты",
)

def record_rate_limit_rejection() -> None:
    """Учитывает отказ лимита (429) до обращения к агенту и LLM."""
    chat_rate_limit_rejected_total.inc()

def record_tool_call(tool: str) -> None:
    """Учитывает вызов инструмента агента."""

    agent_tool_calls_total.labels(tool=tool).inc()


def record_booking_service_error(error_type: str) -> None:
    """Учитывает ошибку внутреннего сервиса бронирований."""

    booking_service_errors_total.labels(error_type=error_type).inc()


def record_llm_usage(model: str, endpoint: str, tokens: int) -> None:
    """Учитывает расход токенов одного обращения к модели."""

    llm_token_usage_total.labels(model=model, endpoint=endpoint).inc(tokens)


def reset_metrics() -> None:
    """Сбрасывает собственные счётчики (изоляция тестов друг от друга)."""

    for counter in (
        llm_token_usage_total,
        agent_tool_calls_total,
        booking_service_errors_total,
        chat_rate_limit_rejected_total,
    ):
        children = getattr(counter, "_metrics", {})
        for child in list(children.values()):
            child.reset()
        children.clear()
