"""Структурированные JSON-логи на structlog.

Каждая запись — одна строка JSON с фиксированным набором полей:
timestamp, level, event, method, route, status_code, duration_ms, model,
tokens, error_category, error_message. Секреты (API-ключи) в логи не
попадают: логируется только имя модели и счётчики токенов.

Стек трассировки в логи не пишется: категория и краткое сообщение уже
дают достаточно контекста для наблюдения, а полный стек утечёт
внутренности и раздурует журналы.

Логи идут через стандартный logging-мост (structlog.stdlib.LoggerFactory
+ ProcessorFormatter + JSONRenderer): это сохраняет совместимость с
pytest caplog и обычными logging-хендлерами.
"""

import logging
from datetime import datetime, timezone
from typing import Any

import structlog
from structlog.stdlib import ProcessorFormatter

CATALOG = ("validation", "rate_limit", "llm_api", "booking_service", "internal")

_META_FIELDS = frozenset({"event", "level", "timestamp", "service"})


def _merge_record_fields(logger: Any, method_name: str, event_dict: dict) -> dict:
    """Переносит event/fields из LogRecord в словарь события structlog.

    Нужен для записей, созданных обычным logging (например, в тестах),
    и для записей, которые structlog оборачивает через _wrap_for_formatter.
    """

    record = event_dict.get("_record")
    if record is None:
        return event_dict
    event = getattr(record, "event", None)
    if event is not None:
        event_dict["event"] = event
    fields = getattr(record, "fields", None)
    if isinstance(fields, dict):
        for key, value in fields.items():
            event_dict.setdefault(key, value)
    return event_dict


def _timestamp_ms(logger: Any, method_name: str, event_dict: dict) -> dict:
    """UTC ISO-8601 с миллисекундами и суффиксом Z."""

    record = event_dict.get("_record")
    if record is not None:
        moment = datetime.fromtimestamp(record.created, tz=timezone.utc)
    else:
        moment = datetime.now(timezone.utc)
    event_dict["timestamp"] = (
        moment.strftime("%Y-%m-%dT%H:%M:%S.")
        + f"{moment.microsecond // 1000:03d}Z"
    )
    return event_dict


def _level_name(logger: Any, method_name: str, event_dict: dict) -> dict:
    """Имя уровня в верхнем регистре, как в контракте логов."""

    record = event_dict.get("_record")
    event_dict["level"] = (
        record.levelname if record is not None else method_name.upper()
    )
    return event_dict


def _service_name(logger: Any, method_name: str, event_dict: dict) -> dict:
    """Имя сервиса из атрибута логгера."""

    event_dict.setdefault(
        "service", getattr(logger, "service_name", "ai-assistant")
    )
    return event_dict


def _wrap_for_formatter(
    logger: logging.Logger, method_name: str, event_dict: dict
) -> tuple[tuple[dict], dict]:
    """Финальный процессор structlog: передаёт событие в ProcessorFormatter.

    Дополнительно кладёт event и fields в extra записи, чтобы записи
    были доступны через caplog.records в тестах.
    """

    fields = {
        key: value
        for key, value in event_dict.items()
        if key not in _META_FIELDS
    }
    return (event_dict,), {
        "extra": {
            "_logger": logger,
            "_name": method_name,
            "event": event_dict.get("event"),
            "fields": fields,
        }
    }


structlog.configure(
    processors=[
        _level_name,
        _timestamp_ms,
        _service_name,
        _wrap_for_formatter,
    ],
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=False,
)


def _build_formatter(service_name: str) -> ProcessorFormatter:
    def _service_processor(logger: Any, method_name: str, event_dict: dict) -> dict:
        event_dict.setdefault("service", service_name)
        return event_dict

    return ProcessorFormatter(
        processors=[
            _merge_record_fields,
            _timestamp_ms,
            _level_name,
            _service_processor,
            ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ]
    )


def build_logger(service_name: str, level: str) -> logging.Logger:
    """Создаёт логгер сервиса с JSON-выводом в stdout."""

    logger = logging.getLogger("ai_assistant")
    logger.setLevel(level.upper())
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(_build_formatter(service_name))
    logger.addHandler(handler)
    logger.propagate = False
    logger.service_name = service_name
    return logger


def log_event(
    logger: logging.Logger,
    level: str,
    event: str,
    **fields: Any,
) -> None:
    """Записывает одно событие с полями через structlog/logging-мост.

    level — имя уровня ('INFO', 'ERROR', ...); event — имя события
    (http_request_completed, http_request_failed, ...).

    exc_info намеренно игнорируется: стек в логи не попадает (M4).
    """

    fields.pop("exc_info", None)
    bound = structlog.wrap_logger(logger)
    getattr(bound, level.lower())(event, **fields)
