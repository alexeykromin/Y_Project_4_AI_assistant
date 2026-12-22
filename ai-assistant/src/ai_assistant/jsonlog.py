"""Структурированные JSON-логи.

Каждая запись — одна строка JSON с фиксированным набором полей:
timestamp, level, event, method, route, status_code, duration_ms, model,
tokens, error_category, error_message. Секреты (API-ключи) в логи не
попадают: логируется только имя модели и счётчики токенов.
"""

import json
import logging
from typing import Any

CATALOG = ("validation", "rate_limit", "llm_api", "booking_service", "internal")


class JsonFormatter(logging.Formatter):
    """Форматирует записи логгера как JSON-строки."""

    def __init__(self, service_name: str) -> None:
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "event": getattr(record, "event", record.getMessage()),
            "service": self.service_name,
        }
        extra = getattr(record, "fields", None)
        if extra:
            for key, value in extra.items():
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def build_logger(service_name: str, level: str) -> logging.Logger:
    """Создаёт корневой логгер сервиса с JSON-выводом в stdout."""

    logger = logging.getLogger("ai_assistant")
    logger.setLevel(level.upper())
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter(service_name))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_event(
    logger: logging.Logger,
    level: str,
    event: str,
    **fields: Any,
) -> None:
    """Записывает одно событие с полями.

    level — имя уровня ('INFO', 'ERROR', ...); event — имя события
    (http_request_completed, http_request_failed, ...).
    """

    exc_info = fields.pop("exc_info", None)
    logger.log(
        logging.getLevelName(level.upper()),
        event,
        extra={"event": event, "fields": fields},
        exc_info=exc_info,
    )
