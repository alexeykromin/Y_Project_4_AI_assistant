"""Настройки ИИ-сервиса.

Все параметры читаются из переменных окружения через pydantic-settings.
Обязательные параметры проверяются при запуске; отсутствующий ключ или модель
приводит к ошибке инициализации, а не к падению посреди запроса.
"""

from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки приложения."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Внешний LLM API ---
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = Field(validation_alias=AliasChoices("LLM_MODEL", "AI_MODEL"))
    llm_api_key: str
    llm_timeout_seconds: float = 60.0
    llm_max_concurrent_requests: int = Field(default=4, ge=1)
    llm_fake_enabled: bool = False

    # --- Внутренний сервис бронирований ---
    booking_service_url: str = "http://booking-service:8671"
    booking_service_timeout_seconds: float = 10.0

    # --- Ограничение частоты POST /chat ---
    rate_limit: str = "5/minute"
    rate_limit_retry_after_seconds: int = Field(default=30, ge=1)

    # --- Ограничение памяти диалогов ---
    memory_max_sessions: int = Field(default=1000, ge=1)
    memory_ttl_seconds: float = Field(default=86400.0, gt=0)

    # --- HTTP-сервер ---
    ai_service_host: str = "0.0.0.0"
    ai_service_port: int = 8000

    # --- Логирование ---
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Возвращает закешированный экземпляр настроек.

    Один объект Settings переиспользуется всеми зависимостями FastAPI,
    а `cache_clear` в тестах позволяет подменять переменные окружения.
    """

    return Settings()
