"""Базовые типы и исключения слоя LLM."""

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class LLMUsage:
    """Расход токенов одного обращения к модели."""

    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(slots=True)
class LLMResult:
    """Результат обращения к модели."""

    content: str
    usage: LLMUsage
    model: str
    raw: dict[str, Any] | None = None


class LLMError(Exception):
    """Ошибка или недоступность внешнего LLM API."""
