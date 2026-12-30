"""Единый клиент внешнего LLM API.

Все эндпоинты ИИ-сервиса используют один LLMClient: обращения к модели
проходят через asyncio.Semaphore, ограничивающий число одновременных
запросов. Клиент протокольно совместим с OpenAI /chat/completions
(работает с любым OpenAI-совместимым провайдером).
"""

import asyncio

import httpx

from ai_assistant.llm.base import LLMError, LLMResult, LLMUsage


class LLMClient:
    """Асинхронный клиент LLM API c ограничением параллелизма.

    Args:
        base_url: базовый URL API, заканчивается на /v1 или аналогичный префикс.
        api_key: ключ API; передается только в заголовке Authorization.
        model: имя модели по умолчанию.
        timeout: таймаут одного запроса к модели.
        max_concurrent: лимит одновременных обращений к модели.
        transport: httpx-транспорт для подмены в тестах (httpx.MockTransport).
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        max_concurrent: int,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._transport = transport

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        endpoint: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: dict[str, str] | None = None,
    ) -> LLMResult:
        """Отправляет список сообщений и возвращает ответ модели.

        endpoint — метка вызывающего эндпоинта; используется только для
        метрик и логов.
        """

        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        try:
            async with self._semaphore:
                async with httpx.AsyncClient(
                    base_url=self.base_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=self.timeout,
                    transport=self._transport,
                ) as client:
                    response = await client.post(
                        "/chat/completions", json=payload
                    )
        except httpx.TimeoutException as exc:
            raise LLMError("LLM API не ответил вовремя") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM API недоступен: {exc.__class__.__name__}") from exc

        if response.status_code >= 400:
            raise LLMError(
                f"LLM API вернул ошибку {response.status_code}"
            )

        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            raw_usage = body.get("usage") or {}
            usage = LLMUsage(
                input_tokens=int(raw_usage.get("prompt_tokens", 0)),
                output_tokens=int(raw_usage.get("completion_tokens", 0)),
            )
        except (IndexError, KeyError, ValueError, TypeError) as exc:
            # Пустые choices, отсутствие message/usage, не-JSON тело.
            raise LLMError("LLM API вернул неожиданный формат ответа") from exc
        if not isinstance(content, str):
            # content=null или список content-частей: разобрать как JSON
            # слоты нельзя — это сбой внешней модели, а не внутренняя ошибка.
            raise LLMError("LLM API вернул неожиданный формат ответа")

        return LLMResult(
            content=content,
            usage=usage,
            model=body.get("model", self.model),
            raw=body,
        )
