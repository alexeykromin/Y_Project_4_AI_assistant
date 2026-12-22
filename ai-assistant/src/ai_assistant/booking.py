"""Асинхронный клиент внутреннего сервиса бронирований.

Каждый метод соответствует одному эндпоинту контракта. Доменные ошибки
сервиса (404/409 и ошибки валидации 422) отображаются в BookingError с
коротким типом для метрик и логов; сетевые проблемы и ответы 5xx
превращаются в BookingServiceUnavailable, потому что для пользователя
это одна и та же ситуация — сервис временно не отвечает.
"""

import httpx

from ai_assistant import metrics


class BookingError(Exception):
    """Доменная ошибка внутреннего сервиса бронирований.

    user_message — текст, который агент показывает пользователю.
    """

    def __init__(self, error_type: str, user_message: str) -> None:
        super().__init__(user_message)
        self.error_type = error_type
        self.user_message = user_message


class BookingServiceUnavailable(Exception):
    """Внутренний сервис бронирований недоступен или отвечает ошибкой 5xx."""


def _validation_user_message(detail: object) -> str:
    """Строит понятное описание ошибки валидации из ответа 422."""

    if isinstance(detail, list):
        parts = []
        for item in detail:
            if isinstance(item, dict):
                field = item.get("loc", [""])[-1]
                msg = item.get("msg", "некорректное значение")
                parts.append(f"{field}: {msg}" if field else str(msg))
        if parts:
            return "Сервис бронирований отклонил запрос: " + "; ".join(parts)
    return "Сервис бронирований получил некорректные данные запроса"


def map_error_message(status_code: int, detail: object) -> str:
    """Отображает статус и тело ошибки сервиса в понятное сообщение."""

    if status_code == 404:
        return "Рейс или бронирование не найдено"
    if status_code == 409:
        return (
            "Бронирование уже существует, на рейсе закончились места "
            "или бронирование уже отменено"
        )
    if status_code == 422:
        return _validation_user_message(detail)
    return f"Сервис бронирований вернул ошибку {status_code}"


def _error_type_for_status(status_code: int) -> str:
    if status_code == 404:
        return "not_found"
    if status_code == 409:
        return "conflict"
    if status_code == 422:
        return "validation"
    return "unavailable"


class BookingClient:
    """Асинхронный клиент внутреннего сервиса бронирований.

    Args:
        base_url: адрес сервиса, например http://booking-service:8671.
        timeout: таймаут одного обращения.
        transport: httpx-транспорт для подмены в тестах.
    """

    def __init__(
        self,
        base_url: str,
        timeout: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self._transport,
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json: dict[str, str] | None = None,
    ) -> httpx.Response:
        async with self._client() as client:
            return await client.request(
                method, path, params=params, json=json
            )

    async def _call(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json: dict[str, str] | None = None,
    ) -> httpx.Response:
        """Выполняет запрос; сетевые сбои и 5xx становятся
        BookingServiceUnavailable, доменные ответы — BookingError."""

        try:
            response = await self._request(
                method, path, params=params, json=json
            )
        except httpx.TimeoutException:
            metrics.record_booking_service_error("timeout")
            raise BookingServiceUnavailable(
                "Внутренний сервис бронирований не ответил вовремя"
            )
        except httpx.HTTPError as exc:
            metrics.record_booking_service_error("connection_error")
            raise BookingServiceUnavailable(
                "Внутренний сервис бронирований недоступен"
            ) from exc

        if response.status_code >= 500:
            metrics.record_booking_service_error("http_5xx")
            raise BookingServiceUnavailable(
                "Внутренний сервис бронирований отвечает ошибкой сервера"
            )

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except (ValueError, AttributeError):
                detail = response.text
            error_type = _error_type_for_status(response.status_code)
            metrics.record_booking_service_error(error_type)
            raise BookingError(
                error_type,
                map_error_message(response.status_code, detail),
            )

        return response

    # --- Эндпоинты ---

    async def get_airports(self) -> list[dict]:
        """GET /airports — список аэропортов с городами."""

        response = await self._call("GET", "/airports")
        return response.json()

    async def search_flights(
        self,
        origin: str,
        destination: str,
        departure_date: str,
        direct_only: bool,
    ) -> list[dict]:
        """GET /flights — поиск рейсов по маршруту, дате и признаку прямого."""

        response = await self._call(
            "GET",
            "/flights",
            params={
                "origin": origin,
                "destination": destination,
                "departure_date": departure_date,
                "direct_only": "true" if direct_only else "false",
            },
        )
        return response.json()

    async def create_booking(self, user_id: str, flight_id: str) -> dict:
        """POST /bookings — создать бронирование."""

        response = await self._call(
            "POST", "/bookings", json={"user_id": user_id, "flight_id": flight_id}
        )
        return response.json()

    async def list_bookings(self, user_id: str) -> list[dict]:
        """GET /users/{user_id}/bookings — список бронирований."""

        response = await self._call("GET", f"/users/{user_id}/bookings")
        return response.json()

    async def cancel_booking(self, booking_id: str, user_id: str) -> None:
        """DELETE /bookings/{booking_id}?user_id=... — отменить бронирование."""

        await self._call(
            "DELETE", f"/bookings/{booking_id}", params={"user_id": user_id}
        )
