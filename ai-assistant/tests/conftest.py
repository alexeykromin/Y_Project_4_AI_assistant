"""Общие фикстуры тестов.

Тесты не обращаются к реальному LLM API и к реальному сервису
бронирований: LLM подменяется FakeLLMClient с запрограммированными
ответами, а HTTP-слой сервиса бронирований — httpx.MockTransport,
который отвечает по контракту с предопределёнными данными.
"""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest

from ai_assistant import metrics
from ai_assistant.app import create_app
from ai_assistant.llm.fake import FakeLLMClient
from ai_assistant.settings import Settings

# --- Предопределённые данные мок-сервиса бронирований ---

AIRPORTS = [
    {"code": "SVO", "name": "Шереметьево", "city": "Москва"},
    {"code": "DME", "name": "Домодедово", "city": "Москва"},
    {"code": "KZN", "name": "Казань", "city": "Казань"},
    {"code": "LED", "name": "Пулково", "city": "Санкт-Петербург"},
]

FLIGHTS = [
    {
        "flight_id": "SU-100",
        "origin": "SVO",
        "destination": "KZN",
        "departure_at": "2026-10-10T09:00:00+03:00",
        "arrival_at": "2026-10-10T10:35:00+03:00",
        "direct": True,
        "price": 12000,
        "currency": "RUB",
        "seats_available": 8,
    },
    {
        "flight_id": "S7-210",
        "origin": "SVO",
        "destination": "KZN",
        "departure_at": "2026-10-10T06:40:00+03:00",
        "arrival_at": "2026-10-10T11:50:00+03:00",
        "direct": False,
        "price": 8000,
        "currency": "RUB",
        "seats_available": 9,
    },
    {
        "flight_id": "DP-300",
        "origin": "SVO",
        "destination": "KZN",
        "departure_at": "2026-10-10T18:00:00+03:00",
        "arrival_at": "2026-10-10T19:20:00+03:00",
        "direct": True,
        "price": 9500,
        "currency": "RUB",
        "seats_available": 5,
    },
]

SEARCH_DATE = "2026-10-10"


def build_transport_state():
    """Состояние мок-сервиса: аэропорты, рейсы, бронирования, режим сбоя."""

    return {
        "airports": [dict(a) for a in AIRPORTS],
        "flights": {f["flight_id"]: dict(f) for f in FLIGHTS},
        "bookings": {},
        "next_booking_id": 1,
        "fail_mode": None,  # None | "timeout" | "500"
    }


def mock_booking_handler(state):
    """Обработчик httpx.MockTransport, реализующий контракт сервиса."""

    def handler(request: httpx.Request) -> httpx.Response:
        if state["fail_mode"] == "timeout":
            raise httpx.ReadTimeout("запрограммированный таймаут")
        if state["fail_mode"] == "500":
            return httpx.Response(500, json={"detail": "Internal error"})

        path = request.url.path
        method = request.method

        if path == "/airports" and method == "GET":
            return httpx.Response(200, json=state["airports"])

        if path == "/flights" and method == "GET":
            origin = request.url.params["origin"]
            destination = request.url.params["destination"]
            departure_date = request.url.params["departure_date"]
            direct_only = request.url.params["direct_only"] == "true"
            flights = [
                dict(f)
                for f in state["flights"].values()
                if f["origin"] == origin
                and f["destination"] == destination
                and f["departure_at"][:10] == departure_date
                and (not direct_only or f["direct"])
            ]
            flights.sort(key=lambda f: (f["price"], f["departure_at"]))
            return httpx.Response(200, json=flights)

        if path == "/bookings" and method == "POST":
            payload = json.loads(request.read())
            flight = state["flights"].get(payload["flight_id"])
            if flight is None:
                return httpx.Response(404, json={"detail": "Flight not found"})
            if flight["seats_available"] == 0:
                return httpx.Response(409, json={"detail": "No seats available"})
            has_active = any(
                b["user_id"] == payload["user_id"]
                and b["flight_id"] == payload["flight_id"]
                and b["status"] == "confirmed"
                for b in state["bookings"].values()
            )
            if has_active:
                return httpx.Response(
                    409, json={"detail": "Booking already exists"}
                )
            booking_id = f"booking-{state['next_booking_id']:03d}"
            state["next_booking_id"] += 1
            booking = {
                "booking_id": booking_id,
                "user_id": payload["user_id"],
                "flight_id": payload["flight_id"],
                "status": "confirmed",
                "created_at": "2026-10-10T09:30:00+03:00",
            }
            state["bookings"][booking_id] = booking
            flight["seats_available"] -= 1
            return httpx.Response(201, json=booking)

        if (
            path.startswith("/users/")
            and path.endswith("/bookings")
            and method == "GET"
        ):
            user_id = path[len("/users/") : -len("/bookings")]
            bookings = [
                dict(b)
                for b in state["bookings"].values()
                if b["user_id"] == user_id
            ]
            return httpx.Response(200, json=bookings)

        if path.startswith("/bookings/") and method == "DELETE":
            booking_id = path[len("/bookings/") :]
            user_id = request.url.params["user_id"]
            booking = state["bookings"].get(booking_id)
            if booking is None or booking["user_id"] != user_id:
                return httpx.Response(404, json={"detail": "Booking not found"})
            if booking["status"] == "cancelled":
                return httpx.Response(
                    409, json={"detail": "Booking is cancelled"}
                )
            booking["status"] = "cancelled"
            state["flights"][booking["flight_id"]]["seats_available"] += 1
            return httpx.Response(204)

        return httpx.Response(404, json={"detail": "Not found"})

    return handler


def nlu_json(**kwargs) -> str:
    """Собирает JSON-ответ NLU-заглушки; intent обязателен."""

    payload = {
        "intent": "search",
        "origin": {"city": None, "code": None, "airport_name": None},
        "destination": {"city": None, "code": None, "airport_name": None},
        "date": None,
        "direct_only": None,
        "max_budget": None,
    }
    payload.update(kwargs)
    return json.dumps(payload, ensure_ascii=False)


@pytest.fixture(autouse=True)
def isolated_metrics():
    """Обнуляет собственные счётчики Prometheus перед каждым тестом."""

    metrics.reset_metrics()
    yield


@pytest.fixture
def transport_state():
    """Состояние мок-сервиса бронирований для одного теста."""

    return build_transport_state()


@pytest.fixture
def booking_transport(transport_state):
    """MockTransport, обслуживающий контракт сервиса бронирований."""

    return httpx.MockTransport(mock_booking_handler(transport_state))


@pytest.fixture
def settings(booking_transport):
    """Настройки приложения для тестов: фейковый LLM, мок-транспорт."""

    return Settings(
        LLM_MODEL="fake-model",
        LLM_API_KEY="test-key",
        llm_fake_enabled=True,
        booking_service_url="http://booking-service:8671",
        rate_limit="100/minute",
    )


@pytest.fixture
def fake_llm():
    """Заглушка LLM; тесты наполняют её ответами через scripted_answers."""

    return FakeLLMClient(model="fake-model")


@pytest.fixture
def app(settings, booking_transport, fake_llm):
    """Приложение с мок-сервисом бронирований и заглушкой LLM."""

    from ai_assistant.booking import BookingClient

    return create_app(
        settings,
        llm=fake_llm,
        booking=BookingClient(
            base_url=settings.booking_service_url,
            timeout=settings.booking_service_timeout_seconds,
            transport=booking_transport,
        ),
    )


def chat_payload(user_id="user-42", session_id="session-7", message="привет"):
    """Собирает тело POST /chat."""

    return {"user_id": user_id, "session_id": session_id, "message": message}


@asynccontextmanager
async def async_client(app):
    """AsyncClient поверх ASGI-приложения для синхронных тестов (O6)."""

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        yield client


def run(coro):
    """Выполняет сценарий в отдельном событийном цикле (O6)."""

    return asyncio.run(coro)
