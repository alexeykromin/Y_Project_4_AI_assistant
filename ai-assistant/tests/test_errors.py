"""Сценарии: недоступность или ошибка внутреннего сервиса бронирований."""

from tests.conftest import SEARCH_DATE, async_client, nlu_json, run


def test_booking_service_timeout_returns_502(app, fake_llm, transport_state):
    """Таймаут сервиса бронирований -> 502 с понятным сообщением."""

    transport_state["fail_mode"] = "timeout"
    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date=SEARCH_DATE,
        )
    ]

    async def scenario():
        async with async_client(app) as client:
            response = await client.post(
                "/chat",
                json={
                    "user_id": "user-42",
                    "session_id": "session-7",
                    "message": "Найди рейсы из Москвы в Казань на 10 октября",
                },
            )
            assert response.status_code == 502
            body = response.json()
            assert "недоступен" in body["detail"].lower()
            # Неуспешная операция не выдаётся за выполненную: рейсов нет в ответе.
            assert "SU-100" not in body["detail"]

    run(scenario())


def test_booking_service_500_returns_502(app, fake_llm, transport_state):
    """Ответ 5xx сервиса бронирований -> 502."""

    transport_state["fail_mode"] = "500"
    fake_llm.scripted_answers = [
        nlu_json(intent="list_bookings", utterance="покажи бронирования")
    ]

    async def scenario():
        async with async_client(app) as client:
            response = await client.post(
                "/chat",
                json={
                    "user_id": "user-42",
                    "session_id": "session-7",
                    "message": "Покажи мои бронирования",
                },
            )
            assert response.status_code == 502

    run(scenario())


def test_booking_conflict_returns_friendly_answer(app, fake_llm, transport_state):
    """Доменная ошибка 409 от сервиса: понятный ответ агентом, статус 200."""

    # Создаём бронирование напрямую в мок-сервисе на самый дешёвый рейс
    # (S7-210, 8000 руб.) — именно он будет «первым» в списке показа.
    transport_state["bookings"]["booking-001"] = {
        "booking_id": "booking-001",
        "user_id": "user-42",
        "flight_id": "S7-210",
        "status": "confirmed",
        "created_at": "2026-10-10T09:30:00+03:00",
    }
    # В списке последнего показа — рейсы поиска; повторная бронь S7-210 даст 409.
    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date=SEARCH_DATE,
        ),
        nlu_json(
            intent="book",
            flight_choice=1,
            utterance="забронируй первый",
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            # Первый запрос: показ рейсов.
            response = await client.post(
                "/chat",
                json={
                    "user_id": "user-42",
                    "session_id": "session-7",
                    "message": "Найди рейсы из Москвы в Казань на 10 октября",
                },
            )
            assert response.status_code == 200

            # Второй запрос: попытка забронировать тот же рейс тем же пользователем.
            response = await client.post(
                "/chat",
                json={
                    "user_id": "user-42",
                    "session_id": "session-7",
                    "message": "Забронируй первый рейс",
                },
            )
            assert response.status_code == 200
            body = response.json()
            # Агент не выдаёт неудачную операцию за выполненную.
            assert "Готово" not in body["answer"]
            assert "не получилось" in body["answer"].lower()
            assert "booking-002" not in body["answer"]

    run(scenario())


def test_llm_unavailable_returns_503(app, fake_llm, transport_state):
    """Недоступность LLM API -> 503 с понятным сообщением."""

    fake_llm.fail_on_call = 1

    async def scenario():
        async with async_client(app) as client:
            response = await client.post(
                "/chat",
                json={
                    "user_id": "user-42",
                    "session_id": "session-7",
                    "message": "Привет",
                },
            )
            assert response.status_code == 503
            assert "языковой модели" in response.json()["detail"].lower()

    run(scenario())
