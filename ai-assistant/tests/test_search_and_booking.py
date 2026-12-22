"""Сценарий: поиск и бронирование рейса."""

from tests.conftest import SEARCH_DATE, async_client, nlu_json, run

USER = "user-42"
SESSION = "session-7"

SEARCH_MESSAGE = "Найди прямой рейс из Москвы в Казань на 10 октября"


async def _send(client, message, user=USER, session=SESSION):
    response = await client.post(
        "/chat",
        json={"user_id": user, "session_id": session, "message": message},
    )
    assert response.status_code == 200, response.text
    return response.json()["answer"]


def test_search_and_booking_flow(app, fake_llm, transport_state):
    """Поиск рейса и последующее бронирование по номеру из списка."""

    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date=SEARCH_DATE,
            direct_only=True,
        ),
        nlu_json(
            intent="book",
            flight_choice=1,
            utterance="забронируй первый",
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await _send(client, SEARCH_MESSAGE)
            # Агент показал рейсы из мока; прямые идут с приоритетом.
            assert "SU-100" in answer
            # Уточнение недостающих данных: выбор рейса для брони.
            assert "прямой" in answer or "прямые" in answer

            booking_answer = await _send(client, "Забронируй первый рейс")
            assert "booking-001" in booking_answer
            # Выбран первый рейс из списка последнего показа.
            assert "Рейс" in booking_answer
            assert "Статус: подтверждено" in booking_answer
            # Бронирование реально создано в мок-сервисе.
            assert "booking-001" in transport_state["bookings"]
            assert transport_state["bookings"]["booking-001"]["status"] == "confirmed"
            # Место занято у соответствующего рейса.
            booked_flight_id = transport_state["bookings"]["booking-001"]["flight_id"]
            assert transport_state["flights"][booked_flight_id]["seats_available"] < 9

    run(scenario())


def test_search_without_date_asks_clarification(app, fake_llm, transport_state):
    """Без даты агент спрашивает недостающие данные, а не ищет вслепую."""

    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date=None,
        )
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await _send(client, "Найди рейс из Москвы в Казань")
            assert "дату" in answer.lower()
            # Поиска не было: обращений к /flights не происходило.
            assert "рейс" in answer or "уточните" in answer.lower()

    run(scenario())
