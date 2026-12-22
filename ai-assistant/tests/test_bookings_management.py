"""Сценарий: просмотр и отмена бронирования."""

from tests.conftest import SEARCH_DATE, async_client, nlu_json, run

USER = "user-42"
SESSION = "session-7"


async def _send(client, message, user=USER, session=SESSION):
    response = await client.post(
        "/chat",
        json={"user_id": user, "session_id": session, "message": message},
    )
    assert response.status_code == 200, response.text
    return response.json()["answer"]


def _booked_state(transport_state, user=USER):
    """Создаёт одно подтверждённое бронирование напрямую в мок-сервисе."""

    transport_state["bookings"]["booking-001"] = {
        "booking_id": "booking-001",
        "user_id": user,
        "flight_id": "SU-100",
        "status": "confirmed",
        "created_at": "2026-10-10T09:30:00+03:00",
    }
    transport_state["flights"]["SU-100"]["seats_available"] -= 1


def test_list_bookings_shows_data_from_service(app, fake_llm, transport_state):
    """Список бронирований берётся из сервиса, включая отменённые."""

    _booked_state(transport_state)
    transport_state["bookings"]["booking-002"] = {
        "booking_id": "booking-002",
        "user_id": USER,
        "flight_id": "S7-210",
        "status": "cancelled",
        "created_at": "2026-10-11T10:00:00+03:00",
    }
    fake_llm.scripted_answers = [
        nlu_json(intent="list_bookings", utterance="покажи мои бронирования")
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await _send(client, "Покажи мои бронирования")
            assert "booking-001" in answer
            assert "booking-002" in answer
            assert "SU-100" in answer
            # Статусы отображаются из данных сервиса, не выдумываются.
            assert "подтверждено" in answer
            assert "отменено" in answer

    run(scenario())


def test_cancel_by_number(app, fake_llm, transport_state):
    """Отмена бронирования по номеру из списка активных."""

    _booked_state(transport_state)
    fake_llm.scripted_answers = [
        nlu_json(intent="cancel", booking_choice=1, utterance="отмени первое"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await _send(client, "Отмени моё бронирование")
            assert "booking-001" in answer
            assert "отменено" in answer
            # Сервис действительно перевёл бронирование в cancelled.
            assert (
                transport_state["bookings"]["booking-001"]["status"] == "cancelled"
            )
            # Место возвращено в продажу.
            assert transport_state["flights"]["SU-100"]["seats_available"] == 8

    run(scenario())


def test_cancel_requires_selection_when_multiple(app, fake_llm, transport_state):
    """С несколькими активными бронированиями агент просит уточнить."""

    _booked_state(transport_state)
    transport_state["bookings"]["booking-002"] = {
        "booking_id": "booking-002",
        "user_id": USER,
        "flight_id": "S7-210",
        "status": "confirmed",
        "created_at": "2026-10-11T10:00:00+03:00",
    }
    fake_llm.scripted_answers = [
        nlu_json(intent="cancel", utterance="отмени бронирование")
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await _send(client, "Отмени моё бронирование")
            assert "назовите номер" in answer.lower() or "какое" in answer.lower()

    run(scenario())


def test_cancel_single_booking_asks_confirmation(app, fake_llm, transport_state):
    """Единственное бронирование отменяется после явного подтверждения."""

    _booked_state(transport_state)
    fake_llm.scripted_answers = [
        nlu_json(intent="cancel", utterance="отмени"),
        nlu_json(intent="cancel", confirm=True, utterance="да"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await _send(client, "Отмени моё бронирование")
            assert "да" in answer.lower() or "отменить" in answer.lower()
            answer2 = await _send(client, "Да, отмени")
            assert "отменено" in answer2
            assert (
                transport_state["bookings"]["booking-001"]["status"] == "cancelled"
            )

    run(scenario())


def test_cancel_declined_confirmation_keeps_booking(app, fake_llm, transport_state):
    """Отказ от подтверждения сохраняет бронирование активным."""

    _booked_state(transport_state)
    fake_llm.scripted_answers = [
        nlu_json(intent="cancel", utterance="отмени"),
        nlu_json(intent="cancel", confirm=False, utterance="нет"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await _send(client, "Отмени моё бронирование")
            answer2 = await _send(client, "Нет, не надо")
            assert "оставляю" in answer2.lower() or "активн" in answer2.lower()
            assert (
                transport_state["bookings"]["booking-001"]["status"] == "confirmed"
            )

    run(scenario())
