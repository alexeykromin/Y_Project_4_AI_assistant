
import logging

from prometheus_client import REGISTRY

from tests.conftest import async_client, nlu_json, run

USER = "user-42"
SESSION = "session-7"


def _payload(message, user=USER, session=SESSION):
    return {"user_id": user, "session_id": session, "message": message}


def _add_booking(transport_state, booking_id, flight_id, status="confirmed"):
    transport_state["bookings"][booking_id] = {
        "booking_id": booking_id,
        "user_id": USER,
        "flight_id": flight_id,
        "status": status,
        "created_at": "2026-10-10T09:30:00+03:00",
    }



def test_cancel_by_number_uses_last_displayed_list(app, fake_llm, transport_state):
    """Номер в cancel резолвится по последнему показанному списку.

    После отмены первой брони по ID список показывает все три брони
    (первая — отменена), поэтому «отмени 2» отменяет вторую отображённую
    (исходно вторую), а не первую из оставшихся активных.
    """

    _add_booking(transport_state, "booking-001", "SU-100")
    _add_booking(transport_state, "booking-002", "S7-210")
    _add_booking(transport_state, "booking-003", "DP-300")
    fake_llm.scripted_answers = [
        nlu_json(
            intent="cancel",
            booking_id="booking-001",
            utterance="отмени booking-001",
        ),
        nlu_json(intent="list_bookings", utterance="покажи мои бронирования"),
        nlu_json(
            intent="cancel",
            booking_choice=2,
            utterance="отмени бронирование 2",
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            first = await client.post(
                "/chat", json=_payload("Отмени booking-001")
            )
            assert first.status_code == 200
            assert "отменено" in first.json()["answer"].lower()

            listed = await client.post(
                "/chat", json=_payload("Покажи мои бронирования")
            )
            assert listed.status_code == 200
            assert "booking-001" in listed.json()["answer"]

            second = await client.post(
                "/chat", json=_payload("Отмени бронирование 2")
            )
            assert second.status_code == 200
            assert "booking-002" in second.json()["answer"]

            assert (
                transport_state["bookings"]["booking-001"]["status"]
                == "cancelled"
            )
            assert (
                transport_state["bookings"]["booking-002"]["status"]
                == "cancelled"
            )
            assert (
                transport_state["bookings"]["booking-003"]["status"]
                == "confirmed"
            )

    run(scenario())


def test_cancel_already_cancelled_by_number_is_honest(
    app, fake_llm, transport_state
):
    """Повторный выбор уже отменённой брони не меняет статусы."""

    _add_booking(transport_state, "booking-001", "SU-100")
    _add_booking(transport_state, "booking-002", "S7-210")
    fake_llm.scripted_answers = [
        nlu_json(
            intent="cancel",
            booking_id="booking-001",
            utterance="отмени booking-001",
        ),
        nlu_json(intent="cancel", booking_choice=1, utterance="отмени 1"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload("Отмени booking-001"))
            answer = await client.post("/chat", json=_payload("Отмени 1"))
            assert "уже отменено" in answer.json()["answer"].lower()
            assert (
                transport_state["bookings"]["booking-001"]["status"]
                == "cancelled"
            )
            assert (
                transport_state["bookings"]["booking-002"]["status"]
                == "confirmed"
            )

    run(scenario())



def _add_flight(transport_state, flight):
    transport_state["flights"][flight["flight_id"]] = dict(flight)


def test_book_cheapest_direct_after_search(app, fake_llm, transport_state):
    """«Самый дешёвый прямой» не выбирает более дешёвый рейс с пересадкой."""

    _add_flight(
        transport_state,
        {
            "flight_id": "DP-1240",
            "origin": "SVO",
            "destination": "KZN",
            "departure_at": "2026-10-10T12:00:00+03:00",
            "arrival_at": "2026-10-10T13:30:00+03:00",
            "direct": True,
            "price": 9000,
            "currency": "RUB",
            "seats_available": 10,
        },
    )
    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date="2026-10-10",
            direct_only=True,
        ),
        nlu_json(
            intent="book",
            direct_only=True,
            utterance="забронируй самый дешёвый прямой",
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            search = await client.post(
                "/chat",
                json=_payload("Найди рейсы из Москвы в Казань на 10 октября"),
            )
            assert search.status_code == 200
            book = await client.post(
                "/chat", json=_payload("Забронируй самый дешёвый прямой")
            )
            assert book.status_code == 200
            assert "DP-1240" in book.json()["answer"]
            assert len(transport_state["bookings"]) == 1
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "DP-1240"

    run(scenario())


def test_book_cheapest_researches_new_route(app, fake_llm, transport_state):
    """Новые город и дата в book запускают повторный поиск."""

    transport_state["airports"].append(
        {"code": "AER", "name": "Сочи", "city": "Сочи"}
    )
    _add_flight(
        transport_state,
        {
            "flight_id": "SU-500",
            "origin": "SVO",
            "destination": "AER",
            "departure_at": "2026-10-11T09:00:00+03:00",
            "arrival_at": "2026-10-11T12:00:00+03:00",
            "direct": True,
            "price": 15000,
            "currency": "RUB",
            "seats_available": 5,
        },
    )
    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date="2026-10-10",
        ),
        nlu_json(
            intent="book",
            destination={"city": "Сочи", "code": None, "airport_name": None},
            date="2026-10-11",
            utterance="забронируй самый дешёвый рейс в Сочи на 11 октября",
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post(
                "/chat",
                json=_payload("Найди рейсы из Москвы в Казань на 10 октября"),
            )
            book = await client.post(
                "/chat",
                json=_payload("Забронируй самый дешёвый рейс в Сочи на 11 октября"),
            )
            assert book.status_code == 200
            assert len(transport_state["bookings"]) == 1
            booking = next(iter(transport_state["bookings"].values()))
            flight = transport_state["flights"][booking["flight_id"]]
            assert flight["origin"] == "SVO"
            assert flight["destination"] == "AER"
            assert flight["departure_at"][:10] == "2026-10-11"

    run(scenario())


def test_book_cheapest_direct_without_direct_flights(
    app, fake_llm, transport_state
):
    """Если прямых нет, агент показывает варианты и не бронирует."""

    for flight_id in ("SU-100", "DP-300"):
        transport_state["flights"].pop(flight_id, None)
    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date="2026-10-10",
        ),
        nlu_json(
            intent="book",
            direct_only=True,
            utterance="забронируй самый дешёвый прямой",
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post(
                "/chat",
                json=_payload("Найди рейсы из Москвы в Казань на 10 октября"),
            )
            book = await client.post(
                "/chat", json=_payload("Забронируй самый дешёвый прямой")
            )
            assert book.status_code == 200
            assert "прямых" in book.json()["answer"].lower()
            assert transport_state["bookings"] == {}

    run(scenario())


def test_nlu_error_counts_both_usages(app, fake_llm, caplog):
    """При NLUError расход обоих вызовов попадает в метрику и лог."""

    fake_llm.scripted_answers = [
        nlu_json(intent="nonsense", utterance="первый"),
        nlu_json(intent="nonsense", utterance="второй"),
    ]
    fake_llm.usage = (23, 0)  # 23 токена на вызов: два вызова = 46
    logging.getLogger("ai_assistant").propagate = True

    async def scenario():
        async with async_client(app) as client:
            with caplog.at_level(logging.INFO, logger="ai_assistant"):
                response = await client.post(
                    "/chat", json=_payload("Привет")
                )
            assert response.status_code == 503
            value = REGISTRY.get_sample_value(
                "llm_token_usage_total",
                {"model": "fake-model", "endpoint": "/chat"},
            )
            assert value == 46.0
            record = next(
                item
                for item in caplog.records
                if getattr(item, "event", "") == "http_request_failed"
            )
            assert record.fields["tokens"]["total"] == 46

    run(scenario())


def test_llm_timeout_after_first_call_keeps_usage(app, fake_llm):
    """Таймаут на повторном вызове не теряет usage первого вызова."""

    fake_llm.fail_on_call = 2
    fake_llm.scripted_answers = ["это не json"]
    fake_llm.usage = (30, 10)

    async def scenario():
        async with async_client(app) as client:
            response = await client.post("/chat", json=_payload("Привет"))
            assert response.status_code == 503
            value = REGISTRY.get_sample_value(
                "llm_token_usage_total",
                {"model": "fake-model", "endpoint": "/chat"},
            )
            assert value == 40.0

    run(scenario())



def test_list_bookings_failure_counts_tool(app, fake_llm, transport_state):
    """Сбой booking-service не должен терять вызов инструмента в метрике."""

    transport_state["fail_mode"] = "500"
    fake_llm.scripted_answers = [
        nlu_json(intent="list_bookings", utterance="покажи бронирования")
    ]

    async def scenario():
        async with async_client(app) as client:
            response = await client.post(
                "/chat", json=_payload("Покажи мои бронирования")
            )
            assert response.status_code == 502
            errors = REGISTRY.get_sample_value(
                "booking_service_errors_total", {"error_type": "http_5xx"}
            )
            tool_calls = REGISTRY.get_sample_value(
                "agent_tool_calls_total", {"tool": "list_bookings"}
            )
            assert errors == 1.0
            assert tool_calls == 1.0

    run(scenario())


def test_book_cheapest_unqualified_keeps_search_constraints(
    app, fake_llm, transport_state
):
    """«Самый дешёвый» без уточнений — из подходящих показанного списка."""
    fake_llm.scripted_answers = [
        nlu_json(intent="search",
                 origin={"city": "Москва", "code": None, "airport_name": None},
                 destination={"city": "Казань", "code": None, "airport_name": None},
                 date="2026-10-10", direct_only=True),
        nlu_json(intent="book", utterance="забронируй самый дешёвый"),
    ]
    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload("Найди прямые рейсы из Москвы в Казань на 10 октября"))
            book = await client.post("/chat", json=_payload("Забронируй самый дешёвый"))
            assert book.status_code == 200
            assert "DP-300" in book.json()["answer"]
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "DP-300"
    run(scenario())


def test_book_cheapest_explicit_relaxation_overrides_search(
    app, fake_llm, transport_state
):
    """Явное «пересадки тоже ок» снимает фильтр показанного списка."""
    fake_llm.scripted_answers = [
        nlu_json(intent="search",
                 origin={"city": "Москва", "code": None, "airport_name": None},
                 destination={"city": "Казань", "code": None, "airport_name": None},
                 date="2026-10-10", direct_only=True),
        nlu_json(intent="book", direct_only=False,
                 utterance="забронируй самый дешёвый, пересадки тоже ок"),
    ]
    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload("Найди прямые рейсы из Москвы в Казань на 10 октября"))
            book = await client.post("/chat", json=_payload("Забронируй самый дешёвый, пересадки тоже ок"))
            assert book.status_code == 200
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "S7-210"
    run(scenario())
