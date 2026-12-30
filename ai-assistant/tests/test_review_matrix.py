
#Запуск: uv run pytest tests/test_review_matrix.py -q


import json
from pathlib import Path

from prometheus_client import REGISTRY

from tests.conftest import async_client, nlu_json, run
from tests.test_after_review import _add_booking, _add_flight, _payload

ROOT = Path(__file__).resolve().parents[1]


def _side(city=None, code=None, name=None):
    """Сторона маршрута в формате схемы NLU."""
    return {"city": city, "code": code, "airport_name": name}


def _aer(transport_state):
    """Гарантирует SVO→AER 11.10 с прямым рейсом (идемпотентно).

    В базовом справочнике conftest нет AER/Сочи — добавляем аэропорт
    и рейс; повторный вызов не создаёт дублей.
    """
    if not any(a["code"] == "AER" for a in transport_state["airports"]):
        transport_state["airports"].append(
            {"code": "AER", "name": "Сочи", "city": "Сочи"}
        )
    transport_state["flights"]["U6-1722"] = {
        "flight_id": "U6-1722",
        "origin": "SVO",
        "destination": "AER",
        "departure_at": "2026-10-11T06:53:00+03:00",
        "arrival_at": "2026-10-11T09:30:00+03:00",
        "direct": True,
        "price": 9080,
        "currency": "RUB",
        "seats_available": 9,
    }

def _kzn_1110(transport_state):
    """Рейс-приманка SVO→KZN на 11.10.

    Без него унаследованный KZN даёт «рейсов не найдено» и маскирует
    дефект; с ним тест падает на «забронирован KZN вместо AER».
    """
    _add_flight(transport_state, {
        "flight_id": "S7-1002", "origin": "SVO", "destination": "KZN",
        "departure_at": "2026-10-11T07:05:00+03:00",
        "arrival_at": "2026-10-11T08:45:00+03:00",
        "direct": True, "price": 6980, "currency": "RUB",
        "seats_available": 7,
    })

def _transfers_search():
    """Поиск «только с пересадкой» SVO→AER 11.10.

    transfers_only передаётся через nlu_json(**kwargs): на текущем main
    парсер молча игнорирует неизвестный ключ — это и есть дефект схемы.
    """
    return nlu_json(
        intent="search",
        origin=_side(code="SVO"),
        destination=_side(code="AER"),
        date="2026-10-11",
        transfers_only=True,
        utterance="найди рейсы из SVO в AER на 11 октября только с пересадкой",
    )


def _tool(name):
    return REGISTRY.get_sample_value(
        "agent_tool_calls_total", {"tool": name}
    ) or 0.0




def test_book_new_destination_city_drops_old_code(app, fake_llm, transport_state):
    """Новый город назначения не должен наследовать старый код (KZN)."""
    _aer(transport_state)
    _kzn_1110(transport_state)
    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin=_side(code="SVO"),
            destination=_side(code="KZN"),
            date="2026-10-10",
        ),
        nlu_json(
            intent="book",
            origin=_side(code="SVO"),
            destination=_side(city="Сочи"),
            date="2026-10-11",
            utterance="забронируй самый дешёвый рейс из SVO в Сочи на 11 октября",
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post(
                "/chat", json=_payload("Найди рейсы из SVO в KZN на 10 октября")
            )
            book = await client.post(
                "/chat",
                json=_payload(
                    "Забронируй самый дешёвый рейс из SVO в Сочи на 11 октября"
                ),
            )
            assert book.status_code == 200
            assert transport_state["bookings"], book.json()["answer"]
            booking = next(iter(transport_state["bookings"].values()))
            flight = transport_state["flights"][booking["flight_id"]]
            assert flight["destination"] == "AER"
            assert flight["departure_at"][:10] == "2026-10-11"

    run(scenario())


def test_book_new_origin_city_drops_old_code(app, fake_llm, transport_state):
    """Зеркало: новый город отправления не наследует старый код (SVO).

    LED уже есть в AIRPORTS conftest — добавляем только рейс LED→KZN.
    """
    _add_flight(transport_state, {
        "flight_id": "SU-700",
        "origin": "LED",
        "destination": "KZN",
        "departure_at": "2026-10-11T08:00:00+03:00",
        "arrival_at": "2026-10-11T10:00:00+03:00",
        "direct": True,
        "price": 5000,
        "currency": "RUB",
        "seats_available": 3,
    })
    _kzn_1110(transport_state)
    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin=_side(code="SVO"),
            destination=_side(code="KZN"),
            date="2026-10-10",
        ),
        nlu_json(
            intent="book",
            origin=_side(city="Санкт-Петербург"),
            date="2026-10-11",
            utterance="забронируй самый дешёвый из Санкт-Петербурга на 11 октября",
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post(
                "/chat", json=_payload("Найди рейсы из SVO в KZN на 10 октября")
            )
            book = await client.post(
                "/chat",
                json=_payload(
                    "Забронируй самый дешёвый из Санкт-Петербурга на 11 октября"
                ),
            )
            assert book.status_code == 200
            assert transport_state["bookings"], book.json()["answer"]
            booking = next(iter(transport_state["bookings"].values()))
            assert (
                transport_state["flights"][booking["flight_id"]]["origin"]
                == "LED"
            )

    run(scenario())



def test_transfers_only_cheapest_refuses_when_all_direct(
    app, fake_llm, transport_state
):
    """Пересадок на маршруте нет → честный отказ со списком, брони нет.

    На main: transfers_only игнорируется, «самый дешёвый» = min(price)
    по всем → молчаливая бронь прямого U6-1722 (дефект ревьюера).
    """
    _aer(transport_state)
    fake_llm.scripted_answers = [
        _transfers_search(),
        nlu_json(
            intent="book",
            transfers_only=True,
            utterance="забронируй самый дешёвый с пересадкой",
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post(
                "/chat",
                json=_payload(
                    "Найди рейсы из SVO в AER на 11 октября только с пересадкой"
                ),
            )
            book = await client.post(
                "/chat",
                json=_payload("Забронируй самый дешёвый с пересадкой"),
            )
            assert book.status_code == 200
            assert transport_state["bookings"] == {}, book.json()["answer"]

    run(scenario())


def test_explicit_violating_choice_asks_then_yes_books(
    app, fake_llm, transport_state
):
    """Явный номер нарушающего рейса → вопрос; «да» → бронь с предупреждением.

    До вопроса create_booking не вызывается; после «да» — ровно один вызов.
    """
    _aer(transport_state)
    before = _tool("create_booking")
    fake_llm.scripted_answers = [
        _transfers_search(),
        nlu_json(intent="book", flight_choice=1, utterance="забронируй 1"),
        nlu_json(intent="small_talk", confirm=True, utterance="да"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post(
                "/chat",
                json=_payload(
                    "Найди рейсы из SVO в AER на 11 октября только с пересадкой"
                ),
            )
            question = await client.post(
                "/chat", json=_payload("Забронируй 1")
            )
            assert transport_state["bookings"] == {}
            assert _tool("create_booking") == before
            assert "да" in question.json()["answer"].lower()
            answer = await client.post("/chat", json=_payload("да"))
            assert len(transport_state["bookings"]) == 1
            assert "не соответствует" in answer.json()["answer"].lower()
            assert _tool("create_booking") == before + 1

    run(scenario())


def test_explicit_violating_choice_no_books_nothing(
    app, fake_llm, transport_state
):
    """«Нет» на вопрос → ноль броней и ноль вызовов create_booking."""
    _aer(transport_state)
    before = _tool("create_booking")
    fake_llm.scripted_answers = [
        _transfers_search(),
        nlu_json(intent="book", flight_choice=1, utterance="забронируй 1"),
        nlu_json(intent="small_talk", confirm=False, utterance="нет"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post(
                "/chat",
                json=_payload(
                    "Найди рейсы из SVO в AER на 11 октября только с пересадкой"
                ),
            )
            await client.post("/chat", json=_payload("Забронируй 1"))
            await client.post("/chat", json=_payload("нет"))
            assert transport_state["bookings"] == {}
            assert _tool("create_booking") == before

    run(scenario())



def test_book_choice_zero_gives_range_hint(app, fake_llm, transport_state):
    """На main парсер режет 0 (_clean_int >= 1) → общее уточнение."""
    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin=_side(city="Москва"),
            destination=_side(city="Казань"),
            date="2026-10-10",
        ),
        nlu_json(intent="book", flight_choice=0, utterance="забронируй 0"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post(
                "/chat",
                json=_payload("Найди рейсы из Москвы в Казань на 10 октября"),
            )
            answer = await client.post(
                "/chat", json=_payload("Забронируй 0")
            )
            assert "от 1 до" in answer.json()["answer"]
            assert transport_state["bookings"] == {}

    run(scenario())


def test_cancel_choice_zero_gives_range_hint(app, fake_llm, transport_state):
    _add_booking(transport_state, "booking-001", "SU-100")
    fake_llm.scripted_answers = [
        nlu_json(intent="cancel", booking_choice=0, utterance="отмени 0"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload("Отмени 0"))
            assert "от 1 до" in answer.json()["answer"]
            assert (
                transport_state["bookings"]["booking-001"]["status"]
                == "confirmed"
            )

    run(scenario())



def test_sold_out_counts_attempt_without_booking(app, fake_llm, transport_state):
    """Мест нет → 409 → извинение с HTTP 200, но create_booking учтён."""
    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin=_side(city="Москва"),
            destination=_side(city="Казань"),
            date="2026-10-10",
        ),
        nlu_json(
            intent="book", flight_id="SU-100", utterance="забронируй SU-100"
        ),
    ]
    before = _tool("create_booking")

    async def scenario():
        async with async_client(app) as client:
            await client.post(
                "/chat",
                json=_payload("Найди рейсы из Москвы в Казань на 10 октября"),
            )
            transport_state["flights"]["SU-100"]["seats_available"] = 0
            answer = await client.post(
                "/chat", json=_payload("Забронируй SU-100")
            )
            assert answer.status_code == 200
            assert transport_state["bookings"] == {}
            assert _tool("create_booking") == before + 1
            errors = REGISTRY.get_sample_value(
                "booking_service_errors_total", {"error_type": "conflict"}
            )
            assert errors == 1.0

    run(scenario())


def test_duplicate_booking_is_honest_and_counts_attempt(
    app, fake_llm, transport_state
):
    """Повторная бронь того же рейса → доменный отказ, обе попытки учтены."""
    before = _tool("create_booking")
    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin=_side(city="Москва"),
            destination=_side(city="Казань"),
            date="2026-10-10",
        ),
        nlu_json(
            intent="book", flight_id="DP-300", utterance="забронируй DP-300"
        ),
        nlu_json(
            intent="book", flight_id="DP-300", utterance="забронируй DP-300"
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post(
                "/chat",
                json=_payload("Найди рейсы из Москвы в Казань на 10 октября"),
            )
            first = await client.post(
                "/chat", json=_payload("Забронируй DP-300")
            )
            assert "создано" in first.json()["answer"]
            second = await client.post(
                "/chat", json=_payload("Забронируй DP-300")
            )
            assert second.status_code == 200
            assert "не получилось" in second.json()["answer"].lower()
            assert len(transport_state["bookings"]) == 1
            assert _tool("create_booking") == before + 2
            errors = REGISTRY.get_sample_value(
                "booking_service_errors_total", {"error_type": "conflict"}
            )
            assert errors == 1.0

    run(scenario())



def test_dashboard_min_interval_and_range_totals():
    """Панели increase-серий: Min interval 1m + stat-панель точного итога.

    Пол $__rate_interval = 4×scrape: при шаге 5–10s окно (20s) шире шага
    в 4/2 раза → скачок считается окно/шаг раз. Min interval 1m убирает
    эти режимы; точный итог за период — одно окно increase(...[$__range]).
    """
    data = json.loads(
        (ROOT / "observability/grafana/dashboards/ai-flight-assistant.json")
        .read_text(encoding="utf-8")
    )
    panels = {p["id"]: p for p in data["panels"]}
    for pid in (1, 3, 4, 5):
        panel = panels[pid]
        assert panel.get("interval") == "1m", (
            f"панель {pid}: нужен Min interval 1m"
        )
        for target in panel["targets"]:
            assert "[5m]" not in target["expr"], (
                f"панель {pid}/{target['refId']}: фиксированное окно [5m]"
            )
            assert "[1m]" not in target["expr"], (
                f"панель {pid}/{target['refId']}: фиксированное окно [1m]"
            )
    assert any(
        "$__range" in t.get("expr", "")
        for p in data["panels"]
        for t in p.get("targets", [])
    ), "нужна stat-панель точного итога increase(...[$__range])"


def test_datasource_scrape_interval_declared():
    """$__rate_interval должен знать scrape=5s (иначе дефолт 15s → окно 60s)."""
    text = (
        ROOT / "observability/grafana/provisioning/datasources/prometheus.yml"
    ).read_text(encoding="utf-8")
    assert "timeInterval" in text and "5s" in text

def test_transfers_only_overrides_direct_preference(app, fake_llm, transport_state):
    """prefs «только прямые» + явное «только с пересадкой» → пересадка бронируется."""
    fake_llm.scripted_answers = [
        nlu_json(intent="set_preferences", direct_only=True,
                 utterance="только прямые"),
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10",
                 transfers_only=True,
                 utterance="найди рейсы только с пересадкой"),
        nlu_json(intent="book", transfers_only=True,
                 utterance="забронируй самый дешёвый с пересадкой"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload("Только прямые рейсы"))
            search = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября только с пересадкой"))
            answer = search.json()["answer"]
            assert "S7-210" in answer
            assert "рейс прямой" in answer
            book = await client.post("/chat", json=_payload(
                "Забронируй самый дешёвый с пересадкой"))
            assert book.status_code == 200
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "S7-210"

    run(scenario())


def test_transfers_constraint_carries_into_unqualified_book(
    app, fake_llm, transport_state
):
    """Условие «только с пересадкой» из поиска действует в брони без уточнений."""
    _aer(transport_state)
    transport_state["flights"]["S7-900"] = {
        "flight_id": "S7-900", "origin": "SVO", "destination": "AER",
        "departure_at": "2026-10-11T07:00:00+03:00",
        "arrival_at": "2026-10-11T13:00:00+03:00",
        "direct": False, "price": 4000, "currency": "RUB",
        "seats_available": 5,
    }
    fake_llm.scripted_answers = [
        _transfers_search(),
        nlu_json(intent="book", utterance="забронируй самый дешёвый"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Найди рейсы из SVO в AER на 11 октября только с пересадкой"))
            book = await client.post("/chat", json=_payload(
                "Забронируй самый дешёвый"))
            assert book.status_code == 200
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "S7-900"

    run(scenario())

def test_rules_mode_zero_choice_gives_range_hint(app, fake_llm, transport_state):
    """Демо-режим (rules): «забронируй 0» → подсказка диапазона, брони нет.

    Scripted-тесты проверяют parse_slots, но в LLM_FAKE_ENABLED=1 номер
    извлекается правилами fake.py — этот путь нужен отдельной защитой.
    """
    fake_llm.scripted_answers = []

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            answer = await client.post("/chat", json=_payload("Забронируй 0"))
            assert "от 1 до" in answer.json()["answer"]
            assert transport_state["bookings"] == {}

    run(scenario())
