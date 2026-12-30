# Запуск: uv run pytest tests/test_review_matrix2.py -q
"""Дополнительная матрица «идей ревьювера» — продолжение test_review_matrix.py.

Группы (каждая = отдельный класс замечаний, который ревьювер может проверить):
A — слияние контекста при book (продолжение L1/L2): смена даты, бюджет
     показанного списка, поведение после неудачного повторного поиска;
B — устойчивость парсера NLU к типовым огрехам модели (строковые числа,
     даты без ведущего нуля, JSON в markdown-блоке, unknown intent);
C — предпочтения: уточняющий вопрос при явном выборе рейса сверх
     бюджета (R6.2 — бюджетный аналог L4a/L4b из test_review_matrix.py:
     красный на main, зелёный после фикса подтверждения), семантика
     direct_only=False («с пересадками тоже» ≠ «только с пересадками»),
     удаление предпочтения (R7 — xfail до схемного решения);
D — отмена: чужая бронь, несуществующий ID, все отменены, сброс
     ожидающего подтверждения посторонней репликой, выход за диапазон;
E — справочник и маршруты: несколько аэропортов у города, неизвестный
     город/код, вылет=прилёт, дата вне диапазона данных, код в нижнем
     регистре, неполные слоты;
F — бронирование «с нуля»: one-shot бронь, бронь по ID без поиска,
     маршрут без даты, номер вне диапазона, детерминизм при равных ценах;
G — HTTP-контракт и метрики: 422 без вызова LLM, латентность и токены
     успешного запроса, полнота счётчиков инструментов, метка timeout;
H — rules-режим заглушки LLM (демо без API-ключа) — полный путь юзера;
I — «двойной клик»: параллельная бронь одного рейса в одной сессии.

Тесты, которые ОЖИДАННО падают на текущем main, помечены в docstring
«ДЕФЕКТ:» — они документируют поведение, которое ревьювер может
счесть несоответствием. test_c3 помечен xfail(strict=True): удаление
предпочтения не выражается текущей схемой NLU (Slots не отличает
явный null от пропущенного поля) — это будущая работа R7, и XPASS
после схемного решения напомнит снять метку. Остальные —
регрессионная броня.
"""

import asyncio
import json

import pytest
from prometheus_client import REGISTRY

from tests.conftest import async_client, nlu_json, run

USER = "user-42"
SESSION = "session-7"


def _payload(message, user=USER, session=SESSION):
    return {"user_id": user, "session_id": session, "message": message}


def _side(city=None, code=None, name=None):
    """Сторона маршрута в формате схемы NLU."""
    return {"city": city, "code": code, "airport_name": name}


def _add_flight(transport_state, flight):
    transport_state["flights"][flight["flight_id"]] = dict(flight)


def _add_booking(transport_state, booking_id, flight_id, user=USER,
                 status="confirmed"):
    transport_state["bookings"][booking_id] = {
        "booking_id": booking_id,
        "user_id": user,
        "flight_id": flight_id,
        "status": status,
        "created_at": "2026-10-10T09:30:00+03:00",
    }


def _aer(transport_state):
    """Аэропорт Сочи в справочнике (без рейсов — для честных «не найдено»)."""
    if not any(a["code"] == "AER" for a in transport_state["airports"]):
        transport_state["airports"].append(
            {"code": "AER", "name": "Сочи", "city": "Сочи"}
        )


# ---------------------------------------------------------------- A. Контекст


def test_a1_book_new_date_researches_same_route(app, fake_llm, transport_state):
    """Смена только даты → повторный поиск того же маршрута.

    Идея ревьювера: «забронируй на 1 ноября» после поиска на 10 октября
    должен забронировать рейс на 1 ноября, а не рейс из старого списка.
    """
    _add_flight(transport_state, {
        "flight_id": "SU-900",
        "origin": "SVO", "destination": "KZN",
        "departure_at": "2026-11-01T09:00:00+03:00",
        "arrival_at": "2026-11-01T10:30:00+03:00",
        "direct": True, "price": 11000, "currency": "RUB",
        "seats_available": 5,
    })
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
        nlu_json(intent="book", date="2026-11-01",
                 utterance="забронируй самый дешёвый на 1 ноября"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            book = await client.post("/chat", json=_payload(
                "Забронируй самый дешёвый на 1 ноября"))
            assert book.status_code == 200
            assert transport_state["bookings"], book.json()["answer"]
            booking = next(iter(transport_state["bookings"].values()))
            flight = transport_state["flights"][booking["flight_id"]]
            assert booking["flight_id"] == "SU-900"
            assert flight["departure_at"][:10] == "2026-11-01"

    run(scenario())


def test_a2_book_cheapest_respects_search_budget(app, fake_llm, transport_state):
    """Бюджет показанного списка действует и в «самом дешёвом».

    Идея ревьювера: поиск «до 10 000» исключил SU-100 из подходящих —
    последующее «забронируй самый дешёвый» не должно его возвращать.
    """
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10",
                 max_budget=10000),
        nlu_json(intent="book", utterance="забронируй самый дешёвый"),
    ]

    async def scenario():
        async with async_client(app) as client:
            search = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября до 10000"))
            assert "превышает" in search.json()["answer"]
            book = await client.post("/chat", json=_payload(
                "Забронируй самый дешёвый"))
            assert book.status_code == 200
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "S7-210"

    run(scenario())


def test_a3_failed_research_keeps_last_list_for_choice(
    app, fake_llm, transport_state
):
    """После неудачного повторного поиска «забронируй 1» берёт последний
    показанный список, и в ответе виден полный маршрут.

    Идея ревьювера: «забронируй в Сочи на 12 октября» → рейсов нет →
    «забронируй 1» — по какому списку бронруем? Ответ должен показывать
    бронь с маршрутом, чтобы пользователь видел, что именно бронирует.
    """
    _aer(transport_state)
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
        nlu_json(intent="book", destination=_side(city="Сочи"),
                 date="2026-10-12",
                 utterance="забронируй самый дешёвый в Сочи на 12 октября"),
        nlu_json(intent="book", flight_choice=1, utterance="забронируй 1"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            failed = await client.post("/chat", json=_payload(
                "Забронируй самый дешёвый в Сочи на 12 октября"))
            assert "не найдено" in failed.json()["answer"].lower()
            book = await client.post("/chat", json=_payload("Забронируй 1"))
            assert book.status_code == 200
            booking = next(iter(transport_state["bookings"].values()))
            # №1 в показанном списке — самый дешёвый S7-210 (сортировка по цене).
            assert booking["flight_id"] == "S7-210"
            # Пользователь видит, что именно забронировано.
            assert "SVO → KZN" in book.json()["answer"]

    run(scenario())


# ------------------------------------------------- B. Устойчивость парсера NLU


def test_b1_string_flight_choice_is_coerced(app, fake_llm, transport_state):
    """ДЕФЕКТ: номер рейса строкой ("2") молча теряется парсером.

    Идея ревьювера: реальные модели иногда возвращают числа строками,
    несмотря на схему. «Забронируй второй» превращается в «какой рейс
    забронировать?» — выбор пользователя потерян без причины.
    """
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
        nlu_json(intent="book", flight_choice="2",
                 utterance="забронируй второй"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            book = await client.post("/chat", json=_payload(
                "Забронируй второй"))
            assert book.status_code == 200
            assert transport_state["bookings"], book.json()["answer"]
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "DP-300"

    run(scenario())


def test_b2_non_padded_date_is_coerced(app, fake_llm, transport_state):
    """ДЕФЕКТ: дата без ведущего нуля ("2026-11-5") отбрасывается.

    Идея ревьювера: на «5 ноября» модель вернула "2026-11-5" — агент
    просит уточнить дату, которую пользователь уже назвал.
    """
    _add_flight(transport_state, {
        "flight_id": "SU-800",
        "origin": "SVO", "destination": "KZN",
        "departure_at": "2026-11-05T09:00:00+03:00",
        "arrival_at": "2026-11-05T10:30:00+03:00",
        "direct": True, "price": 9000, "currency": "RUB",
        "seats_available": 5,
    })
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-11-5"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 5 ноября"))
            assert answer.status_code == 200
            assert "SU-800" in answer.json()["answer"]

    run(scenario())


def test_b3_string_budget_is_coerced(app, fake_llm, transport_state):
    """ДЕФЕКТ: бюджет строкой ("10000") молча не сохраняется.

    Идея ревьювера: «бюджет до 10000» → модель вернула строку → агент
    отвечает «скажите предпочтение», хотя preference названо.
    """
    fake_llm.scripted_answers = [
        nlu_json(intent="set_preferences", max_budget="10000",
                 utterance="бюджет до 10000"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Бюджет до 10000 рублей"))
            assert answer.status_code == 200
            assert "Запомнил" in answer.json()["answer"]

    run(scenario())


def test_b4_markdown_fenced_json_is_parsed(app, fake_llm, transport_state):
    """JSON, обёрнутый в ```json ... ```, разбирается корректно."""
    fake_llm.scripted_answers = [
        "```json\n"
        + nlu_json(intent="search", origin=_side(city="Москва"),
                   destination=_side(city="Казань"), date="2026-10-10")
        + "\n```"
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            assert answer.status_code == 200
            assert "SU-100" in answer.json()["answer"]

    run(scenario())


def test_b5_unknown_intent_falls_back_helpfully(app, fake_llm, transport_state):
    """intent="unknown" → полезный fallback вместо ошибки/тишины."""
    fake_llm.scripted_answers = [
        nlu_json(intent="unknown", utterance="что ты умеешь"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Что ты умеешь?"))
            assert answer.status_code == 200
            assert "Я помогу найти рейсы" in answer.json()["answer"]

    run(scenario())


# -------------------------------------------------------- C. Предпочтения


def test_c1_explicit_choice_over_budget_asks_then_books(
    app, fake_llm, transport_state
):
    """ДЕФЕКТ (R6.2): явный выбор сверх бюджета → вопрос; «да» → бронь.

    Идея ревьювера: пользователь сам назвал номер дорогого рейса — агент
    не должен ни молча бронить, ни отказывать: сначала уточняющий вопрос
    с указанием нарушенного условия, после «да» — бронь с честным
    предупреждением. Бюджетный аналог L4a/L4b (там — пересадки):
    красный на текущем main (бронирует сразу), зелёный после фикса
    подтверждения перед бронью. Контракт «да» тот же, что в L4a:
    intent=small_talk + confirm=True.
    """
    before = REGISTRY.get_sample_value(
        "agent_tool_calls_total", {"tool": "create_booking"}) or 0.0
    fake_llm.scripted_answers = [
        nlu_json(intent="set_preferences", max_budget=10000,
                 utterance="бюджет до 10000"),
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
        nlu_json(intent="book", flight_choice=3, utterance="забронируй 3"),
        nlu_json(intent="small_talk", confirm=True, utterance="да"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload("Бюджет до 10000"))
            search = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            # SU-100 (12 000) показан третьим с пометкой о превышении.
            assert "превышает бюджет" in search.json()["answer"]
            question = await client.post("/chat", json=_payload(
                "Забронируй 3"))
            # До явного «да» — ни брони, ни вызова инструмента; вопрос
            # объясняет, какое именно условие нарушено.
            assert transport_state["bookings"] == {}
            assert "превышает бюджет" in question.json()["answer"]
            answer = await client.post("/chat", json=_payload("да"))
            assert answer.status_code == 200
            assert "превышает бюджет" in answer.json()["answer"]
            assert len(transport_state["bookings"]) == 1
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "SU-100"
            after = REGISTRY.get_sample_value(
                "agent_tool_calls_total", {"tool": "create_booking"}) or 0.0
            assert after == before + 1

    run(scenario())


def test_c2_preference_transfers_ok_is_not_transfers_only(
    app, fake_llm, transport_state
):
    """direct_only=False («с пересадками тоже») не означает «только
    с пересадками»: прямые рейсы остаются подходящими, без пометок.

    Идея ревьювера: три состояния фильтра должны различаться; False —
    снятие фильтра, а не инверсия.
    """
    fake_llm.scripted_answers = [
        nlu_json(intent="set_preferences", direct_only=False,
                 utterance="показывай рейсы с пересадками"),
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Показывай рейсы с пересадками"))
            search = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            answer = search.json()["answer"]
            assert "не соответствуют" not in answer
            assert "SU-100" in answer  # прямой рейс тоже подходит
            assert "S7-210" in answer

    run(scenario())


@pytest.mark.xfail(
    reason="R7: удаление предпочтения не выражается схемой NLU — "
           "Slots не отличает явный null от пропущенного поля",
    strict=True,
)
def test_c3_remove_budget_preference(app, fake_llm, transport_state):
    """R7 (будущая работа): снять сохранённое предпочтение невозможно.

    Идея ревьювера: «сними ограничение бюджета» — стандартное действие.
    Сейчас NLU не умеет выражать удаление: агент просит назвать
    предпочтение, а старый бюджет продолжает фильтровать поиск.
    Тест фиксирует целевое поведение на случай схемного решения
    (явный маркер удаления в set_preferences, например cleared-поля);
    strict=True превратит XPASS в FAIL и напомнит снять метку, когда
    решение появится.
    """
    fake_llm.scripted_answers = [
        nlu_json(intent="set_preferences", max_budget=8000,
                 utterance="бюджет до 8000"),
        nlu_json(intent="set_preferences", max_budget=None,
                 utterance="сними ограничение бюджета"),
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload("Бюджет до 8000"))
            removed = await client.post("/chat", json=_payload(
                "Сними ограничение бюджета"))
            assert "Запомнил" in removed.json()["answer"]
            search = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            # Бюджет больше не должен фильтровать показ.
            assert "превышает" not in search.json()["answer"]

    run(scenario())


# ------------------------------------------------------------- D. Отмена


def test_d1_cancel_foreign_booking_is_rejected(app, fake_llm, transport_state):
    """Пользователь не может отменить чужую бронь по её ID.

    Идея ревьювера: изоляция данных — booking-001 принадлежит другому
    пользователю; ответ честный, бронь владельца не тронута.
    """
    _add_booking(transport_state, "booking-001", "SU-100", user="owner-1")
    fake_llm.scripted_answers = [
        nlu_json(intent="cancel", booking_id="booking-001",
                 utterance="отмени booking-001"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Отмени бронирование booking-001"))
            assert answer.status_code == 200
            body = answer.json()["answer"].lower()
            # Честный ответ: у злоумышленника нет броней (ID даже не проверяется).
            assert "нет бронирований" in body or "не найдено" in body
            assert (
                transport_state["bookings"]["booking-001"]["status"]
                == "confirmed"
            )

    run(scenario())


def test_d2_cancel_unknown_id_is_honest(app, fake_llm, transport_state):
    """Отмена несуществующего ID — честный отказ, брони не тронуты."""
    _add_booking(transport_state, "booking-001", "SU-100")
    fake_llm.scripted_answers = [
        nlu_json(intent="cancel", booking_id="booking-999",
                 utterance="отмени booking-999"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Отмени бронирование booking-999"))
            assert answer.status_code == 200
            assert "не найдено" in answer.json()["answer"].lower()
            assert (
                transport_state["bookings"]["booking-001"]["status"]
                == "confirmed"
            )

    run(scenario())


def test_d3_cancel_when_all_cancelled_says_no_active(
    app, fake_llm, transport_state
):
    """Все брони отменены → «нет активных», а не новый вопрос."""
    _add_booking(transport_state, "booking-001", "SU-100",
                 status="cancelled")
    fake_llm.scripted_answers = [
        nlu_json(intent="cancel", utterance="отмени бронирование"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Отмени бронирование"))
            assert answer.status_code == 200
            assert "нет активных" in answer.json()["answer"].lower()

    run(scenario())


def test_d4_distraction_clears_cancel_confirmation(
    app, fake_llm, transport_state
):
    """«Да» после посторонней реплики не отменяет бронь.

    Идея ревьювера: агент спросил «Отменить его?», пользователь ушёл в
    сторону («а какая погода…»), вернулся с «да» — старое подтверждение
    не должно срабатывать.
    """
    _add_booking(transport_state, "booking-001", "SU-100")
    fake_llm.scripted_answers = [
        nlu_json(intent="cancel", utterance="отмени бронирование"),
        nlu_json(intent="small_talk", utterance="а какая погода в Сочи?"),
        nlu_json(intent="cancel", confirm=True, utterance="да"),
    ]

    async def scenario():
        async with async_client(app) as client:
            question = await client.post("/chat", json=_payload(
                "Отмени бронирование"))
            assert "да" in question.json()["answer"].lower()
            await client.post("/chat", json=_payload(
                "А какая погода в Сочи?"))
            answer = await client.post("/chat", json=_payload("Да"))
            assert answer.status_code == 200
            assert "отменено" not in answer.json()["answer"].lower()
            assert (
                transport_state["bookings"]["booking-001"]["status"]
                == "confirmed"
            )

    run(scenario())


def test_d5_cancel_choice_out_of_range_gives_hint(
    app, fake_llm, transport_state
):
    """«Отмени 5» при двух бронях → подсказка диапазона, ничего не отменено."""
    _add_booking(transport_state, "booking-001", "SU-100")
    _add_booking(transport_state, "booking-002", "S7-210")
    fake_llm.scripted_answers = [
        nlu_json(intent="list_bookings", utterance="покажи бронирования"),
        nlu_json(intent="cancel", booking_choice=5, utterance="отмени 5"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Покажи мои бронирования"))
            answer = await client.post("/chat", json=_payload("Отмени 5"))
            assert answer.status_code == 200
            assert "от 1 до 2" in answer.json()["answer"]
            assert (
                transport_state["bookings"]["booking-001"]["status"]
                == "confirmed"
            )
            assert (
                transport_state["bookings"]["booking-002"]["status"]
                == "confirmed"
            )

    run(scenario())


# --------------------------------------------- E. Справочник и маршруты


def test_e1_multi_airport_city_searches_both_airports(
    app, fake_llm, transport_state
):
    """Город с двумя аэропортами: поиск охватывает оба.

    Идея ревьювера: «из Москвы» — это SVO и DME; если дешевле вылетать
    из Домодедово, агент должен его показать и забронировать.
    """
    _add_flight(transport_state, {
        "flight_id": "U6-500",
        "origin": "DME", "destination": "KZN",
        "departure_at": "2026-10-10T07:00:00+03:00",
        "arrival_at": "2026-10-10T08:40:00+03:00",
        "direct": True, "price": 7000, "currency": "RUB",
        "seats_available": 9,
    })
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
        nlu_json(intent="book", utterance="забронируй самый дешёвый"),
    ]

    async def scenario():
        async with async_client(app) as client:
            search = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            answer = search.json()["answer"]
            assert "U6-500" in answer  # рейс из DME показан
            assert "Самый дешёвый подходящий — U6-500" in answer
            book = await client.post("/chat", json=_payload(
                "Забронируй самый дешёвый"))
            assert book.status_code == 200
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "U6-500"

    run(scenario())


def test_e2_unknown_city_is_honest(app, fake_llm, transport_state):
    """Неизвестный город → честный отказ с названием города."""
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Париж"), date="2026-10-10"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Париж на 10 октября"))
            assert answer.status_code == 200
            assert "Не нашёл город «Париж»" in answer.json()["answer"]

    run(scenario())


def test_e3_unknown_airport_code_is_honest(app, fake_llm, transport_state):
    """Незнакомый код аэропорта → честный отказ с этим кодом."""
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(code="SVO"),
                 destination=_side(code="XXX"), date="2026-10-10"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Найди рейсы из SVO в XXX на 10 октября"))
            assert answer.status_code == 200
            assert "Аэропорт с кодом XXX не найден" in answer.json()["answer"]

    run(scenario())


def test_e4_same_city_route_is_honest(app, fake_llm, transport_state):
    """Вылет и прилёт в одном городе → честное «не найдено» с подсказкой
    о диапазоне дат, без падения."""
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Москва"), date="2026-10-10"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Москву на 10 октября"))
            assert answer.status_code == 200
            body = answer.json()["answer"]
            assert "не найдено" in body.lower()
            assert "с 10 октября по 8 ноября" in body

    run(scenario())


def test_e5_date_outside_data_range_gives_range_hint(
    app, fake_llm, transport_state
):
    """Дата вне данных → подсказка о доступном диапазоне дат."""
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-20"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 20 октября"))
            assert answer.status_code == 200
            body = answer.json()["answer"]
            assert "не найдено" in body.lower()
            assert "с 10 октября по 8 ноября 2026 года" in body

    run(scenario())


def test_e6_lowercase_airport_code_resolved(app, fake_llm, transport_state):
    """Код аэропорта в нижнем регистре ("svo") распознаётся."""
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(code="svo"),
                 destination=_side(city="Казань"), date="2026-10-10"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Что летит из svo в Казань на 10 октября?"))
            assert answer.status_code == 200
            assert "SU-100" in answer.json()["answer"]

    run(scenario())


def test_e7_search_missing_slots_lists_all_missing(
    app, fake_llm, transport_state
):
    """Неполный поиск перечисляет все недостающие поля сразу."""
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва")),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы"))
            assert answer.status_code == 200
            body = answer.json()["answer"]
            assert "город назначения" in body
            assert "дату вылета" in body

    run(scenario())


# ------------------------------------------------ F. Бронирование «с нуля»


def test_f1_one_shot_booking_without_prior_search(app, fake_llm, transport_state):
    """Бронь одним сообщением с полным маршрутом — без предварительного
    поиска; цена отформатирована с разделителем разрядов."""
    fake_llm.scripted_answers = [
        nlu_json(intent="book", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10",
                 utterance="забронируй самый дешёвый рейс из Москвы в Казань"
                           " на 10 октября"),
    ]

    async def scenario():
        async with async_client(app) as client:
            book = await client.post("/chat", json=_payload(
                "Забронируй самый дешёвый рейс из Москвы в Казань"
                " на 10 октября"))
            assert book.status_code == 200
            answer = book.json()["answer"]
            assert "создано" in answer
            assert "8 000 руб." in answer  # format_price с пробелом
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "S7-210"

    run(scenario())


def test_f2_book_by_flight_id_without_context_asks_to_search(
    app, fake_llm, transport_state
):
    """«Забронируй SU-100» без поиска и маршрута → предложение сначала
    найти; инструмент бронирования не вызывается."""
    before = REGISTRY.get_sample_value(
        "agent_tool_calls_total", {"tool": "create_booking"}) or 0.0
    fake_llm.scripted_answers = [
        nlu_json(intent="book", flight_id="SU-100",
                 utterance="забронируй SU-100"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Забронируй SU-100"))
            assert answer.status_code == 200
            assert "Сначала найдём рейс" in answer.json()["answer"]
            assert transport_state["bookings"] == {}
            after = REGISTRY.get_sample_value(
                "agent_tool_calls_total", {"tool": "create_booking"}) or 0.0
            assert after == before

    run(scenario())


def test_f3_book_route_without_date_asks_to_search(
    app, fake_llm, transport_state
):
    """Маршрут есть, даты нет, списка нет → «сначала найдём рейс»,
    а не поиск с пустой датой."""
    fake_llm.scripted_answers = [
        nlu_json(intent="book", origin=_side(city="Москва"),
                 destination=_side(city="Казань"),
                 utterance="забронируй рейс из Москвы в Казань"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Забронируй рейс из Москвы в Казань"))
            assert answer.status_code == 200
            assert "Сначала найдём рейс" in answer.json()["answer"]
            assert transport_state["bookings"] == {}

    run(scenario())


def test_f4_flight_choice_out_of_range_gives_hint(
    app, fake_llm, transport_state
):
    """«Забронируй 5» при трёх рейсах → подсказка диапазона, брони нет."""
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
        nlu_json(intent="book", flight_choice=5, utterance="забронируй 5"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            answer = await client.post("/chat", json=_payload(
                "Забронируй 5"))
            assert answer.status_code == 200
            assert "от 1 до 3" in answer.json()["answer"]
            assert transport_state["bookings"] == {}

    run(scenario())


def test_f5_cheapest_tie_breaks_by_earlier_departure(
    app, fake_llm, transport_state
):
    """Равные цены → детерминизм: бронь уходит рейсу с более ранним
    вылетом (сортировка по цене и времени)."""
    _add_flight(transport_state, {
        "flight_id": "U6-600",
        "origin": "SVO", "destination": "KZN",
        "departure_at": "2026-10-10T05:00:00+03:00",
        "arrival_at": "2026-10-10T06:30:00+03:00",
        "direct": True, "price": 8000, "currency": "RUB",
        "seats_available": 9,
    })
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
        nlu_json(intent="book", utterance="забронируй самый дешёвый"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            book = await client.post("/chat", json=_payload(
                "Забронируй самый дешёвый"))
            assert book.status_code == 200
            booking = next(iter(transport_state["bookings"].values()))
            assert booking["flight_id"] == "U6-600"

    run(scenario())


# ------------------------------------------- G. HTTP-контракт и метрики


def test_g1_validation_rejects_bad_payload_without_llm(
    app, fake_llm, transport_state
):
    """Кириллица в user_id, пустое и отсутствующее поле → 422, и LLM
    ни разу не вызывается.

    call_count — публичное свойство FakeLLMClient (llm/fake.py),
    фикстура создаёт новый экземпляр на каждый тест, поэтому ноль
    детерминирован. Контракт user_id в app.py строгий
    (pattern ^[A-Za-z0-9_-]{1,64}$): кириллица отбивается валидацией
    до агента — дыры контракта нет, ожидание 422 верное.
    """
    fake_llm.scripted_answers = []

    async def scenario():
        async with async_client(app) as client:
            bad_user = await client.post("/chat", json={
                "user_id": "пользователь", "session_id": "s",
                "message": "привет",
            })
            empty_message = await client.post("/chat", json={
                "user_id": "u1", "session_id": "s", "message": "",
            })
            no_session = await client.post("/chat", json={
                "user_id": "u1", "message": "привет",
            })
            assert bad_user.status_code == 422
            assert empty_message.status_code == 422
            assert no_session.status_code == 422
            assert fake_llm.call_count == 0

    run(scenario())


def test_g2_success_metrics_latency_and_tokens(app, fake_llm, transport_state):
    """Успешный запрос: латентность агента и расход токенов в метриках."""
    fake_llm.scripted_answers = [
        nlu_json(intent="small_talk", utterance="привет"),
    ]

    async def scenario():
        # Гистограмма латентности не сбрасывается reset_metrics (в отличие
        # от счётчиков) — проверяем прирост за запрос, а не абсолютное
        # значение. Токены меряем дельтой по той же причине: сегодня
        # isolated_metrics сбрасывает и llm_token_usage_total (metrics.py),
        # но дельта не зависит от полноты сброса и порядка тестов.
        before = REGISTRY.get_sample_value(
            "ai_request_latency_seconds_count", {"endpoint": "/chat"}) or 0.0
        before_tokens = REGISTRY.get_sample_value(
            "llm_token_usage_total",
            {"model": "fake-model", "endpoint": "/chat"},
        ) or 0.0
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload("Привет"))
            assert answer.status_code == 200
            latency = REGISTRY.get_sample_value(
                "ai_request_latency_seconds_count", {"endpoint": "/chat"})
            tokens = REGISTRY.get_sample_value(
                "llm_token_usage_total",
                {"model": "fake-model", "endpoint": "/chat"},
            )
            assert latency == before + 1.0
            # 100 input + 20 output на обращение по умолчанию (fake.py).
            assert tokens == before_tokens + 120.0

    run(scenario())


def test_g3_full_journey_counts_all_tools(app, fake_llm, transport_state):
    """Полный путь (поиск → бронь → список → отмена) считает все пять
    инструментов в agent_tool_calls_total.

    Зафиксированная зависимость: search_flights == 2 верна, пока в
    мок-справочнике conftest.AIRPORTS у Москвы ровно два аэропорта
    (SVO, DME) — движок ищет по каждому аэропорту города отдельно.
    При изменении справочника ожидание пересчитать.
    """
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
        nlu_json(intent="book", utterance="забронируй самый дешёвый"),
        nlu_json(intent="list_bookings", utterance="покажи бронирования"),
        nlu_json(intent="cancel", booking_id="booking-001",
                 utterance="отмени booking-001"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            await client.post("/chat", json=_payload(
                "Забронируй самый дешёвый"))
            await client.post("/chat", json=_payload(
                "Покажи мои бронирования"))
            await client.post("/chat", json=_payload(
                "Отмени бронирование booking-001"))

            def tool(name):
                return REGISTRY.get_sample_value(
                    "agent_tool_calls_total", {"tool": name}) or 0.0

            assert tool("list_airports") == 1.0
            assert tool("search_flights") == 2.0  # SVO→KZN и DME→KZN
            assert tool("create_booking") == 1.0
            assert tool("list_bookings") == 2.0   # список + ветка cancel
            assert tool("cancel_booking") == 1.0

    run(scenario())


def test_g4_timeout_error_metric_label(app, fake_llm, transport_state):
    """Таймаут сервиса бронирований → 502 и ошибка с меткой timeout."""
    transport_state["fail_mode"] = "timeout"
    before = REGISTRY.get_sample_value(
        "booking_service_errors_total", {"error_type": "timeout"}) or 0.0
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
    ]

    async def scenario():
        async with async_client(app) as client:
            answer = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            assert answer.status_code == 502
            errors = REGISTRY.get_sample_value(
                "booking_service_errors_total", {"error_type": "timeout"})
            # Дельта, а не абсолют — по той же причине, что и токены в g2.
            assert errors == before + 1.0

    run(scenario())


# --------------------------------------- H. Rules-режим (демо без ключа)


def test_h1_rules_mode_full_journey(app, fake_llm, transport_state):
    """Заглушка LLM без scripted-ответов: полный путь пользователя
    естественными фразами (демо-режим LLM_FAKE_ENABLED=1)."""
    fake_llm.scripted_answers = []

    async def scenario():
        async with async_client(app) as client:
            search = await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            assert search.status_code == 200
            assert "SU-100" in search.json()["answer"]

            book = await client.post("/chat", json=_payload(
                "Забронируй самый дешёвый"))
            assert book.status_code == 200
            assert "S7-210" in book.json()["answer"]
            assert (
                transport_state["flights"]["S7-210"]["seats_available"] == 8
            )

            listed = await client.post("/chat", json=_payload(
                "Покажи мои бронирования"))
            assert "booking-001" in listed.json()["answer"]

            cancel = await client.post("/chat", json=_payload(
                "Отмени бронирование 1"))
            assert "отменено" in cancel.json()["answer"].lower()
            # Место вернулось в продажу.
            assert (
                transport_state["flights"]["S7-210"]["seats_available"] == 9
            )

    run(scenario())


# ------------------------------------------------------ I. «Двойной клик»


def test_i1_double_click_books_once(app, fake_llm, transport_state):
    """Два параллельных «забронируй 1» в одной сессии: одна бронь,
    второй — честный конфликт; обе попытки в метрике.

    Идея ревьювера: двойной клик по кнопке не должен создавать дубль.
    """
    before = REGISTRY.get_sample_value(
        "agent_tool_calls_total", {"tool": "create_booking"}) or 0.0
    fake_llm.scripted_answers = [
        nlu_json(intent="search", origin=_side(city="Москва"),
                 destination=_side(city="Казань"), date="2026-10-10"),
        nlu_json(intent="book", flight_choice=1, utterance="забронируй 1"),
        nlu_json(intent="book", flight_choice=1, utterance="забронируй 1"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload(
                "Найди рейсы из Москвы в Казань на 10 октября"))
            first, second = await asyncio.gather(
                client.post("/chat", json=_payload("Забронируй 1")),
                client.post("/chat", json=_payload("Забронируй 1")),
            )
            answers = {first.json()["answer"], second.json()["answer"]}
            assert any("создано" in a for a in answers)
            assert any("не получилось" in a.lower() for a in answers)
            assert len(transport_state["bookings"]) == 1
            after = REGISTRY.get_sample_value(
                "agent_tool_calls_total", {"tool": "create_booking"}) or 0.0
            assert after == before + 2

    run(scenario())
