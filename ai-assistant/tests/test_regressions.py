"""Регрессионные тесты правок M1-M7, D1, O2-O4 (сначала красные).

Стиль O6: синхронные тесты + asyncio.run, без pytest-asyncio.
"""

import asyncio
import logging
import re

from prometheus_client import REGISTRY

from ai_assistant import metrics
from ai_assistant.jsonlog import build_logger, log_event
from ai_assistant.memory import MemoryStore
from tests.conftest import SEARCH_DATE, async_client, nlu_json, run


def _payload(user, session, message):
    return {"user_id": user, "session_id": session, "message": message}


# --- изоляция пользователей и сессий ---

def test_same_session_id_different_users_isolated(app, fake_llm, transport_state):
    fake_llm.scripted_answers = [
        nlu_json(intent="search",
                 origin={"city": "Москва", "code": None, "airport_name": None},
                 destination={"city": "Казань", "code": None, "airport_name": None},
                 date=None),
        nlu_json(intent="search",
                 origin={"city": None, "code": None, "airport_name": None},
                 destination={"city": None, "code": None, "airport_name": None},
                 date=SEARCH_DATE),
    ]

    async def scenario():
        async with async_client(app) as client:
            a = await client.post("/chat", json=_payload("user-1", "s", "Найди рейсы из Москвы в Казань"))
            b = await client.post("/chat", json=_payload("user-2", "s", "Покажи рейсы на 10 октября"))
            assert a.status_code == 200 and b.status_code == 200
            assert "дату" in a.json()["answer"].lower()
            # маршрут user-1 не всплыл у user-2 с тем же session_id
            assert "уточните" in b.json()["answer"].lower() or "город" in b.json()["answer"].lower()
    run(scenario())


def test_same_session_id_book_does_not_leak_flights(app, fake_llm, transport_state):
    fake_llm.scripted_answers = [
        nlu_json(intent="search",
                 origin={"city": "Москва", "code": None, "airport_name": None},
                 destination={"city": "Казань", "code": None, "airport_name": None},
                 date=SEARCH_DATE),
        nlu_json(intent="book", flight_choice=1, utterance="забронируй первый"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload("user-1", "s", "Найди рейсы из Москвы в Казань на 10 октября"))
            r = await client.post("/chat", json=_payload("user-2", "s", "Забронируй первый"))
            assert r.status_code == 200
            assert "Готово" not in r.json()["answer"]
            assert transport_state["bookings"] == {}
    run(scenario())


# --- атомарность хода ---

def test_concurrent_turns_same_session_serialized(app, fake_llm, transport_state, settings, booking_transport):
    from ai_assistant.app import create_app
    from ai_assistant.booking import BookingClient

    store = MemoryStore()
    local_app = create_app(
        settings, llm=fake_llm,
        booking=BookingClient(base_url="http://booking-service:8671", timeout=5.0, transport=booking_transport),
        store=store,
    )
    fake_llm.scripted_answers = [
        nlu_json(intent="search",
                 origin={"city": "Москва", "code": None, "airport_name": None},
                 destination={"city": "Казань", "code": None, "airport_name": None},
                 date=SEARCH_DATE),
        nlu_json(intent="search",
                 origin={"city": "Москва", "code": None, "airport_name": None},
                 destination={"city": "Казань", "code": None, "airport_name": None},
                 date=SEARCH_DATE),
    ]

    async def scenario():
        async with async_client(local_app) as client:
            r1, r2 = await asyncio.gather(
                client.post("/chat", json=_payload("u", "s", "Найди рейсы из Москвы в Казань на 10 октября")),
                client.post("/chat", json=_payload("u", "s", "И ещё раз найди рейсы из Москвы в Казань на 10 октября")),
            )
            assert r1.status_code == 200 and r2.status_code == 200
            state = await store.get_session("u", "s")
            assert len(state.messages) == 4  # оба хода сохранены, потерь нет
    run(scenario())


# --- метрики: исключение /metrics ---

def test_metrics_endpoint_not_observed(app):
    async def scenario():
        async with async_client(app) as client:
            await client.get("/metrics")
            await client.get("/metrics")
            body = (await client.get("/metrics")).text
            assert 'handler="/metrics"' not in body
    run(scenario())


# --- контракт логов ---

def test_log_timestamp_utc_ms():
    logger = build_logger("test", "INFO")
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "evt", None, None)
    record.event = "http_request_completed"
    record.fields = {}
    payload = logger.handlers[0].formatter.format(record)
    ts = __import__("json").loads(payload)["timestamp"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", ts), ts


def test_log_has_no_stack():
    logger = build_logger("test", "INFO")
    try:
        raise ValueError("boom")
    except ValueError:
        import sys
        log_event(logger, "ERROR", "http_request_failed", exc_info=sys.exc_info(),
                  error_category="internal", error_message="кратко")
    # после M4/O5 стек не попадает в запись
    import io
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logger.handlers[0].formatter)
    logger.handlers = [handler]
    try:
        raise ValueError("boom")
    except ValueError:
        import sys
        log_event(logger, "ERROR", "http_request_failed", exc_info=sys.exc_info(),
                  error_category="internal", error_message="кратко")
    assert "Traceback" not in stream.getvalue()


# --- учёт токенов при retry ---

def test_nlu_retry_counts_both_usages(app, fake_llm):
    fake_llm.scripted_answers = ["это не json", nlu_json(intent="small_talk", utterance="привет")]

    async def scenario():
        async with async_client(app) as client:
            r = await client.post("/chat", json=_payload("u", "s", "Привет"))
            assert r.status_code == 200
            value = REGISTRY.get_sample_value(
                "llm_token_usage_total", {"model": "fake-model", "endpoint": "/chat"}
            )
            assert value == 240.0  # два вызова по (100+20)
    run(scenario())


# --- бизнес-ошибки booking: мост в лог ---

def test_booking_error_log_bridge(app, fake_llm, transport_state, caplog):
    transport_state["bookings"]["booking-001"] = {
        "booking_id": "booking-001", "user_id": "user-42",
        "flight_id": "S7-210", "status": "confirmed",
        "created_at": "2026-10-10T09:30:00+03:00",
    }
    fake_llm.scripted_answers = [
        nlu_json(intent="search",
                 origin={"city": "Москва", "code": None, "airport_name": None},
                 destination={"city": "Казань", "code": None, "airport_name": None},
                 date=SEARCH_DATE),
        nlu_json(intent="book", flight_choice=1, utterance="забронируй первый"),
    ]
    logging.getLogger("ai_assistant").propagate = True

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload("user-42", "s", "Найди рейсы из Москвы в Казань на 10 октября"))
            with caplog.at_level(logging.INFO, logger="ai_assistant"):
                r = await client.post("/chat", json=_payload("user-42", "s", "Забронируй первый"))
            assert r.status_code == 200
            rec = next(x for x in caplog.records if getattr(x, "event", "") == "http_request_completed"
                       and getattr(x, "fields", {}).get("booking_error_type"))
            assert rec.fields["booking_error_type"] == "conflict"
            assert rec.fields["error_category"] is None
    run(scenario())


# --- readiness ---

def test_health_reflects_booking_state(app, transport_state):
    async def scenario():
        async with async_client(app) as client:
            assert (await client.get("/health")).status_code == 200
            transport_state["fail_mode"] = "timeout"
            assert (await client.get("/health")).status_code == 503
    run(scenario())


# --- вытеснение памяти ---

def test_memory_evicts_inactive_sessions():
    store = MemoryStore(max_sessions=2, ttl_seconds=3600)

    async def scenario():
        await store.append_turn("u", "s1", "a", "b")
        await store.append_turn("u", "s2", "a", "b")
        await store.append_turn("u", "s3", "a", "b")
        state = await store.get_session("u", "s1")
        assert state.messages == []  # вытеснена, создана заново
        assert len((await store.get_session("u", "s3")).messages) == 2
    run(scenario())


# --- неверный явный flight_id ---

def test_unknown_explicit_flight_id_message(app, fake_llm):
    fake_llm.scripted_answers = [
        nlu_json(intent="search",
                 origin={"city": "Москва", "code": None, "airport_name": None},
                 destination={"city": "Казань", "code": None, "airport_name": None},
                 date=SEARCH_DATE),
        nlu_json(intent="book", flight_id="XX-999", utterance="забронируй XX-999"),
    ]

    async def scenario():
        async with async_client(app) as client:
            await client.post("/chat", json=_payload("u", "s", "Найди рейсы из Москвы в Казань на 10 октября"))
            r = await client.post("/chat", json=_payload("u", "s", "Забронируй XX-999"))
            answer = r.json()["answer"]
            assert "не найден" in answer.lower()
            assert "назовите номер" not in answer.lower()
    run(scenario())

def test_rate_limit_status_label_exact(settings, fake_llm, booking_transport):
    import httpx
    from ai_assistant.app import create_app
    from ai_assistant.booking import BookingClient

    tight = create_app(
        settings.model_copy(update={"rate_limit": "1/minute"}),
        llm=fake_llm,
        booking=BookingClient(base_url="http://booking-service:8671", timeout=5.0, transport=booking_transport),
    )

    async def scenario():
        async with async_client(tight) as client:
            await client.post("/chat", json=_payload("u", "s", "привет"))
            r = await client.post("/chat", json=_payload("u", "s", "ещё"))
            assert r.status_code == 429
            body = (await client.get("/metrics")).text
            assert "chat_rate_limit_rejected_total" in body
            value = REGISTRY.get_sample_value("chat_rate_limit_rejected_total")
            assert value is not None and value >= 1
    run(scenario())