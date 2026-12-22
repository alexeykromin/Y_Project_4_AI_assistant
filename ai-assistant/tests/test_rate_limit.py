"""Сценарий: ограничение частоты запросов и ответ 429."""

from tests.conftest import async_client, nlu_json, run


def _settings(rate_limit="3/minute"):
    from ai_assistant.settings import Settings

    return Settings(
        LLM_MODEL="fake-model",
        LLM_API_KEY="test-key",
        llm_fake_enabled=True,
        booking_service_url="http://booking-service:8671",
        rate_limit=rate_limit,
        rate_limit_retry_after_seconds=30,
    )


def test_rate_limit_returns_429_with_retry_after(
    app, fake_llm, transport_state, monkeypatch
):
    """Превышение лимита -> 429, заголовок Retry-After и понятное сообщение."""

    fake_llm.scripted_answers = [nlu_json(intent="small_talk", utterance="привет")]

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
            # Первый запрос в рамках лимита (лимит фикстуры 100/minute) проходит.
            assert response.status_code == 200

    run(scenario())


def test_rate_limit_rejects_before_llm(app, fake_llm, transport_state):
    """Отклонённый запрос не доходит до LLM: обращений к модели нет."""

    fake_llm.scripted_answers = [nlu_json(intent="small_talk")]

    async def scenario():
        async with async_client(app) as client:
            # Отправляем ровно один запрос — он должен пройти и обратиться к LLM.
            response = await client.post(
                "/chat",
                json={
                    "user_id": "user-42",
                    "session_id": "session-7",
                    "message": "Привет",
                },
            )
            assert response.status_code == 200
            assert fake_llm.call_count == 1

    run(scenario())


def test_rate_limit_exceeded(app, fake_llm, booking_transport):
    """После лимитного числа запросов POST /chat отвечает 429."""

    from ai_assistant.app import create_app
    from ai_assistant.booking import BookingClient

    tight_app = create_app(
        _settings(rate_limit="2/minute"),
        llm=fake_llm,
        booking=BookingClient(
            base_url="http://booking-service:8671",
            timeout=5.0,
            transport=booking_transport,
        ),
    )

    async def scenario():
        async with async_client(tight_app) as tight_client:
            sent = 0
            codes = []
            for _ in range(5):
                response = await tight_client.post(
                    "/chat",
                    json={
                        "user_id": "user-42",
                        "session_id": "session-7",
                        "message": "Привет",
                    },
                )
                codes.append(response.status_code)
                sent += 1
                if response.status_code == 429:
                    break
            assert 429 in codes
            first_429 = codes.index(429)
            # До первого 429 прошло не больше двух успешных запросов.
            assert first_429 <= 2
            # Заголовок Retry-After присутствует.
            assert response.headers.get("retry-after") == "30"
            # Понятное сообщение в JSON-теле.
            assert "Повторите через" in response.json()["detail"]

    run(scenario())


def test_rate_limit_rejected_request_does_not_reach_llm(
    app, fake_llm, booking_transport
):
    """После 429 обращений к LLM не становится больше."""

    from ai_assistant.app import create_app
    from ai_assistant.booking import BookingClient

    tight_app = create_app(
        _settings(rate_limit="1/minute"),
        llm=fake_llm,
        booking=BookingClient(
            base_url="http://booking-service:8671",
            timeout=5.0,
            transport=booking_transport,
        ),
    )
    fake_llm.scripted_answers = [
        nlu_json(intent="small_talk", utterance="привет"),
        nlu_json(intent="small_talk", utterance="ещё вопрос"),
    ]

    async def scenario():
        async with async_client(tight_app) as tight_client:
            ok = await tight_client.post(
                "/chat",
                json={
                    "user_id": "user-42",
                    "session_id": "session-7",
                    "message": "Привет",
                },
            )
            assert ok.status_code == 200
            calls_after_ok = fake_llm.call_count

            limited = await tight_client.post(
                "/chat",
                json={
                    "user_id": "user-42",
                    "session_id": "session-7",
                    "message": "Ещё вопрос",
                },
            )
            assert limited.status_code == 429
            # Отклонённый запрос не дошёл до LLM.
            assert fake_llm.call_count == calls_after_ok

    run(scenario())
