"""Сценарий: сохранение предпочтений пользователя между запросами."""

from tests.conftest import SEARCH_DATE, async_client, nlu_json, run

USER = "user-42"


async def _send(client, message, user=USER, session="session-7"):
    response = await client.post(
        "/chat",
        json={"user_id": user, "session_id": session, "message": message},
    )
    assert response.status_code == 200, response.text
    return response.json()["answer"]


def test_preferences_saved_and_applied_in_new_session(app, fake_llm, transport_state):
    """Предпочтение прямых рейсов применяется в новой сессии того же пользователя."""

    fake_llm.scripted_answers = [
        nlu_json(
            intent="set_preferences",
            direct_only=True,
            utterance="показывай только прямые рейсы",
        ),
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date=SEARCH_DATE,
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            await _send(client, "Показывай только прямые рейсы", session="session-1")
            # Новая сессия: контекст диалога другой, предпочтение то же.
            answer = await _send(
                client, "Найди рейсы из Москвы в Казань на 10 октября", session="session-2"
            )
            # Прямые рейсы показаны в первую очередь; рейс с пересадкой — с пометкой.
            assert "SU-100" in answer
            assert "прям" in answer

    run(scenario())


def test_new_preference_value_replaces_old(app, fake_llm, transport_state):
    """Новое значение предпочтения заменяет сохранённое."""

    fake_llm.scripted_answers = [
        nlu_json(
            intent="set_preferences",
            direct_only=True,
            utterance="только прямые рейсы",
        ),
        nlu_json(
            intent="set_preferences",
            direct_only=False,
            utterance="показывай и рейсы с пересадками",
        ),
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date=SEARCH_DATE,
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            await _send(client, "Только прямые рейсы, пожалуйста", session="s1")
            await _send(client, "Теперь показывай и рейсы с пересадками", session="s2")
            answer = await _send(
                client, "Найди рейсы из Москвы в Казань на 10 октября", session="s3"
            )
            # Рейс с пересадкой показан без пометки о нарушении предпочтения.
            assert "S7-210" in answer
            assert "не соответству" not in answer

    run(scenario())


def test_budget_preference_flags_violations(app, fake_llm, transport_state):
    """Рейсы сверх бюджета показываются с явным предупреждением."""

    fake_llm.scripted_answers = [
        nlu_json(
            intent="set_preferences",
            max_budget=10000,
            utterance="бюджет до 10000 рублей",
        ),
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date=SEARCH_DATE,
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            await _send(client, "Мой бюджет — до 10000 рублей", session="s1")
            answer = await _send(
                client, "Найди рейсы из Москвы в Казань на 10 октября", session="s2"
            )
            # Дешёвые рейсы подходят, дорогой — с пометкой о превышении бюджета.
            assert "S7-210" in answer  # 8000, в бюджете
            assert "SU-100" in answer  # 12000, сверх бюджета — но показан
            assert "бюджет" in answer

    run(scenario())


def test_explicit_request_overrides_saved_preference(app, fake_llm, transport_state):
    """Явное условие запроса приоритетнее сохранённого предпочтения."""

    fake_llm.scripted_answers = [
        nlu_json(
            intent="set_preferences",
            direct_only=True,
            utterance="только прямые",
        ),
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date=SEARCH_DATE,
            direct_only=False,  # пользователь явно просит с пересадками
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            await _send(client, "Показывай только прямые рейсы", session="s1")
            answer = await _send(
                client,
                "Покажи рейсы с пересадками из Москвы в Казань на 10 октября",
                session="s2",
            )
            # Рейс с пересадкой показан без пометки о нарушении.
            assert "S7-210" in answer
            assert "не соответству" not in answer

    run(scenario())
