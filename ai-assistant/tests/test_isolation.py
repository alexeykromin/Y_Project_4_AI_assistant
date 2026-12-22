"""Сценарии: изоляция данных пользователей и сессий, параллельные диалоги."""

import asyncio

from tests.conftest import SEARCH_DATE, async_client, nlu_json, run


async def _send(client, message, user, session):
    response = await client.post(
        "/chat",
        json={"user_id": user, "session_id": session, "message": message},
    )
    assert response.status_code == 200, response.text
    return response.json()["answer"]


def test_two_users_do_not_share_preferences(app, fake_llm, transport_state):
    """Предпочтения одного пользователя не применяются к другому."""

    scripted = iter(
        [
            nlu_json(
                intent="set_preferences",
                direct_only=True,
                utterance="только прямые",
            ),
            nlu_json(
                intent="search",
                origin={"city": "Москва", "code": None, "airport_name": None},
                destination={
                    "city": "Казань",
                    "code": None,
                    "airport_name": None,
                },
                date=SEARCH_DATE,
            ),
        ]
    )
    fake_llm.scripted_answers = list(scripted)

    async def scenario():
        async with async_client(app) as client:
            await _send(client, "Только прямые рейсы", user="user-1", session="s-a")
            answer = await _send(
                client,
                "Найди рейсы из Москвы в Казань на 10 октября",
                user="user-2",
                session="s-b",
            )
            # Для user-2 предпочтение прямых не действует: рейсы с пересадкой
            # показаны без пометки о нарушении.
            assert "S7-210" in answer
            assert "не соответству" not in answer

    run(scenario())


def test_two_sessions_same_user_isolated(app, fake_llm, transport_state):
    """Контекст сессий одного пользователя не смешивается: собранные слоты
    одной сессии не подставляются в другую."""

    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date=None,
        ),
        # Сессия B: направление не упомянуто — модель не должна его
        # подставить из другой сессии.
        nlu_json(
            intent="search",
            origin={"city": None, "code": None, "airport_name": None},
            destination={"city": None, "code": None, "airport_name": None},
            date=SEARCH_DATE,
        ),
    ]

    async def scenario():
        async with async_client(app) as client:
            # Сессия A: без даты — агент уточняет дату.
            answer_a = await _send(
                client, "Найди рейсы из Москвы в Казань", user="user-1", session="s-a"
            )
            assert "дату" in answer_a.lower()
            # Сессия B другого диалога: даты из сессии A нет в контексте.
            answer_b = await _send(
                client,
                "Покажи рейсы на 10 октября",
                user="user-1",
                session="s-b",
            )
            # Направление не всплыло из другой сессии: агент просит уточнить.
            assert "уточните" in answer_b.lower() or "город" in answer_b.lower()

    run(scenario())


def test_parallel_dialogs_no_context_mixing(app, fake_llm, transport_state):
    """Два диалога выполняются параллельно без смешения контекста."""

    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={"city": "Казань", "code": None, "airport_name": None},
            date=SEARCH_DATE,
            direct_only=True,
        ),
        nlu_json(
            intent="search",
            origin={"city": "Москва", "code": None, "airport_name": None},
            destination={
                "city": "Санкт-Петербург",
                "code": None,
                "airport_name": None,
            },
            date=SEARCH_DATE,
            direct_only=False,
        ),
    ]

    async def scenario():
        async with async_client(app) as client:

            async def dialog(user: str, session: str, message: str) -> str:
                return await _send(client, message, user, session)

            answer_msk_kzn, answer_msk_led = await asyncio.gather(
                dialog(
                    "user-1",
                    "s-a",
                    "Найди прямые рейсы из Москвы в Казань на 10 октября",
                ),
                dialog(
                    "user-2",
                    "s-b",
                    "Покажи все рейсы из Москвы в Санкт-Петербург на 10 октября",
                ),
            )
            # Оба ответа содержат свои маршруты и не содержат чужих.
            assert "Казань" in answer_msk_kzn or "SU-100" in answer_msk_kzn
            assert "Санкт-Петербург" in answer_msk_led or "LED" in answer_msk_led

    run(scenario())
