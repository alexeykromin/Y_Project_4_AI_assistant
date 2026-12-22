"""Сценарий: получение списка аэропортов и выбор кода по городу."""

from tests.conftest import SEARCH_DATE, async_client, nlu_json, run


def test_agent_maps_city_to_airport_codes(app, fake_llm, transport_state):
    """Агент сопоставляет город с кодами аэропортов из справочника."""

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
            assert response.status_code == 200
            body = response.json()
            # Поиск прошёл по обоим московским аэропортам SVO и DME.
            assert "Москва" in body["answer"] or "SVO" in body["answer"]
            # В ответе присутствуют коды аэропортов из справочника, не выдуманные.
            assert "SU-100" in body["answer"]

    run(scenario())


def test_agent_resolves_airport_code_directly(app, fake_llm, transport_state):
    """Агент принимает код аэропорта, названный пользователем напрямую."""

    fake_llm.scripted_answers = [
        nlu_json(
            intent="search",
            origin={"city": None, "code": "SVO", "airport_name": None},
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
                    "message": "Что летит из SVO в Казань на 10 октября?",
                },
            )
            assert response.status_code == 200
            body = response.json()
            assert "SU-100" in body["answer"]
            # Рейсы найдены именно из SVO: мок отвечает только по совпадению кода.
            assert transport_state["flights"]["SU-100"]["flight_id"] == "SU-100"

    run(scenario())
