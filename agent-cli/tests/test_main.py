from types import SimpleNamespace

from ai_flight_cli.main import build_chat_url, new_identity, send_message


class FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, str]:
        return {"session_id": "session-1", "answer": "Ответ агента"}


class FakeClient:
    def __init__(self) -> None:
        self.request = None

    def post(self, url: str, json: dict[str, str]) -> FakeResponse:
        self.request = SimpleNamespace(url=url, json=json)
        return FakeResponse()


def test_build_chat_url() -> None:
    assert build_chat_url("http://localhost:8000/") == (
        "http://localhost:8000/chat"
    )


def test_new_identity_is_unique() -> None:
    first_user, first_session = new_identity()
    second_user, second_session = new_identity()

    assert first_user.startswith("user-")
    assert first_session.startswith("session-")
    assert first_user != second_user
    assert first_session != second_session


def test_send_message_uses_chat_contract() -> None:
    client = FakeClient()

    answer = send_message(
        client,
        "http://localhost:8000/chat",
        "user-1",
        "session-1",
        "Привет",
    )

    assert answer == "Ответ агента"
    assert client.request.url == "http://localhost:8000/chat"
    assert client.request.json == {
        "user_id": "user-1",
        "session_id": "session-1",
        "message": "Привет",
    }
