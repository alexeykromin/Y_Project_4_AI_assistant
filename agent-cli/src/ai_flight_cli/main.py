import argparse
import uuid

import httpx


def build_chat_url(service_url: str) -> str:
    return f"{service_url.rstrip('/')}/chat"


def new_identity() -> tuple[str, str]:
    return (
        f"user-{uuid.uuid4().hex}",
        f"session-{uuid.uuid4().hex}",
    )


def send_message(
    client: httpx.Client,
    chat_url: str,
    user_id: str,
    session_id: str,
    message: str,
) -> str:
    response = client.post(
        chat_url,
        json={
            "user_id": user_id,
            "session_id": session_id,
            "message": message,
        },
    )
    response.raise_for_status()
    payload = response.json()
    answer = payload.get("answer")
    if not isinstance(answer, str):
        raise ValueError("Ответ сервиса не содержит строковое поле answer")
    return answer


def run_chat(service_url: str) -> None:
    user_id, session_id = new_identity()
    chat_url = build_chat_url(service_url)

    print(f"Подключение к {chat_url}")
    print(f"Пользователь: {user_id}")
    print(f"Сессия: {session_id}")
    print("Для выхода введите /exit")

    with httpx.Client(timeout=120) as client:
        while True:
            try:
                message = input("Вы: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if message == "/exit":
                break
            if not message:
                continue

            try:
                answer = send_message(
                    client,
                    chat_url,
                    user_id,
                    session_id,
                    message,
                )
            except httpx.HTTPStatusError as exc:
                print(f"Ошибка {exc.response.status_code}: {exc.response.text}")
                continue
            except (httpx.HTTPError, ValueError) as exc:
                print(f"Ошибка: {exc}")
                continue

            print(f"Агент: {answer}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("service_url")
    args = parser.parse_args()
    run_chat(args.service_url)


if __name__ == "__main__":
    main()
