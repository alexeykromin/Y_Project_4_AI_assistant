"""Хранилище контекста диалогов и предпочтений пользователей.

История диалогов хранится по session_id, предпочтения — по user_id.
Ключи составные, поэтому данные разных пользователей и разных сессий
не пересекаются. Для проекта достаточно словарей в памяти процесса.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import date

MAX_TURNS_PER_SESSION = 30
MAX_MESSAGE_CHARS = 2000


@dataclass(slots=True)
class UserPreferences:
    """Предпочтения пользователя, сохраняемые между сессиями.

    Поля со значением None не заданы пользователем и не применяются.
    """

    max_budget: int | None = None
    direct_only: bool | None = None

    def as_dict(self) -> dict:
        """Возвращает копию предпочтений для передачи агенту."""

        return {
            "max_budget": self.max_budget,
            "direct_only": self.direct_only,
        }


@dataclass(slots=True)
class SessionState:
    """Состояние одного диалога.

    messages — история диалога для модели, last_flights — рейсы из
    последнего показа (для выбора «забронируй второй»),
    pending_slots — данные, собранные для незавершенного поиска.
    """

    messages: list[dict[str, str]] = field(default_factory=list)
    last_flights: list[dict] = field(default_factory=list)
    pending_slots: dict = field(default_factory=dict)


class MemoryStore:
    """Хранилище сессий и предпочтений с блокировкой на запись.

    Один MemoryStore используется всеми запросами приложения; доступ к
    общим словарям сериализуется asyncio.Lock, поэтому параллельные
    диалоги не смешиваются.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._preferences: dict[str, UserPreferences] = {}
        self._lock = asyncio.Lock()

    async def get_session(self, session_id: str) -> SessionState:
        """Возвращает состояние сессии, создавая её при первом обращении."""

        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionState()
                self._sessions[session_id] = state
            return state

    async def append_turn(
        self, session_id: str, user_message: str, assistant_message: str
    ) -> None:
        """Добавляет пару сообщений в историю сессии.

        История ограничена MAX_TURNS_PER_SESSION сообщениями на роль
        пользователя; при переполнении старые записи отбрасываются,
        чтобы промпт модели не рос бесконечно.
        """

        user_message = user_message[:MAX_MESSAGE_CHARS]
        assistant_message = assistant_message[:MAX_MESSAGE_CHARS]
        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionState()
                self._sessions[session_id] = state
            state.messages.append({"role": "user", "content": user_message})
            state.messages.append(
                {"role": "assistant", "content": assistant_message}
            )
            if len(state.messages) > MAX_TURNS_PER_SESSION * 2:
                del state.messages[: -MAX_TURNS_PER_SESSION * 2]

    async def set_last_flights(self, session_id: str, flights: list[dict]) -> None:
        """Запоминает рейсы последнего показа для выбора по номеру."""

        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionState()
                self._sessions[session_id] = state
            state.last_flights = list(flights)

    async def get_last_flights(self, session_id: str) -> list[dict]:
        """Возвращает рейсы последнего показа (может быть пустым)."""

        async with self._lock:
            state = self._sessions.get(session_id)
            return list(state.last_flights) if state else []

    async def set_pending_slots(self, session_id: str, slots: dict) -> None:
        """Сохраняет частично собранные данные поиска по сессии."""

        async with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionState()
                self._sessions[session_id] = state
            state.pending_slots = slots

    async def get_pending_slots(self, session_id: str) -> dict:
        """Возвращает незавершенные данные поиска сессии."""

        async with self._lock:
            state = self._sessions.get(session_id)
            return dict(state.pending_slots) if state else {}

    async def get_preferences(self, user_id: str) -> UserPreferences:
        """Возвращает предпочтения пользователя, создавая запись при первом обращении."""

        async with self._lock:
            prefs = self._preferences.get(user_id)
            if prefs is None:
                prefs = UserPreferences()
                self._preferences[user_id] = prefs
            return prefs

    async def update_preferences(
        self, user_id: str, **updates: object
    ) -> UserPreferences:
        """Обновляет заданные поля предпочтений пользователя.

        Новое значение предпочтения заменяет сохранённое; None в
        updates игнорируется, чтобы случайно не стереть данные.
        """

        async with self._lock:
            prefs = self._preferences.get(user_id)
            if prefs is None:
                prefs = UserPreferences()
                self._preferences[user_id] = prefs
            for name, value in updates.items():
                if value is None:
                    continue
                if hasattr(prefs, name):
                    setattr(prefs, name, value)
            return prefs
