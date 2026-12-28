"""Хранилище контекста диалогов и предпочтений пользователей.

История диалогов и связанное с ней состояние хранятся по составному ключу
``(user_id, session_id)``: два пользователя с одинаковым ``session_id``
не делят историю, ``pending_slots`` и ``last_flights``. Предпочтения
хранятся по ``user_id`` и переживают любые сессии. Для проекта достаточно
словарей в памяти процесса.

Память ограничена: неактивные сессии вытесняются по TTL, а при
превышении ``max_sessions`` — по LRU. Предпочтения пользователей не
вытесняются (их объём пренебрежимо мал для учебного проекта).
"""

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass, field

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
    last_bookings: list[str] = field(default_factory=list)
    last_search: dict = field(default_factory=dict)
    pending_slots: dict = field(default_factory=dict)


class MemoryStore:
    """Хранилище сессий и предпочтений с блокировкой на запись.

    Один MemoryStore используется всеми запросами приложения; доступ к
    общим словарям сериализуется asyncio.Lock, поэтому параллельные
    диалоги не смешиваются. Сессии ключуются парой
    ``(user_id, session_id)`` — идентификатор сессии уникален только
    внутри одного пользователя.

    Args:
        max_sessions: максимальное число хранимых сессий; при превышении
            вытесняется наименее недавно использовавшаяся (LRU).
        ttl_seconds: сколько секунд сессия может оставаться неактивной;
            устаревшая сессия удаляется при следующем обращении к ней.
    """

    def __init__(
        self, max_sessions: int = 1000, ttl_seconds: float = 86400
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions должен быть не меньше 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds должен быть положительным")
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self._sessions: OrderedDict[tuple[str, str], SessionState] = (
            OrderedDict()
        )
        self._last_access: dict[tuple[str, str], float] = {}
        self._preferences: dict[str, UserPreferences] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._lock = asyncio.Lock()

    # --- Внутренние методы вытеснения (вызываются под self._lock) ---

    def _touch(self, key: tuple[str, str]) -> None:
        """Отмечает обращение к сессии (актуализирует LRU)."""

        self._last_access[key] = time.monotonic()
        self._sessions.move_to_end(key)

    def _is_expired(self, key: tuple[str, str]) -> bool:
        """Проверяет TTL конкретной сессии."""

        last = self._last_access.get(key)
        return last is not None and (time.monotonic() - last) > self.ttl_seconds

    def _drop(self, key: tuple[str, str]) -> None:
        """Удаляет сессию и её служебные записи."""

        self._sessions.pop(key, None)
        self._last_access.pop(key, None)
        lock = self._locks.get(key)
        if lock is not None and not lock.locked():
            # Блокировка активного хода не трогается.
            self._locks.pop(key, None)

    def _evict(self, key: tuple[str, str] | None = None) -> None:
        """Вытесняет устаревшую сессию key и превышение LRU-лимита."""

        if key is not None and self._is_expired(key):
            self._drop(key)
        while len(self._sessions) > self.max_sessions:
            oldest = next(iter(self._sessions))
            self._drop(oldest)

    # --- Сессии ---

    async def get_session(
        self, user_id: str, session_id: str
    ) -> SessionState:
        """Возвращает состояние сессии, создавая её при первом обращении."""

        key = (user_id, session_id)
        async with self._lock:
            if self._is_expired(key):
                self._drop(key)
            state = self._sessions.get(key)
            if state is None:
                state = SessionState()
                self._sessions[key] = state
            self._touch(key)
            self._evict()
            return state

    async def append_turn(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Добавляет пару сообщений в историю сессии.

        История ограничена MAX_TURNS_PER_SESSION сообщениями на роль
        пользователя; при переполнении старые записи отбрасываются,
        чтобы промпт модели не рос бесконечно.
        """

        user_message = user_message[:MAX_MESSAGE_CHARS]
        assistant_message = assistant_message[:MAX_MESSAGE_CHARS]
        key = (user_id, session_id)
        async with self._lock:
            if self._is_expired(key):
                self._drop(key)
            state = self._sessions.get(key)
            if state is None:
                state = SessionState()
                self._sessions[key] = state
            state.messages.append({"role": "user", "content": user_message})
            state.messages.append(
                {"role": "assistant", "content": assistant_message}
            )
            if len(state.messages) > MAX_TURNS_PER_SESSION * 2:
                del state.messages[: -MAX_TURNS_PER_SESSION * 2]
            self._touch(key)
            self._evict()

    async def set_last_flights(
        self, user_id: str, session_id: str, flights: list[dict]
    ) -> None:
        """Запоминает рейсы последнего показа для выбора по номеру."""

        key = (user_id, session_id)
        async with self._lock:
            if self._is_expired(key):
                self._drop(key)
            state = self._sessions.get(key)
            if state is None:
                state = SessionState()
                self._sessions[key] = state
            state.last_flights = list(flights)
            self._touch(key)
            self._evict()

    async def get_last_flights(
        self, user_id: str, session_id: str
    ) -> list[dict]:
        """Возвращает рейсы последнего показа (может быть пустым)."""

        key = (user_id, session_id)
        async with self._lock:
            if self._is_expired(key):
                self._drop(key)
            state = self._sessions.get(key)
            if state is None:
                return []
            self._touch(key)
            self._evict()
            return list(state.last_flights)

    async def set_last_bookings(
        self, user_id: str, session_id: str, booking_ids: list[str]
    ) -> None:
        """Запоминает пронумерованный список бронирований последнего показа.

        Номера в последующем «отмени 2» резолвятся именно по этому
        списку, а не по текущему списку активных бронирований.
        """

        key = (user_id, session_id)
        async with self._lock:
            if self._is_expired(key):
                self._drop(key)
            state = self._sessions.get(key)
            if state is None:
                state = SessionState()
                self._sessions[key] = state
            state.last_bookings = list(booking_ids)
            self._touch(key)
            self._evict()

    async def get_last_bookings(
        self, user_id: str, session_id: str
    ) -> list[str]:
        """Возвращает booking_id последнего показа в порядке нумерации."""

        key = (user_id, session_id)
        async with self._lock:
            if self._is_expired(key):
                self._drop(key)
            state = self._sessions.get(key)
            if state is None:
                return []
            self._touch(key)
            self._evict()
            return list(state.last_bookings)

    async def set_last_search(
        self, user_id: str, session_id: str, params: dict
    ) -> None:
        """Запоминает параметры последнего поиска (маршрут и дата).

        По ним определяет, изменились ли условия при следующем «забронируй
        cheapest ...»: новые город или дата требуют повторного поиска.
        """

        key = (user_id, session_id)
        async with self._lock:
            if self._is_expired(key):
                self._drop(key)
            state = self._sessions.get(key)
            if state is None:
                state = SessionState()
                self._sessions[key] = state
            state.last_search = dict(params)
            self._touch(key)
            self._evict()

    async def get_last_search(
        self, user_id: str, session_id: str
    ) -> dict:
        """Возвращает параметры последнего поиска (может быть пустым)."""

        key = (user_id, session_id)
        async with self._lock:
            if self._is_expired(key):
                self._drop(key)
            state = self._sessions.get(key)
            if state is None:
                return {}
            self._touch(key)
            self._evict()
            return dict(state.last_search)

    async def set_pending_slots(
        self, user_id: str, session_id: str, slots: dict
    ) -> None:
        """Сохраняет частично собранные данные поиска по сессии."""

        key = (user_id, session_id)
        async with self._lock:
            if self._is_expired(key):
                self._drop(key)
            state = self._sessions.get(key)
            if state is None:
                state = SessionState()
                self._sessions[key] = state
            state.pending_slots = slots
            self._touch(key)
            self._evict()

    async def get_pending_slots(
        self, user_id: str, session_id: str
    ) -> dict:
        """Возвращает незавершенные данные поиска сессии."""

        key = (user_id, session_id)
        async with self._lock:
            if self._is_expired(key):
                self._drop(key)
            state = self._sessions.get(key)
            if state is None:
                return {}
            self._touch(key)
            self._evict()
            return dict(state.pending_slots)

    def session_lock(self, user_id: str, session_id: str) -> asyncio.Lock:
        """Возвращает блокировку конкретной сессии (создаёт при первом обращении).

        Один ход сессии выполняется под этой блокировкой целиком, поэтому
        параллельные запросы к одной сессии не смешивают состояние.
        Разные сессии используют разные блокировки и работают параллельно.
        """

        key = (user_id, session_id)
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    # --- Предпочтения (не вытесняются) ---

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
