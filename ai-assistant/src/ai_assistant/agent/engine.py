"""Диалоговый движок агента.

Движок получает слоты от NLU, применяет их к данным внутреннего сервиса
бронирований, комбинирует с сохранёнными предпочтениями пользователя и
формирует ответ. Модель используется только для разбора запроса: все
значения в ответах (коды, цены, идентификаторы) берутся из API.

Каждый вызов handle возвращает AgentOutcome. Инфраструктурные сбои
(недоступность LLM или сервиса бронирований) не прерывают запрос
исключением наружу: движок возвращает исход с HTTP-статусом 5xx,
поэтому приложение единообразно логирует и метрит все пути.
"""

from dataclasses import dataclass, field

from ai_assistant.agent.format import (
    format_booking_line,
    format_date,
    format_flight_line,
    format_price,
    format_time,
    preference_violations,
)
from ai_assistant.agent.nlu import NLUError, Slots, run_nlu
from ai_assistant.booking import (
    BookingClient,
    BookingError,
    BookingServiceUnavailable,
)
from ai_assistant.jsonlog import CATALOG
from ai_assistant.llm.base import LLMError, LLMUsage
from ai_assistant.memory import MemoryStore

UNKNOWN_FLIGHT_ID = -1  # sentinel: явно названный id не найден в списке

FALLBACK_ANSWER = (
    "Я помогу найти рейсы, забронировать билет или отменить бронирование. "
    "Скажите, откуда, куда и когда планируете лететь — например: "
    "«найди прямой рейс из Москвы в Казань на 10 октября»."
)

DATA_RANGE_HINT = "даты перелётов доступны с 10 октября по 8 ноября 2026 года"


@dataclass(slots=True)
class AgentOutcome:
    """Результат обработки одного сообщения.

    error — исключение, объясняющее сбой (для категории в логах);
    http_status — статус, который приложение вернёт вызывающей стороне.
    """

    answer: str
    http_status: int = 200
    usages: list[LLMUsage] = field(default_factory=list)
    model: str | None = None
    tools: list[str] = field(default_factory=list)
    error: Exception | None = None


@dataclass(slots=True)
class SearchResult:
    """Результат подготовки поиска: ответ и рейсы в порядке показа."""

    answer: str
    display: list[dict] = field(default_factory=list)
    ready: bool = False


def error_category(exc: Exception | None) -> str:
    """Возвращает категорию ошибки из фиксированного набора."""

    if exc is None:
        return ""
    if isinstance(exc, (BookingError, BookingServiceUnavailable)):
        return "booking_service"
    if isinstance(exc, (LLMError, NLUError)):
        return "llm_api"
    return "internal"


def _slots_to_context(slots: Slots) -> dict:
    """Компактное описание слотов для контекста следующего сообщения."""

    return {
        "intent": slots.intent,
        "origin": {"city": slots.origin_city, "code": slots.origin_code},
        "destination": {
            "city": slots.destination_city,
            "code": slots.destination_code,
        },
        "date": slots.date,
        "direct_only": slots.direct_only,
        "max_budget": slots.max_budget,
    }


def _join_and(parts: list[str]) -> str:
    """Соединяет части перечисления: «a», «a и b», «a, b и c»."""

    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " и " + parts[-1]


class FlightAgent:
    """Агент, управляющий поиском и бронированиями в диалоге."""

    def __init__(self, llm, booking: BookingClient, store: MemoryStore) -> None:
        self.llm = llm
        self.booking = booking
        self.store = store
        self._airports: list[dict] | None = None

    # --- Справочники ---

    async def _airports_list(self, tools: list[str]) -> list[dict]:
        """Список аэропортов; справочник кешируется на время жизни агента."""

        if self._airports is None:
            self._airports = await self.booking.get_airports()
            tools.append("list_airports")
        return self._airports

    async def _resolve_location(
        self, side: str, slots: Slots, tools: list[str]
    ) -> tuple[list[dict], str | None]:
        """Подбирает аэропорты для пункта маршрута.

        Возвращает (подходящие аэропорты, текст ошибки). Пустой список
        без ошибки означает, что пункт вообще не указан.
        """

        if side == "origin":
            code, city, name = (
                slots.origin_code,
                slots.origin_city,
                slots.origin_airport_name,
            )
        else:
            code, city, name = (
                slots.destination_code,
                slots.destination_city,
                slots.destination_airport_name,
            )
        airports = await self._airports_list(tools)
        if code:
            found = [a for a in airports if a["code"].upper() == code.upper()]
            if found:
                return found, None
            return [], (
                f"Аэропорт с кодом {code.upper()} не найден. "
                "Проверьте код или укажите город."
            )
        if name:
            found = [a for a in airports if a["name"].lower() == name.lower()]
            if found:
                return found, None
            return [], (
                f"Аэропорт «{name}» не найден. Укажите город или код аэропорта."
            )
        if city:
            found = [a for a in airports if a["city"].lower() == city.lower()]
            if found:
                return found, None
            return [], (
                f"Не нашёл город «{city}» среди доступных направлений. "
                "Проверьте название или выберите другой город."
            )
        return [], None

    # --- Основной вход ---

    async def handle(
        self,
        user_id: str,
        session_id: str,
        message: str,
        *,
        endpoint: str = "/chat",
    ) -> AgentOutcome:
        """Обрабатывает одно сообщение пользователя.

        Ходы одной сессии (составной ключ user_id + session_id)
        сериализуются отдельной asyncio.Lock: чтение состояния, NLU,
        вызовы инструментов и запись истории выполняются атомарно.
        Разные сессии обрабатываются параллельно.
        """

        async with self.store.session_lock(user_id, session_id):
            return await self._handle_turn(
                user_id, session_id, message, endpoint=endpoint
            )

    async def _handle_turn(
        self,
        user_id: str,
        session_id: str,
        message: str,
        *,
        endpoint: str = "/chat",
    ) -> AgentOutcome:
        """Тело одного хода; вызывается под блокировкой сессии."""

        tools: list[str] = []
        usages: list[LLMUsage] = []
        model: str | None = None
        slots: Slots | None = None
        try:
            pending = await self.store.get_pending_slots(user_id, session_id)
            session = await self.store.get_session(user_id, session_id)
            slots, llm_results = await run_nlu(
                self.llm,
                list(session.messages),
                message,
                pending,
                endpoint=endpoint,
            )
            for llm_result in llm_results:
                usages.append(llm_result.usage)
            model = llm_results[-1].model if llm_results else None

            awaiting = pending.get("awaiting_cancel_confirm")
            if awaiting and slots.confirm is not None:
                answer = await self._finish_cancel_confirmation(
                    user_id, str(awaiting), slots.confirm, tools
                )
                await self._finish_turn(
                    user_id, session_id, message, answer, slots, None
                )
                return AgentOutcome(
                    answer=answer,
                    usages=usages,
                    model=model,
                    tools=tools,
                )

            awaiting_next: str | None = None
            if slots.intent == "search":
                answer, awaiting_next = await self._run_search(
                    user_id, session_id, slots, tools
                )
            elif slots.intent == "book":
                answer, awaiting_next = await self._run_book(
                    user_id, session_id, slots, tools
                )
            elif slots.intent == "list_bookings":
                answer, awaiting_next = await self._run_list_bookings(
                    user_id, tools
                )
            elif slots.intent == "cancel":
                answer, awaiting_next = await self._run_cancel(
                    user_id, slots, tools
                )
            elif slots.intent == "set_preferences":
                answer = await self._run_set_preferences(user_id, slots)
            else:
                answer = FALLBACK_ANSWER

            await self._finish_turn(
                user_id, session_id, message, answer, slots, awaiting_next
            )
            return AgentOutcome(
                answer=answer, usages=usages, model=model, tools=tools
            )
        except BookingError as exc:
            apology = (
                f"Не получилось выполнить операцию: {exc.user_message.lower()}. "
                "Попробуйте ещё раз или выберите другой вариант."
            )
            if slots is not None:
                await self._finish_turn(
                    user_id, session_id, message, apology, slots, None
                )
            return AgentOutcome(
                answer=apology,
                usages=usages,
                model=model,
                tools=tools,
                error=exc,
            )
        except BookingServiceUnavailable as exc:
            return AgentOutcome(
                answer=(
                    "Сервис бронирований сейчас недоступен. "
                    "Попробуйте повторить запрос через минуту."
                ),
                http_status=502,
                usages=usages,
                model=model,
                tools=tools,
                error=exc,
            )
        except (LLMError, NLUError) as exc:
            return AgentOutcome(
                answer=(
                    "Не удалось получить ответ от языковой модели. "
                    "Попробуйте повторить запрос."
                ),
                http_status=503,
                usages=usages,
                model=model,
                tools=tools,
                error=exc,
            )
        except Exception as exc:  # последняя линия обороны
            return AgentOutcome(
                answer="Внутренняя ошибка ИИ-сервиса. Попробуйте позже.",
                http_status=500,
                usages=usages,
                model=model,
                tools=tools,
                error=exc,
            )

    # --- Ветви диалога ---

    async def _run_search(
        self, user_id: str, session_id: str, slots: Slots, tools: list[str]
    ) -> tuple[str, str | None]:
        """Поиск рейсов с учётом предпочтений; запоминает список для брони."""

        result = await self._search_core(user_id, slots, tools)
        if result.ready:
            await self.store.set_last_flights(
                user_id, session_id, result.display
            )
        return result.answer, None

    async def _run_book(
        self, user_id: str, session_id: str, slots: Slots, tools: list[str]
    ) -> tuple[str, str | None]:
        """Создание бронирования выбранного рейса."""

        last = await self.store.get_last_flights(user_id, session_id)
        if not last:
            has_route = (
                slots.origin_city is not None
                or slots.origin_code is not None
                or slots.origin_airport_name is not None
            ) and (
                slots.destination_city is not None
                or slots.destination_code is not None
                or slots.destination_airport_name is not None
            )
            if has_route and slots.date:
                result = await self._search_core(user_id, slots, tools)
                if result.ready:
                    await self.store.set_last_flights(
                        user_id, session_id, result.display
                    )
                    return (
                        result.answer
                        + "\n\nКакой рейс забронировать? Назовите номер "
                        "из списка или скажите «самый дешёвый».",
                        None,
                    )
                return result.answer, None
            return (
                "Сначала найдём рейс. Скажите, откуда, куда и когда вы "
                "планируете лететь — покажу доступные варианты.",
                None,
            )

        choice = self._resolve_flight_choice(slots, last)
        if choice is None:
            return (
                "Какой рейс забронировать? Назовите номер из списка или "
                "скажите «самый дешёвый».",
                None,
            )
        if choice == UNKNOWN_FLIGHT_ID:
            return (
                f"Рейс {slots.flight_id} не найден среди показанных "
                "вариантов.",
                None,
            )
        if not 1 <= choice <= len(last):
            return (
                f"В списке всего {len(last)} рейсов — назовите номер "
                f"от 1 до {len(last)}.",
                None,
            )
        selected = last[choice - 1]
        booking = await self.booking.create_booking(
            user_id, selected["flight_id"]
        )
        tools.append("create_booking")

        prefs = await self.store.get_preferences(user_id)
        violations = preference_violations(
            selected,
            {
                "max_budget": prefs.max_budget,
                "direct_only": prefs.direct_only if prefs.direct_only else None,
            },
        )
        answer = (
            f"Готово, бронирование создано: {booking['booking_id']}.\n"
            f"Рейс {selected['flight_id']} ({selected['origin']} → "
            f"{selected['destination']}), вылет "
            f"{format_date(selected['departure_at'][:10])} в "
            f"{format_time(selected['departure_at'])}, цена "
            f"{format_price(selected['price'])}. Статус: подтверждено."
        )
        if violations:
            answer += (
                "\nОбратите внимание: рейс не соответствует вашим "
                "предпочтениям — " + "; ".join(violations) + "."
            )
        return answer, None

    async def _run_list_bookings(
        self, user_id: str, tools: list[str]
    ) -> tuple[str, str | None]:
        """Список бронирований пользователя."""

        bookings = await self.booking.list_bookings(user_id)
        tools.append("list_bookings")
        if not bookings:
            return "У вас пока нет бронирований.", None
        lines = ["Ваши бронирования:", ""]
        for index, booking in enumerate(bookings, start=1):
            lines.append(f"{index}. {format_booking_line(booking)}")
        return "\n".join(lines), None

    async def _run_cancel(
        self, user_id: str, slots: Slots, tools: list[str]
    ) -> tuple[str, str | None]:
        """Отмена бронирования: по номеру, идентификатору или описанию."""

        bookings = await self.booking.list_bookings(user_id)
        tools.append("list_bookings")
        active = [b for b in bookings if b.get("status") == "confirmed"]
        if not active:
            return (
                "У вас нет активных бронирований, которые можно отменить.",
                None,
            )

        target = None
        if slots.booking_id:
            target = next(
                (b for b in active if b["booking_id"] == slots.booking_id), None
            )
            if target is None:
                return (
                    f"Бронирование {slots.booking_id} не найдено среди ваших "
                    "активных бронирований.",
                    None,
                )
        if target is None and slots.booking_choice:
            if not 1 <= slots.booking_choice <= len(active):
                return (
                    f"У вас {len(active)} активных бронирований — назовите "
                    f"номер от 1 до {len(active)}.",
                    None,
                )
            target = active[slots.booking_choice - 1]
        if target is None:
            utterance = slots.utterance.lower()
            if "последн" in utterance:
                target = active[-1]

        if target is None:
            if len(active) == 1:
                booking = active[0]
                return (
                    f"Единственное активное бронирование — "
                    f"{format_booking_line(booking)}. Отменить его? "
                    "Ответьте «да» или «нет».",
                    booking["booking_id"],
                )
            lines = ["Активные бронирования:", ""]
            for index, booking in enumerate(active, start=1):
                lines.append(f"{index}. {format_booking_line(booking)}")
            return (
                "\n".join(lines)
                + "\nКакое бронирование отменить? Назовите номер или "
                "идентификатор.",
                None,
            )

        return await self._cancel_booking(user_id, target, tools), None

    async def _finish_cancel_confirmation(
        self, user_id: str, booking_id: str, confirmed: bool, tools: list[str]
    ) -> str:
        """Завершает отложенную отмену после ответа «да»/«нет»."""

        if not confirmed:
            return "Хорошо, оставляю бронирование активным."
        bookings = await self.booking.list_bookings(user_id)
        target = next(
            (b for b in bookings if b["booking_id"] == booking_id), None
        )
        if target is None:
            return f"Бронирование {booking_id} не найдено."
        return await self._cancel_booking(user_id, target, tools)

    async def _cancel_booking(
        self, user_id: str, booking: dict, tools: list[str]
    ) -> str:
        """Отменяет бронирование и возвращает сообщение о результате."""

        await self.booking.cancel_booking(booking["booking_id"], user_id)
        tools.append("cancel_booking")
        return (
            f"Готово, бронирование {booking['booking_id']} отменено. "
            "Место возвращено в продажу."
        )

    async def _run_set_preferences(
        self, user_id: str, slots: Slots
    ) -> str:
        """Сохраняет предпочтения пользователя между сессиями."""

        updates: dict[str, object] = {}
        parts: list[str] = []
        if slots.direct_only is not None:
            updates["direct_only"] = slots.direct_only
            parts.append(
                "показывать только прямые рейсы"
                if slots.direct_only
                else "показывать рейсы с пересадками"
            )
        if slots.max_budget is not None:
            updates["max_budget"] = slots.max_budget
            parts.append(f"бюджет до {format_price(slots.max_budget)}")
        if not updates:
            return (
                "Скажите предпочтение: например «только прямые рейсы» или "
                "«бюджет до 12000 рублей»."
            )
        await self.store.update_preferences(user_id, **updates)
        return "Запомнил: " + " и ".join(parts) + ". Буду учитывать при поиске."

    # --- Поиск ---

    async def _search_core(
        self, user_id: str, slots: Slots, tools: list[str]
    ) -> SearchResult:
        """Поиск рейсов и применение предпочтений.

        Возвращает готовый ответ и рейсы в порядке показа (подходящие
        сначала, затем остальные с пометками о несоответствии).
        """

        origins, origin_error = await self._resolve_location(
            "origin", slots, tools
        )
        if origin_error:
            return SearchResult(origin_error)
        destinations, dest_error = await self._resolve_location(
            "destination", slots, tools
        )
        if dest_error:
            return SearchResult(dest_error)

        missing = []
        if not origins:
            missing.append("город отправления")
        if not destinations:
            missing.append("город назначения")
        if not slots.date:
            missing.append("дату вылета")
        if missing:
            return SearchResult(
                "Чтобы подобрать рейсы, уточните: "
                + _join_and(missing)
                + "."
            )

        flights: list[dict] = []
        for origin in origins:
            for destination in destinations:
                batch = await self.booking.search_flights(
                    origin["code"],
                    destination["code"],
                    slots.date,
                    direct_only=False,
                )
                tools.append("search_flights")
                flights.extend(batch)
        if not flights:
            return SearchResult(
                f"По маршруту {self._route_label(slots)} на "
                f"{format_date(slots.date)} рейсов не найдено. "
                f"Попробуйте другую дату — {DATA_RANGE_HINT}."
            )

        prefs = await self.store.get_preferences(user_id)
        effective_budget = (
            slots.max_budget
            if slots.max_budget is not None
            else prefs.max_budget
        )
        effective_direct = (
            slots.direct_only
            if slots.direct_only is not None
            else prefs.direct_only
        )
        constraints = {
            "max_budget": effective_budget,
            "direct_only": effective_direct if effective_direct else None,
        }
        flights.sort(key=lambda f: (f.get("price", 0), f.get("departure_at", "")))

        matching_ids = {
            f["flight_id"] for f in flights if not preference_violations(f, constraints)
        }
        matching = [f for f in flights if f["flight_id"] in matching_ids]
        rest = [f for f in flights if f["flight_id"] not in matching_ids]

        title = (
            f"Рейсы {self._route_label(slots)} на {format_date(slots.date)}:"
        )
        lines: list[str] = [title, ""]
        display: list[dict] = []

        if matching:
            for index, flight in enumerate(matching, start=1):
                lines.append(format_flight_line(index, flight))
                display.append(flight)
            cheapest = min(matching, key=lambda f: f.get("price", 0))
            lines.append("")
            lines.append(
                f"Самый дешёвый подходящий — {cheapest['flight_id']} за "
                f"{format_price(cheapest['price'])}."
            )
            if rest:
                lines.append("")
                lines.append(
                    "Другие рейсы по маршруту (не соответствуют условиям):"
                )
                lines.append("")
                for index, flight in enumerate(rest, start=len(matching) + 1):
                    violations = "; ".join(preference_violations(flight, constraints))
                    lines.append(f"{format_flight_line(index, flight)} — {violations}")
                    display.append(flight)
        else:
            intro = (
                "Рейсов, полностью соответствующих вашим условиям, не нашлось. "
                "Вот все рейсы по маршруту — рядом указано, какому условию "
                "они не соответствуют:"
            )
            lines = [intro, ""]
            for index, flight in enumerate(flights, start=1):
                violations = "; ".join(preference_violations(flight, constraints))
                suffix = f" — {violations}" if violations else ""
                lines.append(format_flight_line(index, flight) + suffix)
                display.append(flight)
            cheapest = min(flights, key=lambda f: f.get("price", 0))
            lines.append("")
            lines.append(
                f"Самый дешёвый — {cheapest['flight_id']} за "
                f"{format_price(cheapest['price'])}."
            )

        return SearchResult("\n".join(lines), display, ready=True)

    # --- Вспомогательные ---

    def _route_label(self, slots: Slots) -> str:
        """Читаемое название маршрута: город или код."""

        origin = (
            slots.origin_city
            or slots.origin_code
            or slots.origin_airport_name
            or "?"
        )
        destination = (
            slots.destination_city
            or slots.destination_code
            or slots.destination_airport_name
            or "?"
        )
        return f"{origin} → {destination}"

    def _resolve_flight_choice(
        self, slots: Slots, flights: list[dict]
    ) -> int | None:
        """Выбор рейса: номер, идентификатор или «самый дешёвый»."""

        if slots.flight_choice:
            return slots.flight_choice
        if slots.flight_id:
            for index, flight in enumerate(flights, start=1):
                if flight["flight_id"] == slots.flight_id:
                    return index
            return UNKNOWN_FLIGHT_ID  # явно неверный идентификатор
        utterance = slots.utterance.lower()
        if "дешев" in utterance or "дешёв" in utterance:
            cheapest = min(flights, key=lambda f: f.get("price", 0))
            for index, flight in enumerate(flights, start=1):
                if flight["flight_id"] == cheapest["flight_id"]:
                    return index
        return None

    async def _finish_turn(
        self,
        user_id: str,
        session_id: str,
        message: str,
        answer: str,
        slots: Slots,
        awaiting_cancel_confirm: str | None,
    ) -> None:
        """Сохраняет историю и контекст после завершённого обмена."""

        await self.store.append_turn(user_id, session_id, message, answer)
        await self.store.set_pending_slots(
            user_id,
            session_id,
            {
                "last_slots": _slots_to_context(slots),
                "awaiting_cancel_confirm": awaiting_cancel_confirm,
            },
        )


def validate_error_categories() -> None:
    """Проверяет, что используемые категории входят в фиксированный набор."""

    for category in ("booking_service", "llm_api", "internal"):
        if category not in CATALOG:
            raise RuntimeError(f"Неизвестная категория ошибки: {category}")
