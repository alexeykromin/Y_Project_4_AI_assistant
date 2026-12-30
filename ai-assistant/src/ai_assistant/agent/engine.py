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
NO_MATCHING_FLIGHT = -2  # sentinel: «самый дешёвый» не нашёл подходящих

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
    """Результат подготовки поиска: ответ и рейсы в порядке показа.

    constraints — действовавшие при поиске ограничения (бюджет и
    «только прямые» с учётом предпочтений); запоминаются вместе со
    списком, чтобы последующее «забронируй самый дешёвый» выбирало
    из подходящих рейсов показанного списка, а не из всех.
    Значения tri-state: True/False — явное условие, None — не задано.
    """

    answer: str
    display: list[dict] = field(default_factory=list)
    ready: bool = False
    constraints: dict = field(default_factory=dict)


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
        "transfers_only": slots.transfers_only,
        "max_budget": slots.max_budget,
    }


def _join_and(parts: list[str]) -> str:
    """Соединяет части перечисления: «a», «a и b», «a, b и c»."""
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " и " + parts[-1]


def _first_not_none(*values: object) -> object:
    """Первое заданное значение (не None) из перечисленных.

    False — заданное значение (явное снятие фильтра), поэтому
    цепочка приоритетов на нём останавливается.
    """
    for value in values:
        if value is not None:
            return value
    return None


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
            tools.append("list_airports")
            self._airports = await self.booking.get_airports()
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
                if str(awaiting).startswith("book:"):
                    answer = await self._finish_book_confirmation(
                        user_id,
                        session_id,
                        str(awaiting)[5:],
                        slots.confirm,
                        tools,
                    )
                else:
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
                    user_id, session_id, tools
                )
            elif slots.intent == "cancel":
                answer, awaiting_next = await self._run_cancel(
                    user_id, session_id, slots, tools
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
            usages.extend(getattr(exc, "usages", []))
            model = getattr(exc, "model", None) or model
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
            usages.extend(getattr(exc, "usages", []))
            model = getattr(exc, "model", None) or model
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
            await self.store.set_last_search(
                user_id, session_id, self._search_params(slots, result)
            )
        return result.answer, None

    async def _run_book(
        self, user_id: str, session_id: str, slots: Slots, tools: list[str]
    ) -> tuple[str, str | None]:
        """Создание бронирования выбранного рейса.

        Если в сообщении есть новые параметры маршрута или даты, поиск
        выполняется заново: «забронируй самый дешёвый в Сочи на 11 октября»
        не должен бронировать рейс из старого списка Москва—Казань. Рейс
        при этом выбирается из списка, который пользователь не видел, —
        ответ брони помечает это явно.

        Условие сообщения, взаимно исключающее условие показанного списка
        («прямой» против «только с пересадкой»), не применяется молча:
        агент спрашивает подтверждение и бронирует только после «да».
        """
        last = await self.store.get_last_flights(user_id, session_id)
        last_search = await self.store.get_last_search(user_id, session_id)
        merged = self._merge_search_slots(slots, last_search)
        need_search = self._needs_new_search(slots, last_search)
        # Условия списка, который пользователь реально видел: повторный
        # поиск ниже заменяет last_search, а пометки в ответе относятся
        # именно к показанному списку.
        shown_constraints = (last_search or {}).get("constraints") or {}
        researched = False  # в этом ходе выполнялся новый поиск
        if not last or need_search:
            has_route = (
                merged.origin_city is not None
                or merged.origin_code is not None
                or merged.origin_airport_name is not None
            ) and (
                merged.destination_city is not None
                or merged.destination_code is not None
                or merged.destination_airport_name is not None
            )
            if has_route and merged.date:
                result = await self._search_core(user_id, merged, tools)
                if result.ready:
                    researched = True
                    last = result.display
                    await self.store.set_last_flights(
                        user_id, session_id, last
                    )
                    last_search = self._search_params(merged, result)
                    await self.store.set_last_search(
                        user_id, session_id, last_search
                    )
                else:
                    return result.answer, None
            elif not last:
                return (
                    "Сначала найдём рейс. Скажите, откуда, куда и когда вы "
                    "планируете лететь — покажу доступные варианты.",
                    None,
                )

        prefs = await self.store.get_preferences(user_id)
        # Приоритет ограничений: явные условия текущего сообщения →
        # условия последнего показанного списка → сохранённые
        # предпочтения. Так «забронируй самый дешёвый» после поиска
        # прямых рейсов выбирает из подходящих (прямых), а не из всех;
        # явное «пересадки тоже ок» в поиске или сообщении снимает
        # фильтр даже при сохранённом предпочтении прямых.
        last_constraints = (last_search or {}).get("constraints") or {}
        # Явное «прямой» в сообщении снимает унаследованное «только с
        # пересадкой» (условия взаимно исключают друг друга), а «пересадки
        # тоже ок» с ним совместимо и условие списка не трогает.
        inherited_transfers_only = (
            None if slots.direct_only is True
            else last_constraints.get("transfers_only")
        )
        constraints = {
            "max_budget": _first_not_none(
                slots.max_budget,
                last_constraints.get("max_budget"),
                prefs.max_budget,
            ),
            "direct_only": _first_not_none(
                slots.direct_only,
                last_constraints.get("direct_only"),
                prefs.direct_only,
            )
            or None,
            "transfers_only": _first_not_none(
                slots.transfers_only,
                inherited_transfers_only,
            ),
        }
        if constraints["transfers_only"]:
            # «Только с пересадкой» несовместимо с фильтром прямых.
            constraints["direct_only"] = None
        if (
            slots.flight_choice is not None
            and not 1 <= slots.flight_choice <= len(last)
        ):
            # Явный номер вне диапазона (0, отрицательный, больше списка) —
            # подсказка, а не «рейс не найден»: до sentinel-значений
            # выбора дело не должно доходить.
            return (
                f"В списке всего {len(last)} рейсов — назовите номер "
                f"от 1 до {len(last)}.",
                None,
            )
        choice = self._resolve_flight_choice(slots, last, constraints)
        if choice == NO_MATCHING_FLIGHT:
            return self._no_matching_flights_answer(last, constraints), None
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
        violations = preference_violations(selected, constraints)
        if violations:
            return (
                f"Рейс {selected['flight_id']} не соответствует условиям ("
                + "; ".join(violations)
                + "). Всё равно забронировать? Ответьте «да» или «нет».",
                "book:" + selected["flight_id"],
            )
        overridden = self._list_condition_overridden(slots, shown_constraints)
        if overridden and not researched:
            # Условие сообщения исключает условие показанного списка: рейс
            # подходит под новое условие, но бронь — только после явного «да».
            kind = "прямой" if selected.get("direct") else "с пересадкой"
            asked = (
                "рейс с пересадкой" if overridden == "только прямые"
                else "прямой рейс"
            )
            return (
                f"Список построен по условию «{overridden}», а вы просите "
                f"{asked}. Забронировать {selected['flight_id']} ({kind}, "
                f"{format_price(int(selected.get('price', 0)))})? "
                "Ответьте «да» или «нет».",
                "book:" + selected["flight_id"],
            )
        tools.append("create_booking")
        booking = await self.booking.create_booking(
            user_id, selected["flight_id"]
        )
        answer = (
            f"Готово, бронирование создано: {booking['booking_id']}.\n"
            f"Рейс {selected['flight_id']} ({selected['origin']} → "
            f"{selected['destination']}), вылет "
            f"{format_date(selected['departure_at'][:10])} в "
            f"{format_time(selected['departure_at'])}, цена "
            f"{format_price(selected['price'])}. Статус: подтверждено."
        )
        if researched:
            # Список не показывался: пользователь видит выбор постфактум —
            # честно помечаем это и снятые условия предыдущего поиска.
            answer += "\nРейс подобран по новому запросу без показа списка"
            if overridden:
                answer += (
                    f"; условие «{overridden}» из предыдущего поиска "
                    "снято вашим запросом"
                )
            answer += "."
        return answer, None

    def _list_condition_overridden(
        self, slots: Slots, shown_constraints: dict
    ) -> str | None:
        """Условие показанного списка, снятое явным противоположным условием
        сообщения: «только с пересадкой» или «только прямые».

        Взаимно исключающие условия — единственный случай, когда приоритет
        сообщения меняет смысл выбора. Снятие фильтра («пересадки тоже
        ок») и уточнения бюджета сюда не входят.
        """

        if slots.direct_only is True and shown_constraints.get("transfers_only"):
            return "только с пересадкой"
        if (
            slots.transfers_only is True
            and shown_constraints.get("direct_only") is True
        ):
            return "только прямые"
        return None

    async def _run_list_bookings(
        self, user_id: str, session_id: str, tools: list[str]
    ) -> tuple[str, str | None]:
        """Список бронирований пользователя.

        Отображённый пронумерованный список сохраняется в сессии:
        последующий выбор номера в cancel резолвится по нему, а не по
        текущему списку активных бронирований.
        """
        tools.append("list_bookings")
        bookings = await self.booking.list_bookings(user_id)
        if not bookings:
            return "У вас пока нет бронирований.", None
        await self.store.set_last_bookings(
            user_id, session_id, [b["booking_id"] for b in bookings]
        )
        return "\n".join(self._bookings_list_lines(bookings)), None

    def _bookings_list_lines(self, bookings: list[dict]) -> list[str]:
        """Строки пронумерованного списка бронирований (в порядке показа)."""
        lines = ["Ваши бронирования:", ""]
        for index, booking in enumerate(bookings, start=1):
            lines.append(f"{index}. {format_booking_line(booking)}")
        return lines

    async def _run_cancel(
        self, user_id: str, session_id: str, slots: Slots, tools: list[str]
    ) -> tuple[str, str | None]:
        """Отмена бронирования: по номеру из списка или по идентификатору.

        Номер резолвится только по последнему показанному списку
        (state.last_bookings). Если список ещё не показывался, агент
        сначала получает и отображает его тем же кодом, что и
        list_bookings, а затем применяет выбранный номер.
        """
        tools.append("list_bookings")
        bookings = await self.booking.list_bookings(user_id)
        if not bookings:
            return "У вас пока нет бронирований.", None

        if slots.booking_id:
            target = next(
                (
                    b
                    for b in bookings
                    if b["booking_id"] == slots.booking_id
                ),
                None,
            )
            if target is None:
                return (
                    f"Бронирование {slots.booking_id} не найдено среди "
                    "ваших бронирований.",
                    None,
                )
            if target.get("status") == "cancelled":
                return (
                    f"Бронирование {slots.booking_id} уже отменено.",
                    None,
                )
            return await self._cancel_booking(user_id, target, tools), None

        if slots.booking_choice is not None:
            last_ids = await self.store.get_last_bookings(user_id, session_id)
            prefix = ""
            if not last_ids:
                last_ids = [b["booking_id"] for b in bookings]
                await self.store.set_last_bookings(
                    user_id, session_id, last_ids
                )
                prefix = (
                    "\n".join(self._bookings_list_lines(bookings)) + "\n\n"
                )
            if not 1 <= slots.booking_choice <= len(last_ids):
                return (
                    prefix
                    + f"В списке всего {len(last_ids)} бронирований — "
                    f"назовите номер от 1 до {len(last_ids)}.",
                    None,
                )
            target_id = last_ids[slots.booking_choice - 1]
            target = next(
                (
                    b
                    for b in bookings
                    if b["booking_id"] == target_id
                ),
                None,
            )
            if target is None:
                return prefix + f"Бронирование {target_id} не найдено.", None
            if target.get("status") == "cancelled":
                return (
                    prefix
                    + f"Бронирование {slots.booking_choice} ({target_id}) "
                    "уже отменено.",
                    None,
                )
            return (
                prefix
                + await self._cancel_booking(user_id, target, tools),
                None,
            )

        active = [b for b in bookings if b.get("status") == "confirmed"]
        if not active:
            return (
                "У вас нет активных бронирований, которые можно отменить.",
                None,
            )
        if len(active) == 1:
            booking = active[0]
            return (
                f"Единственное активное бронирование — "
                f"{format_booking_line(booking)}. Отменить его? "
                "Ответьте «да» или «нет».",
                booking["booking_id"],
            )
        await self.store.set_last_bookings(
            user_id, session_id, [b["booking_id"] for b in bookings]
        )
        lines = self._bookings_list_lines(bookings)
        return (
            "\n".join(lines)
            + "\nКакое бронирование отменить? Назовите номер или "
            "идентификатор.",
            None,
        )

    async def _finish_book_confirmation(
        self,
        user_id: str,
        session_id: str,
        flight_id: str,
        confirmed: bool,
        tools: list[str],
    ) -> str:
        """Завершает отложенную бронь после ответа «да»/«нет»."""
        if not confirmed:
            return "Хорошо, не бронирую. Могу подобрать другой вариант."
        last = await self.store.get_last_flights(user_id, session_id)
        selected = next(
            (f for f in last if f["flight_id"] == flight_id), None
        )
        if selected is None:
            return (
                f"Рейс {flight_id} больше не доступен в показанном списке. "
                "Давайте найдём рейсы заново."
            )
        last_search = await self.store.get_last_search(user_id, session_id)
        prefs = await self.store.get_preferences(user_id)
        lc = (last_search or {}).get("constraints") or {}
        constraints = {
            "max_budget": _first_not_none(
                lc.get("max_budget"), prefs.max_budget
            ),
            "direct_only": _first_not_none(
                lc.get("direct_only"), prefs.direct_only
            )
            or None,
            "transfers_only": lc.get("transfers_only"),
        }
        if constraints["transfers_only"]:
            constraints["direct_only"] = None
        tools.append("create_booking")
        booking = await self.booking.create_booking(user_id, flight_id)
        answer = (
            f"Готово, бронирование создано: {booking['booking_id']}.\n"
            f"Рейс {selected['flight_id']} ({selected['origin']} → "
            f"{selected['destination']}), вылет "
            f"{format_date(selected['departure_at'][:10])} в "
            f"{format_time(selected['departure_at'])}, цена "
            f"{format_price(selected['price'])}. Статус: подтверждено."
        )
        violations = preference_violations(selected, constraints)
        if violations:
            answer += (
                "\nОбратите внимание: рейс не соответствует условиям — "
                + "; ".join(violations)
                + "."
            )
        return answer

    async def _finish_cancel_confirmation(
        self, user_id: str, booking_id: str, confirmed: bool, tools: list[str]
    ) -> str:
        """Завершает отложенную отмену после ответа «да»/«нет»."""
        if not confirmed:
            return "Хорошо, оставляю бронирование активным."
        tools.append("list_bookings")
        bookings = await self.booking.list_bookings(user_id)
        target = next(
            (b for b in bookings if b["booking_id"] == booking_id), None
        )
        if target is None:
            return f"Бронирование {booking_id} не найдено."
        if target.get("status") == "cancelled":
            return f"Бронирование {booking_id} уже отменено."
        return await self._cancel_booking(user_id, target, tools)

    async def _cancel_booking(
        self, user_id: str, booking: dict, tools: list[str]
    ) -> str:
        """Отменяет бронирование и возвращает сообщение о результате."""
        tools.append("cancel_booking")
        await self.booking.cancel_booking(booking["booking_id"], user_id)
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
                tools.append("search_flights")
                batch = await self.booking.search_flights(
                    origin["code"],
                    destination["code"],
                    slots.date,
                    direct_only=False,
                )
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
        # Tri-state: False — явное снятие фильтра, сохраняется как есть,
        # чтобы приоритет «условия показанного списка» не докатывался
        # до сохранённых предпочтений. Для preference_violations False
        # равнозначен отсутствию фильтра (проверка truthiness).
        # Явное «только с пересадкой» отменяет фильтр прямых,
        # в том числе унаследованный из сохранённых предпочтений.
        if slots.transfers_only:
            effective_direct = False
        constraints = {
            "max_budget": effective_budget,
            "direct_only": effective_direct,
            "transfers_only": slots.transfers_only,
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

        return SearchResult(
            "\n".join(lines), display, ready=True, constraints=constraints
        )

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

    def _search_params(self, slots: Slots, result: SearchResult) -> dict:
        """Параметры поиска, которые запоминаются для сравнения.

        Кроме маршрута и даты запоминаются действовавшие ограничения —
        по ним «самый дешёвый» в следующем сообщении выбирает из
        подходящих рейсов показанного списка.
        """
        return {
            "origin_city": slots.origin_city,
            "origin_code": slots.origin_code,
            "origin_airport_name": slots.origin_airport_name,
            "destination_city": slots.destination_city,
            "destination_code": slots.destination_code,
            "destination_airport_name": slots.destination_airport_name,
            "date": slots.date,
            "constraints": result.constraints,
        }

    def _merge_search_slots(
        self, slots: Slots, last_search: dict
    ) -> Slots:
        """Дополняет новые слоты параметрами последнего поиска.

        Сторона маршрута наследуется целиком и только если в текущем
        сообщении она не названа ни городом, ни кодом, ни именем
        аэропорта: новый город не должен наследовать старый код.
        Условия показанного списка (бюджет, только прямые, только с
        пересадкой) наследуются, если сообщение не задаёт их явно, —
        так повторный поиск в брони не теряет условия, заданные пользователем.
        """
        if not last_search:
            return slots

        def side(prefix: str) -> tuple:
            new = (
                getattr(slots, prefix + "_city"),
                getattr(slots, prefix + "_code"),
                getattr(slots, prefix + "_airport_name"),
            )
            if any(value is not None for value in new):
                return new
            return (
                last_search.get(prefix + "_city"),
                last_search.get(prefix + "_code"),
                last_search.get(prefix + "_airport_name"),
            )

        origin_city, origin_code, origin_name = side("origin")
        dest_city, dest_code, dest_name = side("destination")
        inherited = last_search.get("constraints") or {}
        # То же правило, что в _run_book: явное «прямой» в сообщении снимает
        # унаследованное «только с пересадкой», иначе повторный поиск строил
        # бы список, противоречащий запросу.
        inherited_transfers_only = (
            None if slots.direct_only is True
            else inherited.get("transfers_only")
        )
        return Slots(
            intent="search",
            origin_city=origin_city,
            origin_code=origin_code,
            origin_airport_name=origin_name,
            destination_city=dest_city,
            destination_code=dest_code,
            destination_airport_name=dest_name,
            date=slots.date or last_search.get("date"),
            direct_only=_first_not_none(
                slots.direct_only, inherited.get("direct_only")
            ),
            transfers_only=_first_not_none(
                slots.transfers_only, inherited_transfers_only
            ),
            max_budget=_first_not_none(
                slots.max_budget, inherited.get("max_budget")
            ),
            utterance=slots.utterance,
        )

    def _needs_new_search(self, slots: Slots, last_search: dict) -> bool:
        """Проверяет, задал ли пользователь новые маршрут или дату.

        Сравниваются только поля, которые пользователь назвал в текущем
        сообщении; незаданные поля не считаются изменением.
        """
        fields = (
            ("origin_city", slots.origin_city),
            ("origin_code", slots.origin_code),
            ("origin_airport_name", slots.origin_airport_name),
            ("destination_city", slots.destination_city),
            ("destination_code", slots.destination_code),
            ("destination_airport_name", slots.destination_airport_name),
            ("date", slots.date),
        )
        if not last_search:
            return any(value is not None for _, value in fields)
        for name, value in fields:
            if value is not None and value != last_search.get(name):
                return True
        return False

    def _no_matching_flights_answer(
        self, flights: list[dict], constraints: dict
    ) -> str:
        """Честный ответ, когда после фильтра не осталось рейсов."""
        has_direct = any(flight.get("direct") for flight in flights)
        if constraints.get("direct_only") and not has_direct:
            lines = [
                "Прямых рейсов по вашему запросу нет. Вот доступные "
                "варианты — рядом указано, почему они не подходят:"
            ]
        else:
            lines = [
                "Рейсов, подходящих под ваши условия, не нашлось. "
                "Вот доступные варианты — рядом указано, почему они "
                "не подходят:"
            ]
        lines.append("")
        for index, flight in enumerate(flights, start=1):
            violations = "; ".join(preference_violations(flight, constraints))
            suffix = f" — {violations}" if violations else ""
            lines.append(format_flight_line(index, flight) + suffix)
        return "\n".join(lines)

    def _resolve_flight_choice(
        self,
        slots: Slots,
        flights: list[dict],
        constraints: dict | None = None,
    ) -> int | None:
        """Выбор рейса: номер, идентификатор или «самый дешёвый».

        Для «самого дешёвого» кандидаты сначала фильтруются по effective
        direct и budget (сообщение → условия показанного списка →
        сохранённые предпочтения). Если подходящих нет, возвращается
        NO_MATCHING_FLIGHT.
        """
        if slots.flight_choice is not None:
            return slots.flight_choice
        if slots.flight_id:
            for index, flight in enumerate(flights, start=1):
                if flight["flight_id"] == slots.flight_id:
                    return index
            return UNKNOWN_FLIGHT_ID  # явно неверный идентификатор
        utterance = slots.utterance.lower()
        if "дешев" in utterance or "дешёв" in utterance:
            candidates = flights
            if constraints is not None:
                candidates = [
                    flight
                    for flight in flights
                    if not preference_violations(flight, constraints)
                ]
            if not candidates:
                return NO_MATCHING_FLIGHT
            cheapest = min(candidates, key=lambda f: f.get("price", 0))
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
