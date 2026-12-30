"""Слой понимания запроса (NLU).

LLM превращает сообщение пользователя и контекст сессии в JSON-объект
`slots` со строгой схемой. Формат ответа фиксирован, поэтому парсинг
зашит в коде и проверяется в тестах: модель выбирает только значения
из справочника, а код движка применяет их к данным сервиса
бронирований. Так агент не может придумать коды, цены и рейсы.
"""

import json
from dataclasses import dataclass
from datetime import datetime

from ai_assistant.llm.base import LLMError, LLMResult, LLMUsage
from ai_assistant.llm.client import LLMClient

SYSTEM_PROMPT = """\
Ты — слот-экстрактор диалогового ассистента по авиаперелётам.
Ваша единственная задача — разобрать последнее сообщение пользователя \
и вернуть строго JSON-объект slots без какого-либо сопроводительного текста.

Схема slots (все поля обязательные; неизвестное — null, пустой выбор — []):
- intent: одно из "search" | "book" | "list_bookings" | "cancel" | "set_preferences" | "small_talk" | "unknown"
- origin: {"city": str|null, "code": str|null, "airport_name": str|null}
- destination: аналогично origin
- date: "YYYY-MM-DD" | null   (только конкретная дата; «на выходных» — null)
- direct_only: true|false|null  (true — только прямые, false — «с пересадками тоже», null — не упомянуто)
- transfers_only: true|false|null  (true — ТОЛЬКО при явном «только с пересадкой»; «пересадки тоже ок» — это direct_only=false, а не transfers_only)
- max_budget: int|null  (максимальная цена в рублях из сообщения)
- flight_choice: int|null  (номер рейса в списке, 1-based)
- booking_choice: int|null  (номер бронирования в списке, 1-based)
- flight_id: str|null  (идентификатор рейса, если пользователь назвал его явно)
- booking_id: str|null  (идентификатор бронирования, если пользователь назвал его явно)
- confirm: true|false|null  (явное согласие/отказ)
- utterance: str  (краткая суть сообщения пользователя, до 200 символов)

Правила:
1. Не выдумывайте города, коды, даты и цены. Код аэропорта заполняйте \
только если пользователь сам назвал его или он есть в history_context.
2. В history_context переданы слоты предыдущих сообщений этой сессии. \
Новое сообщение пользователя главнее: если пользователь не упоминает \
поле, а в контексте оно есть — перенесите его в ответ, кроме случая, \
когда текущий intent явно противоречит контексту.
3. Копируйте формулировки дат только в виде YYYY-MM-DD; «завтра» без \
даты в контексте — null.
4. Отвечайте одним JSON-объектом, без markdown-разметки.
"""

INTENTS = (
    "search",
    "book",
    "list_bookings",
    "cancel",
    "set_preferences",
    "small_talk",
    "unknown",
)


class NLUError(Exception):
    """Модель вернула ответ, который не удалось разобрать.

    usages — расход токенов всех обращений к модели, включая неудачные
    попытки; движок переносит его в AgentOutcome, чтобы токены не
    терялись при ошибке.
    """

    def __init__(
        self,
        message: str = "",
        *,
        usages: list[LLMUsage] | None = None,
    ) -> None:
        super().__init__(message)
        self.usages: list[LLMUsage] = list(usages or [])


@dataclass(slots=True)
class Slots:
    """Результат разбора сообщения пользователя."""

    intent: str = "unknown"
    origin_city: str | None = None
    origin_code: str | None = None
    origin_airport_name: str | None = None
    destination_city: str | None = None
    destination_code: str | None = None
    destination_airport_name: str | None = None
    date: str | None = None
    direct_only: bool | None = None
    transfers_only: bool | None = None
    max_budget: int | None = None
    flight_choice: int | None = None
    booking_choice: int | None = None
    flight_id: str | None = None
    booking_id: str | None = None
    confirm: bool | None = None
    utterance: str = ""


def parse_slots(raw: str) -> Slots:
    """Разбирает JSON-ответ модели в Slots; при нарушении схемы — NLUError.

    Модель может обернуть JSON в ```-блок — он снимается. Значения
    вне справочников приводятся к допустимым или отбрасываются, чтобы
    движок получал только проверенные данные. Типовые огрехи модели
    закаляются: числа-строки ("2", "10000") приводятся к int, дата без
    ведущего нуля ("2026-11-5") нормализуется к ISO; явный номер 0 и
    отрицательный номер сохраняются (движок ответит подсказкой диапазона,
    а не потеряет ввод).
    """

    if not isinstance(raw, str):
        raise NLUError("модель вернула не-JSON ответ")
    text = raw.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        text = text[first_newline + 1 :] if first_newline != -1 else text[3:]
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise NLUError("модель вернула не-JSON ответ") from exc
    if not isinstance(obj, dict):
        raise NLUError("модель вернула JSON не-объект")

    intent = obj.get("intent")
    if intent not in INTENTS:
        raise NLUError(f"модель вернула неизвестный intent: {intent!r}")

    def _clean_str(value: object) -> str | None:
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    def _clean_bool(value: object) -> bool | None:
        if isinstance(value, bool):
            return value
        return None

    def _clean_int(value: object, minimum: int | None = 1) -> int | None:
        """Целое не ниже minimum (None — без нижней границы).

        Цифровая строка (в том числе с минусом) закаляется, bool — нет.
        Значение ниже minimum отбрасывается как «не задано»; для номеров
        по списку minimum=None, чтобы 0 и отрицательные дошли до движка
        и получили подсказку «от 1 до N».
        """
        if isinstance(value, bool):
            return None
        number: int | None = None
        if isinstance(value, int):
            number = value
        elif isinstance(value, str):
            text = value.strip()
            digits = text[1:] if text.startswith("-") else text
            if digits.isdigit():
                number = int(text)
        if number is None:
            return None
        return number if minimum is None or number >= minimum else None

    def _clean_date(value: object) -> str | None:
        """Дата YYYY-MM-DD; не padded вариант нормализуется через strptime."""
        if not isinstance(value, str):
            return None
        try:
            return datetime.strptime(value.strip(), "%Y-%m-%d").date().isoformat()
        except ValueError:
            return None

    origin = obj.get("origin") if isinstance(obj.get("origin"), dict) else {}
    destination = (
        obj.get("destination") if isinstance(obj.get("destination"), dict) else {}
    )

    return Slots(
        intent=intent,
        origin_city=_clean_str(origin.get("city")),
        origin_code=_clean_str(origin.get("code")),
        origin_airport_name=_clean_str(origin.get("airport_name")),
        destination_city=_clean_str(destination.get("city")),
        destination_code=_clean_str(destination.get("code")),
        destination_airport_name=_clean_str(destination.get("airport_name")),
        date=_clean_date(obj.get("date")),
        direct_only=_clean_bool(obj.get("direct_only")),
        transfers_only=_clean_bool(obj.get("transfers_only")),
        max_budget=_clean_int(obj.get("max_budget")),
        flight_choice=_clean_int(obj.get("flight_choice"), None),
        booking_choice=_clean_int(obj.get("booking_choice"), None),
        flight_id=_clean_str(obj.get("flight_id")),
        booking_id=_clean_str(obj.get("booking_id")),
        confirm=_clean_bool(obj.get("confirm")),
        utterance=_clean_str(obj.get("utterance")) or "",
    )


def build_history_context(pending_slots: dict) -> str:
    """Собирает компактное описание контекста сессии для промпта.

    pending_slots — слоты последнего разбора; в промпт идут только
    заполненные поля, чтобы не раздувать контекст.
    """

    if not pending_slots:
        return "нет"
    return json.dumps(pending_slots, ensure_ascii=False)


async def run_nlu(
    llm: LLMClient,
    session_messages: list[dict[str, str]],
    user_message: str,
    pending_slots: dict,
    *,
    endpoint: str = "/chat",
) -> tuple[Slots, list[LLMResult]]:
    """Разбирает сообщение пользователя с учётом истории сессии.

    Возвращает распознанные слоты и список результатов всех обращений к
    модели (включая повторную попытку) — так расход токенов каждой
    попытки попадает в метрики. При ошибке разбора делает одну повторную
    попытку с подсказкой об ошибке, затем поднимает NLUError.
    """

    context = build_history_context(pending_slots)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *session_messages,
        {
            "role": "user",
            "content": json.dumps(
                {
                    "message": user_message,
                    "history_context": context,
                    "today": "2026-10-10",
                },
                ensure_ascii=False,
            ),
        },
    ]
    results: list[LLMResult] = []
    try:
        result = await llm.chat(
            messages, endpoint=endpoint, response_format={"type": "json_object"}
        )
        results.append(result)
        try:
            slots = parse_slots(result.content)
        except NLUError as first_error:
            retry_messages = [
                *messages,
                {
                    "role": "assistant",
                    "content": result.content,
                },
                {
                    "role": "user",
                    "content": (
                        f"Предыдущий ответ не удалось разобрать: {first_error}. "
                        "Верните JSON строго по схеме."
                    ),
                },
            ]
            result = await llm.chat(
                retry_messages,
                endpoint=endpoint,
                response_format={"type": "json_object"},
            )
            results.append(result)
            slots = parse_slots(result.content)
        return slots, results
    except Exception as exc:
        # Расход уже выполненных обращений не должен теряться вместе
        # с ошибкой: движок учтёт его в метрике и логе.
        exc.usages = [item.usage for item in results]
        exc.model = results[-1].model if results else None
        raise