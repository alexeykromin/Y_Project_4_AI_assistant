"""Заглушка LLM для тестов и локальной работы без обращения к реальной модели.

Два режима:

- scripted — тесты задают последовательность ответов; каждое обращение
  снимает следующий ответ из очереди. Ответы предсказуемы, реальный
  LLM API не используется.
- rules — если scripted_answers пуст, заглушка разбирает сообщение
  по ключевым словам и возвращает слоты по схеме NLU. Это режим
  LLM_FAKE_ENABLED=1: сервис можно поднять и проверить без ключа
  к реальной модели. Разбор детерминированный: одни и те же слова
  дают один и тот же ответ.

Протокол LLMClient воспроизводится полностью, включая usage.
"""

import json
import re
from datetime import date

from ai_assistant.llm.base import LLMError, LLMResult, LLMUsage

MONTHS = {
    "января": 1,
    "февраля": 2,
    "марта": 3,
    "апреля": 4,
    "мая": 5,
    "июня": 6,
    "июля": 7,
    "августа": 8,
    "сентября": 9,
    "октября": 10,
    "ноября": 11,
    "декабря": 12,
}

# Города из справочника учебного сервиса (data.py booking-service).
# Заглушке достаточно распознать город: код подбирает движок через
# GET /airports реального сервиса.
CITIES = (
    "Москва",
    "Санкт-Петербург",
    "Казань",
    "Сочи",
    "Екатеринбург",
    "Новосибирск",
    "Уфа",
    "Самара",
    "Минеральные Воды",
    "Челябинск",
    "Омск",
    "Красноярск",
    "Иркутск",
    "Владивосток",
    "Хабаровск",
    "Нижний Новгород",
    "Волгоград",
    "Калининград",
    "Махачкала",
    "Стамбул",
    "Дубай",
    "Тбилиси",
    "Ереван",
    "Алматы",
    "Ташкент",
    "Пекин",
    "Бангкок",
    "Пхукет",
    "Архангельск",
    "Астрахань",
    "Барнаул",
    "Благовещенск",
    "Братск",
    "Чебоксары",
    "Белгород",
    "Магадан",
    "Геленджик",
    "Грозный",
    "Ижевск",
    "Калуга",
    "Курган",
    "Краснодар",
    "Комсомольск-на-Амуре",
    "Мурманск",
    "Магнитогорск",
    "Набережные Челны",
    "Новый Уренгой",
    "Пермь",
    "Петрозаводск",
    "Петропавловск-Камчатский",
    "Псков",
    "Оренбург",
    "Сыктывкар",
    "Тюмень",
    "Томск",
    "Южно-Сахалинск",
    "Ульяновск",
    "Якутск",
    "Абу-Даби",
    "Доха",
    "Каир",
    "Белград",
    "Баку",
    "Бишкек",
    "Астана",
    "Дели",
    "Гоа",
    "Мале",
    "Коломбо",
    "Ханой",
    "Хошимин",
    "Денпасар",
    "Куала-Лумпур",
    "Сингапур",
    "Сеул",
    "Токио",
    "Гуанчжоу",
    "Гонконг",
)

AIRPORT_CODES = (
    "SVO",
    "DME",
    "VKO",
    "LED",
    "KZN",
    "AER",
    "SVX",
    "OVB",
    "UFA",
    "KUF",
    "MRV",
    "CEK",
    "OMS",
    "KJA",
    "IKT",
    "VVO",
    "KHV",
    "GOJ",
    "VOG",
    "KGD",
    "MCX",
    "IST",
    "DXB",
    "TBS",
    "EVN",
    "ALA",
    "TAS",
    "PEK",
    "BKK",
    "HKT",
    "ARH",
    "ASF",
    "BAX",
    "BQS",
    "BTK",
    "CSY",
    "EGO",
    "GDX",
    "GDZ",
    "GRV",
    "IJK",
    "KLF",
    "KRO",
    "KRR",
    "KXK",
    "MMK",
    "MQF",
    "NBC",
    "NUX",
    "PEE",
    "PES",
    "PKC",
    "PKV",
    "REN",
    "SCW",
    "TJM",
    "TOF",
    "UUS",
    "ULV",
    "YKS",
    "AUH",
    "DOH",
    "CAI",
    "BEG",
    "GYD",
    "FRU",
    "NQZ",
    "DEL",
    "GOI",
    "MLE",
    "CMB",
    "HAN",
    "SGN",
    "DPS",
    "KUL",
    "SIN",
    "ICN",
    "NRT",
    "CAN",
    "HKG",
)

FLIGHT_PREFIXES = ("SU", "S7", "DP", "U6")
BOOKING_PREFIX = "booking-"


def _extract_date(message: str) -> str | None:
    """Извлекает дату вида «10 октября» или «2026-10-10»."""

    iso = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", message)
    if iso:
        return iso.group(0)
    match = re.search(r"(\d{1,2})\s+([а-яё]+)", message.lower())
    if match:
        day = int(match.group(1))
        month = MONTHS.get(match.group(2))
        if month and 1 <= day <= 31:
            return f"2026-{month:02d}-{day:02d}"
    return None


def _extract_budget(message: str) -> int | None:
    """Извлекает бюджет: «до 15000», «бюджет 12 тысяч»."""

    match = re.search(r"до\s*(\d{4,6})", message)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d{4,6})", message)
    if match and ("бюджет" in message or "руб" in message):
        return int(match.group(1))
    return None


def _stem(city: str) -> str:
    """Основа слова для поиска города в склоняемых формах.

    «Москва» -> «москв» (совпадёт с «Москвы», «Москву»), «Казань» -> «казан».
    Основа не короче 4 символов, чтобы избежать ложных совпадений.
    """

    words = city.lower().split()
    stemmed = []
    for word in words:
        keep = max(4, len(word) - 1)
        stemmed.append(word[:keep])
    return " ".join(stemmed)


def _extract_cities(message: str) -> list[str]:
    """Возвращает города, упомянутые в сообщении, в порядке появления."""

    found: list[tuple[int, str]] = []
    lowered = message.lower()
    for city in CITIES:
        position = lowered.find(_stem(city))
        if position != -1:
            found.append((position, city))
    found.sort()
    return [city for _, city in found]


def _extract_code(message: str) -> str | None:
    """Извлекает явно названный код аэропорта."""

    for token in re.findall(r"\b[A-ZА-ЯЁ]{2,4}\b", message):
        if token in AIRPORT_CODES:
            return token
    return None


def _extract_flight_id(message: str) -> str | None:
    """Извлекает идентификатор рейса вида SU-1234."""

    match = re.search(r"\b([A-Z]{2})-(\d{2,5})\b", message)
    if match and match.group(1) in FLIGHT_PREFIXES:
        return match.group(0)
    return None


def _extract_booking_id(message: str) -> str | None:
    """Извлекает идентификатор бронирования booking-NNN."""

    match = re.search(rf"\b{BOOKING_PREFIX}(\d+)\b", message, re.IGNORECASE)
    if match:
        return match.group(0).lower()
    return None


_MONTH_NAMES = "|".join(MONTHS)  # января|февраля|…|декабря


def _extract_choice(message: str) -> int | None:
    """Извлекает выбор по номеру или порядковому числительному.

    Цифры в датах («на 5 ноября», «2026-11-05») номером не считаются, а
    «вторник» — не «второй»: иначе «самый дешёвый на 5 ноября» бронирует
    пятый рейс списка вместо самого дешёвого.
    """

    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", message.lower())
    text = re.sub(rf"\b\d{{1,2}}\s+(?:{_MONTH_NAMES})\b", " ", text)
    if re.search(r"\bперв(?:ый|ая|ое|ую|ого|ому|ым|ом|ой)\b", text):
        return 1
    if re.search(r"\bвтор(?:ой|ая|ое|ую|ого|ому|ым|ом)\b", text):
        return 2
    if re.search(r"\bтрет(?:ий|ья|ье|ью|его|ей|им|ем|ьего|ьей|ьему|ьем|ьими)\b", text):
        return 3
    match = re.search(r"\b(\d)\b", text)
    if match:
        return int(match.group(1))
    return None


def _extract_confirm(message: str) -> bool | None:
    """Извлекает явное согласие или отказ.

    Подходит только сообщение, целиком состоящее из «да»/«нет» и их
    синонимов («да», «нет, не надо»). «Да нет, не надо» и «давай
    забронируй первый» подтверждением не являются: в них первое слово
    относится к другой фразе, и согласие означало бы отмену или бронь
    без желания пользователя.
    """

    lowered = message.lower().strip()
    yes = r"(?:да|конечно|давай|подтверждаю)"
    no = r"(?:нет|не надо|не|откажись)"
    if re.fullmatch(rf"{yes}(?:[,.!? ]*{yes})*[,.!? ]*", lowered):
        return True
    if re.fullmatch(rf"{no}(?:[,.!? ]*{no})*[,.!? ]*", lowered):
        return False
    return None


def _extract_direct_only(message: str) -> bool | None:
    """Извлекает предпочтение по пересадкам."""

    lowered = message.lower()
    if "только с пересадк" in lowered:
        return False
    if "прям" in lowered or "без пересадок" in lowered:
        return True
    if "пересадк" in lowered and "без пересадок" not in lowered:
        return False
    return None


def _extract_transfers_only(message: str) -> bool | None:
    """Явное «только с пересадкой»; «пересадки тоже ок» — не оно."""

    if "только с пересадк" in message.lower():
        return True
    return None


def _route_candidates(message: str) -> list[tuple[str, str, str, str]]:
    """Кандидаты пунктов маршрута: (позиция, предлог, тип, значение).

    Тип: "city" — известный город, "code" — код аэропорта, "unknown" —
    слово после предлога, не совпавшее со справочником (например «Париж»).
    Предлог «из» отмечает отправление, «в» — назначение.
    """

    candidates: list[tuple[str, str, str, str]] = []
    for match in re.finditer(
        r"\b(?:из|в)\s+([А-ЯЁA-Z][А-ЯЁа-яёA-Za-z-]+)", message
    ):
        preposition = "из" if match.group(0).split()[0] == "из" else "в"
        word = match.group(1)
        position = str(match.start(1))
        if word.upper() in AIRPORT_CODES:
            candidates.append((position, preposition, "code", word.upper()))
        elif any(_stem(city) in word.lower() for city in CITIES):
            city = next(c for c in CITIES if _stem(c) in word.lower())
            candidates.append((position, preposition, "city", city))
        elif word.isupper() and len(word) >= 2:
            candidates.append((position, preposition, "unknown", word))
        elif not word.isupper():
            # Неизвестный город в склонении: «из Парижа».
            candidates.append((position, preposition, "unknown", word))
    return candidates


def _location_from_candidates(candidates: list[tuple[str, str, str, str]]):
    """Распределяет кандидатов по origin/destination с учётом предлогов.

    Значение unknown передаётся как city: движок проверит город по
    справочнику GET /airports и честно ответит, что город не найден.
    Падежное окончание снимается той же эвристикой, что и для известных
    городов («из Парижа» -> «Париж»).
    """

    origin: dict | None = None
    destination: dict | None = None
    for _, preposition, kind, value in candidates:
        if kind == "unknown":
            kind = "city"
            value = value[: max(4, len(value) - 1)]
        if preposition == "из" and origin is None:
            origin = {kind: value}
        elif preposition == "в" and destination is None:
            destination = {kind: value}
    return origin, destination


def _intent_of(message: str, confirm: bool | None) -> str:
    """Определяет intent по ключевым словам.

    Явные глаголы действия проверяются раньше «да»/«нет»: «давай забронируй
    первый» — это бронь, а не ответ на вопрос об отмене. Ответом на вопрос
    (intent=cancel) «да»/«нет» считаются, только если в сообщении больше
    ничего нет — вызов вне ожидания обрабатывает _rules_slots.
    """
    lowered = message.lower()
    if re.search(r"отмен", lowered):
        return "cancel"
    if re.search(r"заброн|заброни|забронируй|оформи билет|сделай брон", lowered):
        return "book"
    if re.search(r"мои бронирован|покажи бронирован|список бронирован", lowered):
        return "list_bookings"
    if re.search(r"найди|поищи|какие рейс|что летит", lowered):
        return "search"
    if re.search(r"показывай|предпочит|только прям|бюджет", lowered):
        return "set_preferences"
    if confirm is not None:
        return "cancel"  # ответ на уточняющий вопрос
    if re.search(r"рейс", lowered):
        return "search"
    return "small_talk"


def _empty_location() -> dict:
    return {"city": None, "code": None, "airport_name": None}


def _rules_slots(message: str, pending_slots: dict) -> dict:
    """Собирает слоты по схеме NLU из одного сообщения (режим rules)."""

    confirm = _extract_confirm(message)
    awaiting = pending_slots.get("awaiting_cancel_confirm")
    if confirm is not None and not awaiting:
        # «да»/«нет» вне контекста ожидания ничего не делают: движок ответит
        # подсказкой, а не запустит сценарий отмены.
        intent = "unknown"
    else:
        intent = _intent_of(message, confirm)
    flight_id = _extract_flight_id(message)
    booking_id = _extract_booking_id(message)

    origin = _empty_location()
    destination = _empty_location()
    if intent in ("search", "book"):
        candidates = _route_candidates(message)
        cand_origin, cand_destination = _location_from_candidates(candidates)
        if cand_origin:
            origin.update(cand_origin)
        if cand_destination:
            destination.update(cand_destination)

    date_value = _extract_date(message)
    last_slots = pending_slots.get("last_slots") or {}
    if date_value is None and intent in ("search", "book"):
        date_value = last_slots.get("date")

    direct_only = _extract_direct_only(message)
    budget = _extract_budget(message)

    flight_choice = _extract_choice(message) if intent == "book" else None
    booking_choice = _extract_choice(message) if intent == "cancel" else None

    return {
        "intent": intent,
        "origin": origin,
        "destination": destination,
        "date": date_value,
        "direct_only": direct_only,
        "transfers_only": _extract_transfers_only(message),
        "max_budget": budget,
        "flight_choice": flight_choice,
        "booking_choice": booking_choice,
        "flight_id": flight_id,
        "booking_id": booking_id,
        "confirm": confirm,
        "utterance": message[:200],
    }


class FakeLLMClient:
    """Предсказуемая заглушка LLM для тестов и демо-режима.

    Args:
        model: имя модели, возвращаемое в ответах.
        scripted_answers: список ответов модели по очереди; тесты
            задают их для воспроизводимости.
        fail_on_call: номер обращения (с 1), на котором поднять LLMError;
            имитирует недоступность внешнего LLM API.
        usage: фиксированный расход токенов на каждое обращение.
    """

    def __init__(
        self,
        model: str = "fake-model",
        scripted_answers: list[str] | None = None,
        fail_on_call: int | None = None,
        usage: tuple[int, int] = (100, 20),
    ) -> None:
        self.model = model
        self.scripted_answers = list(scripted_answers or [])
        self.fail_on_call = fail_on_call
        self.usage = usage
        self.calls: list[list[dict[str, str]]] = []
        self._counter = 0

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        endpoint: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: dict[str, str] | None = None,
    ) -> LLMResult:
        """Возвращает запрограммированный или разобранный по правилам ответ."""

        self.calls.append(messages)
        self._counter += 1
        if self.fail_on_call is not None and self._counter >= self.fail_on_call:
            raise LLMError("LLM API недоступен (запрограммировано в тесте)")
        if self.scripted_answers:
            content = self.scripted_answers.pop(0)
        else:
            # Режим rules: последнее сообщение пользователя + контекст сессии.
            last_user = next(
                (
                    m["content"]
                    for m in reversed(messages)
                    if m["role"] == "user"
                ),
                "",
            )
            pending: dict = {}
            try:
                payload = json.loads(last_user)
                if isinstance(payload, dict):
                    context = payload.get("history_context")
                    if isinstance(context, str) and context != "нет":
                        pending = json.loads(context)
                    message = payload.get("message", "")
                else:
                    message = last_user
            except json.JSONDecodeError:
                message = last_user
            content = json.dumps(
                _rules_slots(str(message), pending), ensure_ascii=False
            )
        return LLMResult(
            content=content,
            usage=LLMUsage(input_tokens=self.usage[0], output_tokens=self.usage[1]),
            model=self.model,
        )

    @property
    def call_count(self) -> int:
        """Сколько раз агент обращался к модели."""

        return len(self.calls)
