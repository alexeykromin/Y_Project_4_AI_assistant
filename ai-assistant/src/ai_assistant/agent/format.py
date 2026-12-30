"""Форматирование ответов агента на русском языке.

Форматтер получает данные, полученные от сервиса бронирований, и \
превращает их в текст без изменений значений — коды, цены и идентификаторы \
воспроизводятся дословно из ответов API.
"""

from datetime import datetime

WEEKDAYS = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)

MONTHS = (
    "",
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)


def format_date(value: str) -> str:
    """2026-10-10 -> 10 октября 2026 (суббота)."""

    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return value
    weekday = WEEKDAYS[parsed.weekday()]
    return (
        f"{parsed.day} {MONTHS[parsed.month]} {parsed.year} ({weekday})"
    )


def _parse_iso(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None


def format_time(value: str) -> str:
    """ISO-время -> строка HH:MM, 12 октября -> без изменений."""

    parsed = _parse_iso(value)
    if parsed is None:
        return value
    return parsed.strftime("%H:%M")


def format_price(value: int, currency: str = "RUB") -> str:
    """Цена в рублях с разделителями разрядов."""

    if currency.upper() == "RUB":
        return f"{value:,}".replace(",", " ") + " руб."
    return f"{value} {currency}"


def format_flight_line(index: int, flight: dict) -> str:
    """Одна строка списка рейсов.

    Пример: «1. SU-100, 09:00 — 10:35 (1 ч 35 м), прямой, 8 100 руб., \
осталось 8 мест».
    """

    dep = _parse_iso(flight.get("departure_at", ""))
    arr = _parse_iso(flight.get("arrival_at", ""))
    if dep and arr:
        minutes = max(0, int((arr - dep).total_seconds() // 60))
        duration = f"{minutes // 60} ч {minutes % 60} м"
        time_span = f"{dep.strftime('%H:%M')} — {arr.strftime('%H:%M')}"
    else:
        duration = "время уточняется"
        time_span = "время уточняется"

    direct = "прямой" if flight.get("direct") else "с пересадкой"
    price = format_price(int(flight.get("price", 0)))
    flight_id = flight.get("flight_id", "?")

    return (
        f"{index}. {flight_id}, вылет {time_span}, в пути {duration}, "
        f"{direct}, {price}"
    )


def format_flights_list(flights: list[dict], title: str) -> str:
    """Список рейсов с заголовком и итоговой строкой о самом дешёвом."""

    lines = [title, ""]
    for index, flight in enumerate(flights, start=1):
        lines.append(format_flight_line(index, flight))
    if flights:
        cheapest = min(flights, key=lambda f: int(f.get("price", 0)))
        lines.append("")
        lines.append(
            f"Самый дешёвый — {cheapest['flight_id']} за "
            f"{format_price(int(cheapest.get('price', 0)))}."
        )
    return "\n".join(lines)


def format_booking_line(booking: dict, flight: dict | None = None) -> str:
    """Одна строка списка бронирований.

    Пример: «1. booking-001 — SU-100 на 10 октября 2026, 09:00, \
статус: подтверждено».
    """

    booking_id = booking.get("booking_id", "?")
    status = booking.get("status", "?")
    status_ru = "подтверждено" if status == "confirmed" else "отменено"
    if flight is not None:
        dep = _parse_iso(flight.get("departure_at", ""))
        dep_str = dep.strftime("%d.%m.%Y %H:%M") if dep else "дата уточняется"
        return (
            f"{booking_id} — рейс {flight.get('flight_id', '?')} "
            f"на {dep_str}, статус: {status_ru}"
        )
    return f"{booking_id} — рейс {booking.get('flight_id', '?')}, статус: {status_ru}"


def format_bookings_list(bookings: list[dict]) -> str:
    """Список бронирований пользователя."""

    if not bookings:
        return "У вас пока нет бронирований."
    lines = ["Ваши бронирования:", ""]
    for index, booking in enumerate(bookings, start=1):
        lines.append(f"{index}. {format_booking_line(booking)}")
    return "\n".join(lines)


def preference_violations(flight: dict, prefs: dict) -> list[str]:
    """Возвращает список нарушений предпочтений для одного рейса.

    prefs — словарь с ключами max_budget и direct_only; значения None \
означают, что ограничение не задано.
    """

    violations: list[str] = []
    max_budget = prefs.get("max_budget")
    if max_budget is not None and int(flight.get("price", 0)) > int(max_budget):
        violations.append(
            f"превышает бюджет {format_price(int(max_budget))} "
            f"(цена {format_price(int(flight.get('price', 0)))})"
        )
    direct_only = prefs.get("direct_only")
    if direct_only and not flight.get("direct"):
        violations.append("рейс с пересадкой (предпочтение — только прямые)")
    if prefs.get("transfers_only") and flight.get("direct"):
        violations.append("рейс прямой (условие — только с пересадкой)")
    return violations
