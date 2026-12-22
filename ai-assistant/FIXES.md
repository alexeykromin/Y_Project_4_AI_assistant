# FIXES.md — спецификация правок AI Flight Assistant

Единственный источник правды для агента-исполнителя. Работать строго по ID.
Порядок: M1→M7, затем D1, затем O1→O6. Коммит на каждый ID (`fix(M1): ...`).
После каждого коммита: `uv run pytest` — полностью зелёный.

## Протокол агента

- Читать этот файл целиком перед началом; на каждый ID — только затронутые файлы.
- НЕ менять: контракт `POST /chat` (схемы Pydantic), `booking-service`, `agent-cli`,
  существующие ассерты тестов (кроме механической конверсии O6), решение D1.
- НЕ добавлять runtime-зависимости. Dev-зависимости — только по O6.
- Новые тесты брать из `tests/test_fixes.py` (уже в репо, сначала красные).
- В ответе на каждый ID: diff-summary + вывод pytest.
- Снимок контракта до/после: `curl -s localhost:8000/openapi.json > /tmp/openapi.before.json`
  (после правок diff по схемам `/chat` должен быть пустым).

## M1 — составной ключ сессии (изоляция пользователей)

Файлы: `src/ai_assistant/memory.py`, `src/ai_assistant/agent/engine.py`.
Дефект: сессии ключуются только `session_id`; два пользователя с одинаковым
`session_id` делят историю, `pending_slots`, `last_flights`.
Изменение: ключ `(user_id, session_id)` во всех методах store
(`get_session`, `append_turn`, `set_last_flights`, `get_last_flights`,
`set_pending_slots`, `get_pending_slots`); сигнатуры получают `user_id` первым
аргументом; `FlightAgent.handle` передаёт `user_id` во все вызовы store.
Предпочтения остаются по `user_id`. Докстринг и README привести в соответствие.
Приёмка: `test_same_session_id_different_users_isolated`,
`test_same_session_id_book_does_not_leak_flights`.

## M2 — атомарность хода сессии

Файлы: `memory.py`, `agent/engine.py`.
Дефект: глобальный Lock + чтение состояния вне блокировки → гонка ходов одной сессии.
Изменение: per-session `asyncio.Lock` (словарь блокировок по составному ключу);
весь ход `handle` (чтение состояния → NLU → инструменты → запись истории/pending)
выполняется под блокировкой этой сессии. Разные сессии — параллельно.
Приёмка: `test_concurrent_turns_same_session_serialized`.

## M3 — исключить /metrics из наблюдения

Файл: `src/ai_assistant/app.py`.
Изменение: `Instrumentator(excluded_handlers=["/metrics"]).instrument(app).expose(...)`.
Приёмка: `test_metrics_endpoint_not_observed`.

## M4 — контракт логов: timestamp и отсутствие стека

Файлы: `src/ai_assistant/jsonlog.py`, `app.py`.
Изменение: timestamp = UTC ISO-8601 с миллисекундами и суффиксом `Z`
(`datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{ms:03d}Z"`);
убрать поддержку `exc_info`/поле `exception` (категория + краткое сообщение уже есть);
в middleware убрать `exc_info=True`.
Приёмка: `test_log_timestamp_utc_ms`, `test_log_has_no_stack`.

## M5 — учёт токенов при retry NLU

Файлы: `agent/nlu.py`, `agent/engine.py`.
Дефект: при повторном разборе usage второго вызова теряется.
Изменение: `run_nlu` возвращает список usage всех вызовов (или сумму);
`handle` добавляет их все в `usages`.
Приёмка: `test_nlu_retry_counts_both_usages`.

## M6 — дашборд: p99 вместо p100, корректный override

Файл: `observability/grafana/dashboards/ai-flight-assistant.json`.
Изменение: target C панели 2 → `histogram_quantile(0.99, sum by (le) (rate(http_request_duration_seconds_bucket[5m])))`,
legend `p99 все эндпоинты`; override правой оси панели 3 матчить
`{"id":"byRegexp","options":"/Ошибок за 5 мин:.*/"}` вместо byName с шаблоном.
Приёмка: smoke-проверка presence панелей; p99 конечен на тестовых данных.

## M7 — комментарий лимита в .env.example

Файл: `.env.example`.
Изменение: комментарий «лимит на IP клиента (slowapi get_remote_address); за NAT
общий лимит» вместо «на пользователя». Поведение не менять.

## D1 = C — доменные ошибки booking: 200 + мост наблюдаемости

Решение принято владельцем: бизнес-исходы booking (404/409/422) остаются HTTP 200
с честным извинением в диалоге; инфраструктурные сбои — 502/503 как сейчас.
Изменение: в `app.py` при `outcome.error` типа `BookingError` добавлять в лог
доп. поле `booking_error_type` (`exc.error_type`), сохраняя
`error_category=null` и событие `http_request_completed` (контракт логов).
В README раздел «Известные ограничения/решения»: граница бизнес-исход vs сбой
зависимости и обоснование 200 для бизнес-исходов.
Приёмка: `test_booking_error_log_bridge`; существующие тесты 200/502/503 целы.

## O1 — named volumes мониторинга

Файл: `docker-compose.yml`.
Добавить `prometheus_data:/prometheus`, `grafana_data:/var/lib/grafana` и объявить тома.
Приёмка: smoke после `up --force-recreate` видит дашборд и ряды.

## O2 — readiness /health

Файл: `app.py`.
`/health` делает лёгкий `GET /airports` booking-клиентом (таймаут ≤2 с);
при `BookingError`/`BookingServiceUnavailable` → 503 `{"status":"degraded"}`,
иначе 200 `{"status":"ok"}`. Не метрить как ошибку чата.
Приёмка: `test_health_reflects_booking_state`.

## O3 — вытеснение памяти

Файлы: `memory.py`, `settings.py`, `.env.example`, README.
`MemoryStore(max_sessions: int = 1000, ttl_seconds: float = 86400)`;
настройки `MEMORY_MAX_SESSIONS`, `MEMORY_TTL_SECONDS`; вытеснение LRU+TTL
при обращении; предпочтения не вытеснять (или отдельный上限 — задокументировать).
Приёмка: `test_memory_evicts_inactive_sessions`.

## O4 — точное сообщение при неверном явном flight_id

Файл: `agent/engine.py`.
`_resolve_flight_choice` возвращает sentinel для «явный id не из списка»;
`_run_book` отвечает «Рейс <id> не найден среди показанных вариантов»,
а не «назовите номер 1..N».
Приёмка: `test_unknown_explicit_flight_id_message`.

## O5 — миграция на structlog

Файлы: `jsonlog.py`, `app.py`, `pyproject.toml`.
Заменить самописный JsonFormatter на structlog (stdlib LoggerFactory +
ProcessorFormatter + JSONRenderer, ensure_ascii=False), сохранив контракт полей
и событие-имена; логи пишутся через logging-мост (caplog/pytest-совместимость).
Добавить runtime-зависимость `structlog` (единственное разрешённое исключение).
Приёмка: `test_log_timestamp_utc_ms`, `test_log_has_no_stack`, `test_booking_error_log_bridge` зелёные.

## O6 — полный вариант: только покрытые курсом инструменты

Файлы: `pyproject.toml`, `uv.lock`, `Dockerfile`, `tests/*`, `tests/conftest.py`, `README.md`.
1. Убрать `dirty-equals`: все матчеры → обычные assert.
2. Убрать `pytest-asyncio`: все тесты → синхронные `def test_*`, внутри
   `asyncio.run(_scenario())`; async-фикстура `client` удаляется, вместо неё
   helper `async_client(app)` (код ниже). `asyncio_mode` убрать из pytest-конфига.
3. Убрать `hatchling`: удалить `[build-system]` и `[tool.hatch...]`;
   `uv lock`; в Dockerfile `RUN uv sync --frozen --no-dev --no-install-project`,
   `ENV PYTHONPATH=/app/src`; CMD/healthcheck через `uv run --no-sync` остаются.
   `pythonpath=[".","src"]` в pytest-конфиге сохраняется.
4. README и smoke: `uvx --from ./agent-cli ...` → `uv run --project ./agent-cli ai-flight-chat ...`.
Приёмка: `uv run pytest` зелёный; `docker compose up --build` работает; smoke зелёный.

### Helper для конверсии тестов (вставить в tests/conftest.py)

```python
import asyncio
from contextlib import asynccontextmanager

@asynccontextmanager
async def async_client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c

def run(coro):
    return asyncio.run(coro)
```

Шаблон конверсии существующего теста:

```python
def test_example(app, fake_llm, transport_state):
    async def scenario():
        async with async_client(app) as client:
            ...  # тело прежнего async-теста без изменений ассертов
    run(scenario())
```

## Финальная проверка

`uv run pytest` && `bash scripts/smoke.sh` — оба зелёные.
Diff openapi по `/chat` пустой. README обновлён (D1, O3, O6, команды).