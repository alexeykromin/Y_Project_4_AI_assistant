#!/usr/bin/env bash
# Дополнительная live-матрица ревьюера — запускать после review_matrix.sh
# (или самостоятельно при поднятых контейнерах).
# Запуск: bash scripts/review_matrix2.sh 2>&1 | tee /tmp/matrix2.log
# Скрипт сам переходит в корень решения (ai-assistant).
# Лимит 5/мин на IP → паузы 70с между группами с обращениями к /chat (~6 минут).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

CHAT=localhost:8000/chat
BOOK=localhost:8671

# --- метрики из первоисточника: /metrics, без lag scrape и без *_created ---
mt() { # mt METRIC [LABEL_FRAGMENT] — сумма значений серии
  local metric="$1" labels="${2:-}"
  curl -s localhost:8000/metrics | awk -v m="$metric" -v l="$labels" '
    /^#/ { next }
    {
      name = $1; sub(/\{.*/, "", name)
      if (name != m) next
      if (l != "" && index($1, l) == 0) next
      s += $2
    }
    END { printf "%.0f\n", s + 0 }'
}
# Код ответа + тело: при 429/422 видно, ЧТО именно вернул сервис.
chat() {
  local raw code body
  raw=$(curl -s -w $'\n%{http_code}' "$CHAT" -H 'Content-Type: application/json' \
    -d "{\"user_id\":\"$1\",\"session_id\":\"$2\",\"message\":\"$3\"}")
  code=${raw##*$'\n'}; body=${raw%$'\n'*}
  if [ -z "$body" ]; then printf '[HTTP %s] (пустое тело)\n' "$code"; return; fi
  printf '%s' "$body" \
    | jq -r --arg c "$code" '"[HTTP \($c)] " + (.answer // tostring)' 2>/dev/null \
    || printf '[HTTP %s] %s\n' "$code" "$body"
}
hdr()  { printf '\n===== %s =====\n' "$1"; }
hdrp() { printf '\n===== %s =====\n' "$1"; sleep 70; }

hdr "L15 /health: деградация и восстановление (без /chat — лимит не тратим)"
# /health не статический: пробует booking-service (GET /airports, таймаут 2с),
# поэтому после остановки контейнера ждём честный 503, после старта — 200.
# Побочный эффект: пробы /health тоже пишут booking_service_errors_total.
curl -s localhost:8000/health; echo
docker compose stop booking-service >/dev/null
s=""
for i in $(seq 1 10); do
  s=$(curl -s -o /dev/null -w '%{http_code}' localhost:8000/health)
  [ "$s" = "503" ] && break; sleep 1
done
echo "health после остановки booking: HTTP $s (ждём 503)"
docker compose start booking-service >/dev/null
s=""
for i in $(seq 1 30); do
  s=$(curl -s -o /dev/null -w '%{http_code}' localhost:8000/health)
  [ "$s" = "200" ] && break; sleep 2
done
echo "health после восстановления: HTTP $s (ждём 200)"

hdrp "L16 изоляция пользователей: общий session_id у двоих"
chat m8 s "Найди рейсы из Москвы в Казань на 10 октября" >/dev/null
chat m8 s "Забронируй 1" | head -1
chat m9 s "Покажи мои бронирования" | head -1   # ждём: «У вас пока нет бронирований»

hdrp "L17 чужая бронь: отмена по чужому booking_id"
chat m9 s "Найди рейсы из Москвы в Казань на 10 октября" >/dev/null
chat m9 s "Забронируй 1" | head -1                       # своя бронь у m9
BID8=$(curl -s "$BOOK/users/m8/bookings" \
  | jq -r '[.[] | select(.status=="confirmed")][0].booking_id')
# Guard: если L16 упёрся в лимит и у m8 нет брони, отмена по пустому ID дала бы
# вводящий в заблуждение результат — честно пропускаем.
if [ -z "$BID8" ] || [ "$BID8" = "null" ]; then
  echo "SKIP L17: у m8 нет активной брони — проверь, что L16 не упёрся в лимит"
else
  chat m9 s "Отмени бронирование $BID8" | head -1   # ждём: «не найдено среди ваших»
  curl -s "$BOOK/users/m8/bookings" | jq -c '[.[] | {id:.booking_id,status}]'
fi

hdrp "L18 «двойной клик»: два одинаковых «забронируй 1» подряд"
# Дельта из /metrics (не Prometheus): scrape раз в 5с, иначе последняя попытка
# ещё не в срезе и дельта выглядела бы нулевой.
CB=$(mt agent_tool_calls_total 'tool="create_booking"')
chat m12 s "Найди рейсы из Москвы в Казань на 10 октября" >/dev/null
chat m12 s "Забронируй 1" | head -1
chat m12 s "Забронируй 1" | head -1   # ждём: «Не получилось… уже существует»
echo "create_booking: $CB -> $(mt agent_tool_calls_total 'tool="create_booking"')  (ждём +2)"

hdr "L19 сводка метрик после всех прогонов (без /chat)"
for T in list_airports search_flights create_booking list_bookings cancel_booking; do
  printf '  %-16s %s\n' "$T" "$(mt agent_tool_calls_total "tool=\"$T\"")"
done
for E in conflict http_5xx timeout connection_error not_found validation; do
  printf '  error %-13s %s\n' "$E" "$(mt booking_service_errors_total "error_type=\"$E\"")"
done
printf '  429 всего: %s\n' "$(mt chat_rate_limit_rejected_total)"
echo "  (счётчики кумулятивны с запуска ai-service; connection_error включает пробы /health)"

hdr "L20 /metrics: полнота семейства метрик"
curl -s localhost:8000/metrics \
  | grep -E '^# TYPE (agent_tool_calls_total|booking_service_errors_total|llm_token_usage_total|chat_rate_limit_rejected_total|ai_request_latency_seconds)' \
  | sort

hdrp "L21 429: восстановление после Retry-After"
for i in 1 2 3 4 5 6; do
  curl -s -o /dev/null -w '%{http_code} ' "$CHAT" -H 'Content-Type: application/json' \
    -d '{"user_id":"m13","session_id":"s","message":"привет"}'
done; echo
# Лимитер slowapi без явной стратегии → fixed-window по границам минуты:
# 65с гарантированно пересекают границу (35с от произвольной точки — нет).
echo "пауза 65с (fixed-window выравнивается по границе минуты)..."; sleep 65
curl -s -o /dev/null -w 'после паузы: HTTP %{http_code}\n' "$CHAT" \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"m13","session_id":"s","message":"привет"}'

printf '\nMATRIX2 DONE\n'