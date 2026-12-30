#!/usr/bin/env bash
# Live-матрица проверок ревьюера (демо-режим LLM_FAKE_ENABLED=1).
# Запуск: bash scripts/review_matrix.sh 2>&1 | tee /tmp/matrix.log
# Скрипт сам переходит в корень решения (ai-assistant) — можно звать откуда угодно.
# Лимит /chat 5/мин на IP → паузы 70с между группами (~10 минут на прогон).
# Ожидания в заголовках — ПОСЛЕ фиксов R6; что было до фикса — в комментариях.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

CHAT=localhost:8000/chat
BOOK=localhost:8671
PROM=localhost:9090/api/v1/query
QR=localhost:9090/api/v1/query_range

# --- метрики из первоисточника: /metrics, без lag scrape и без *_created ---
mt() { # mt METRIC [LABEL_FRAGMENT] — сумма значений серии
  local metric="$1" labels="${2:-}"
  curl -s localhost:8000/metrics | awk -v m="$metric" -v l="$labels" '
    /^#/ { next }
    {
      name = $1; sub(/\{.*/, "", name)
      if (name != m) next                    # отсекает *_created и соседние семейства
      if (l != "" && index($1, l) == 0) next
      s += $2
    }
    END { printf "%.0f\n", s + 0 }'
}
q() { curl -s "$PROM" --data-urlencode "query=$1" | jq -r '.data.result[0].value[1] // "0"'; }
chat() { # chat USER SESSION MESSAGE — код ответа + ответ агента
  local raw code body
  raw=$(curl -s -w $'\n%{http_code}' "$CHAT" -H 'Content-Type: application/json' \
    -d "{\"user_id\":\"$1\",\"session_id\":\"$2\",\"message\":\"$3\"}")
  code=${raw##*$'\n'}; body=${raw%$'\n'*}
  if [ -z "$body" ]; then printf '[HTTP %s] (пустое тело)\n' "$code"; return; fi
  printf '%s' "$body" \
    | jq -r --arg c "$code" '"[HTTP \($c)] " + (.answer // tostring)' 2>/dev/null \
    || printf '[HTTP %s] %s\n' "$code" "$body"
}
hdr() { sleep 70; printf '\n===== %s =====\n' "$1"; }

printf '===== L0 предусловия =====\n'
curl -s -o /dev/null -w '/health: HTTP %{http_code}\n' localhost:8000/health
docker compose ps --format '{{.Name}}: {{.Status}}'

# ---------------------------------------------------------------- L1
hdr "L1 смена направления: ждём AER, 11.10 (до фикса бронировался KZN)"
chat m1 s "Найди рейсы из SVO в KZN на 10 октября" >/dev/null
chat m1 s "Забронируй самый дешёвый рейс из SVO в Сочи на 11 октября" | head -2

# ---------------------------------------------------------------- L2
hdr "L2 зеркало: смена отправления — ждём LED (до фикса оставался SVO)"
chat m2 s "Найди рейсы из SVO в KZN на 10 октября" >/dev/null
chat m2 s "Забронируй самый дешёвый рейс из Санкт-Петербурга в Казань на 11 октября" | head -2

# ---------------------------------------------------------------- L3
hdr "L3 только с пересадкой: ждём пометки прямых + отказ, bookings=[]"
chat m3 s "Найди рейсы из SVO в AER на 11 октября только с пересадкой" | head -6
chat m3 s "Забронируй самый дешёвый с пересадкой" | head -3
curl -s "$BOOK/users/m3/bookings" | jq -c '[.[] | {id: .booking_id, flight: .flight_id}]'
# до фикса: [{"id":"booking-00X","flight":"U6-1722"}] — молчаливая бронь прямого

# ------------------------------------------------------- L5 + L8 (часть 1)
hdr "L5 ноль + L8 дубль брони: ждём «от 1 до N», успех, доменный отказ"
CB=$(mt agent_tool_calls_total 'tool="create_booking"')
CF=$(mt booking_service_errors_total 'error_type="conflict"')
chat m4 s "Найди рейсы из Москвы в Казань на 10 октября" >/dev/null
chat m4 s "Забронируй 0" | head -1        # до фикса: общее «Какой рейс забронировать?»
chat m4 s "Забронируй 1" | head -1        # успех
chat m4 s "Забронируй 1" | head -1        # дубль → «Не получилось…», HTTP 200

# ------------------------------------------------------- L8 (часть 2)
hdr "L8 отмена и повторная бронь: место вернулось → успех"
BID=$(curl -s "$BOOK/users/m4/bookings" \
  | jq -r '[.[] | select(.status=="confirmed")][0].booking_id')
if [ -z "$BID" ] || [ "$BID" = "null" ]; then
  echo "SKIP L8: у m4 нет активной брони — проверь, что группа не упёрлась в лимит"
else
  chat m4 s "Отмени бронирование $BID" | head -1
  chat m4 s "Забронируй 1" | head -1
fi
echo "create_booking: $CB -> $(mt agent_tool_calls_total 'tool="create_booking"')  (ждём +3)"
echo "conflict:       $CF -> $(mt booking_service_errors_total 'error_type="conflict"')  (ждём +1)"

# ------------------------------------------------------- L6 (часть 1)
hdr "L6 нумерация: 3 брони → отмена первой по ID"
chat m5 s "Найди рейсы из Москвы в Казань на 10 октября" >/dev/null
chat m5 s "Забронируй 1" | head -1
chat m5 s "Забронируй 2" | head -1
chat m5 s "Забронируй 3" | head -1
B1=$(curl -s "$BOOK/users/m5/bookings" | jq -r '.[0].booking_id')
chat m5 s "Отмени бронирование $B1" | head -1

# ------------------------------------------------------- L6 (часть 2)
hdr "L6 список → «отмени 2» → повтор «отмени 2» (позиции не переезжают)"
chat m5 s "Покажи мои бронирования"
chat m5 s "Отмени бронирование 2" | head -1   # вторая отображённая
chat m5 s "Отмени бронирование 2" | head -1   # «Бронирование 2 (…) уже отменено»

# ---------------------------------------------------------------- L9
hdr "L9 недоступность booking: HTTP 502, растут ОБА счётчика (connection_error)"
TB=$(mt agent_tool_calls_total 'tool="list_bookings"')
EB=$(mt booking_service_errors_total)
docker compose stop booking-service >/dev/null
curl -s -o /dev/null -w 'HTTP %{http_code}\n' "$CHAT" -H 'Content-Type: application/json' \
  -d '{"user_id":"m6","session_id":"s","message":"Покажи мои бронирования"}'
docker compose start booking-service >/dev/null
s=""
for i in $(seq 1 30); do
  s=$(curl -s -o /dev/null -w '%{http_code}' localhost:8000/health)
  [ "$s" = "200" ] && break; sleep 2
done
echo "health после восстановления: $s"
echo "list_bookings: $TB -> $(mt agent_tool_calls_total 'tool="list_bookings"')  (ждём +1)"
echo "errors total:  $EB -> $(mt booking_service_errors_total)  (ждём >= +1: /health тоже пробует booking)"
for E in conflict timeout connection_error http_5xx not_found validation; do
  printf '  %-17s %s\n' "$E" "$(mt booking_service_errors_total "error_type=\"$E\"")"
done

# ---------------------------------------------------------------- L10
hdr "L10 лимит: 5×200 → 429, Retry-After: 30"
R0=$(mt chat_rate_limit_rejected_total)
for i in 1 2 3 4 5 6; do
  curl -s -o /dev/null -w '%{http_code} ' "$CHAT" -H 'Content-Type: application/json' \
    -d '{"user_id":"m7","session_id":"s","message":"привет"}'
done; echo
curl -s -D - -o /dev/null "$CHAT" -H 'Content-Type: application/json' \
  -d '{"user_id":"m7","session_id":"s","message":"привет"}' | grep -i 'HTTP/\|retry-after'
echo "429 счётчик: $R0 -> $(mt chat_rate_limit_rejected_total)  (ждём +2)"

# ---------------------------------------------------------------- L12/L14
hdr "L12/L14 Grafana: конфиг + суммы рядов + точный итог"
GU=$(docker compose exec -T grafana printenv GF_SECURITY_ADMIN_USER 2>/dev/null | tr -d '\r')
GP=$(docker compose exec -T grafana printenv GF_SECURITY_ADMIN_PASSWORD 2>/dev/null | tr -d '\r')
GRAFANA="${GU:-admin}:${GP:-admin}"
code=$(curl -s -o /tmp/gf_ds.json -w '%{http_code}' -u "$GRAFANA" localhost:3000/api/datasources)
if [ "$code" != "200" ] && [ -n "${GP:-}" ]; then
  echo "Grafana API HTTP $code — пароль в томе отличается от env, сбрасываю"
  docker compose exec -T grafana grafana cli admin reset-admin-password "$GP" >/dev/null 2>&1
  code=$(curl -s -o /tmp/gf_ds.json -w '%{http_code}' -u "$GRAFANA" localhost:3000/api/datasources)
fi
echo "Grafana API: HTTP $code"
if [ "$code" = "200" ]; then
  jq -c '.[] | {name, timeInterval: .jsonData.timeInterval}' /tmp/gf_ds.json   # ждём "5s"
  curl -s -u "$GRAFANA" localhost:3000/api/dashboards/uid/ai-flight-assistant > /tmp/gf_dash.json
  python3 - <<'PY'
import json
d = json.load(open("/tmp/gf_dash.json", encoding="utf-8"))["dashboard"]
for p in d["panels"]:
    calcs = p.get("options", {}).get("legend", {}).get("calcs")   # у stat-панелей легенды нет
    print(p["id"], p["type"], "| interval:", p.get("interval"), "| calcs:", calcs)
rng = [t["expr"] for p in d["panels"] for t in p.get("targets", []) if "$__range" in t.get("expr", "")]
print("панелей:", len(d["panels"]), "(ждём 8) | range-панели:", len(rng), "(ждём 3)")
PY
else
  echo "пропускаю проверку конфига: нет доступа к API"
fi

# Prometheus НЕ знает $__rate_interval (это переменная Grafana) — подставляем
# окно сами: шаг + scrape(5s), как $__rate_interval при шаге >= 15s.
END=$(date +%s); START=$((END-1800))
for STEP in 15 60 300; do
  W=$((STEP+5))
  curl -s "$QR" \
    --data-urlencode "query=sum(increase(chat_rate_limit_rejected_total[${W}s]))" \
    --data-urlencode "start=$START" --data-urlencode "end=$END" \
    --data-urlencode "step=$STEP" \
    | jq -c --arg s "$STEP" --arg w "$W" \
      '{step:$s, window:$w, sum:([.data.result[0].values[]?[1] | tonumber] | add // 0)}'
done
echo "сумма ряда — оценка (перекрытие окон); эталон ниже:"
curl -s "$PROM" --data-urlencode 'query=increase(chat_rate_limit_rejected_total[30m])' \
  | jq -c '.data.result[].value'
echo "429 всего с запуска (сверка с /metrics): $(mt chat_rate_limit_rejected_total)"

printf '\nMATRIX DONE — сверь ответы с ожиданиями в заголовках\n'