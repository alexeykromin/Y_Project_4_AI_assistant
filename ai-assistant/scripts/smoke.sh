#!/usr/bin/env bash
# Живая интеграционная проверка стека. Запуск из корня решения (ai-assistant/).
set -euo pipefail
cd "$(dirname "$0")/.."

fail() { echo "FAIL: $*" >&2; exit 1; }
ok()   { echo "OK: $*"; }

docker image inspect booking-service:latest >/dev/null 2>&1 || \
  fail "нет образа booking-service:latest (cd booking-service && docker build -t booking-service:latest .)"

if [ ! -f .env ]; then
  cp .env.example .env
  sed -i 's/^LLM_API_KEY=.*/LLM_API_KEY=smoke-key/; s/^LLM_MODEL=.*/LLM_MODEL=fake-model/; s/^LLM_FAKE_ENABLED=.*/LLM_FAKE_ENABLED=1/' .env
fi

docker compose up -d --build
for i in $(seq 1 30); do
  curl -sf localhost:8000/health >/dev/null && break
  sleep 2
done
curl -sf localhost:8000/health >/dev/null || fail "ai-service не готов"
ok "стек поднят, /health 200"

# окно rate limit (5/minute на IP) могло быть исчерпано предыдущими запросами
sleep 65

chat() { curl -s -o /tmp/smoke.body -w '%{http_code}' localhost:8000/chat \
  -H 'Content-Type: application/json' -d "$1"; }

# поиск
code=$(chat '{"user_id":"smoke-u","session_id":"smoke-s","message":"Найди рейсы из Москвы в Казань на 10 октября"}')
[ "$code" = 200 ] || fail "search status $code"
grep -q "SU-100\|S7-210\|DP-300" /tmp/smoke.body || fail "search без рейсов"
ok "поиск рейсов"

# бронирование + список + отмена
code=$(chat '{"user_id":"smoke-u","session_id":"smoke-s","message":"Забронируй первый"}')
[ "$code" = 200 ] || fail "book status $code"
grep -q "booking-" /tmp/smoke.body || fail "book без booking_id"
code=$(chat '{"user_id":"smoke-u","session_id":"smoke-s","message":"Покажи мои бронирования"}')
[ "$code" = 200 ] || fail "list status $code"
code=$(chat '{"user_id":"smoke-u","session_id":"smoke-s","message":"Отмени бронирование 1"}')
[ "$code" = 200 ] || fail "cancel status $code"
ok "бронирование/список/отмена"

# 502 при мёртвой зависимости (до проверки лимита: иначе лимит уже исчерпан
# и запрос к мёртвому сервису получит 429 вместо 502)
docker compose stop booking-service >/dev/null
code=$(chat '{"user_id":"smoke-u","session_id":"smoke-s2","message":"Найди рейсы из Москвы в Казань на 10 октября"}')
[ "$code" = 502 ] || fail "ожидали 502, got $code"
docker compose start booking-service >/dev/null
sleep 5
ok "502 при недоступности booking-service"

# 429 до LLM (лимит 5/minute по умолчанию)
for i in $(seq 1 8); do
  code=$(chat '{"user_id":"smoke-u","session_id":"smoke-s","message":"привет"}')
  [ "$code" = 429 ] && break
done
[ "$code" = 429 ] || fail "429 не получен"
curl -s -D /tmp/smoke.headers -o /dev/null localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"user_id":"smoke-u","session_id":"smoke-s","message":"привет"}' || true
grep -qi "retry-after" /tmp/smoke.headers || fail "нет Retry-After"
ok "429 + Retry-After"

# метрики
M=$(curl -s localhost:8000/metrics)
for m in ai_request_latency_seconds_count llm_token_usage_total agent_tool_calls_total booking_service_errors_total chat_rate_limit_rejected_total; do
  echo "$M" | grep -q "^$m" || fail "нет метрики $m"
done
echo "$M" | grep -q 'handler="/metrics"' && fail "/metrics наблюдается"
ok "метрики на месте, /metrics исключён"

# логи: контракт полей
docker compose logs ai-service 2>/dev/null | grep '"event"' | tail -50 > /tmp/smoke.logs
grep -q '"error_category": null' /tmp/smoke.logs || fail "нет успешных логов с null"
grep -q '"error_category": "booking_service"' /tmp/smoke.logs || fail "нет логов booking_service"
grep -Eq '"timestamp": "[0-9-]+T[0-9:]+\.[0-9]{3}Z"' /tmp/smoke.logs || fail "timestamp не по контракту"
grep -q 'Traceback' /tmp/smoke.logs && fail "стек в логах"
ok "логи по контракту"


# Prometheus и Grafana provisioning (с ожиданием первого scrape/скана)
for i in $(seq 1 15); do
  curl -s localhost:9090/api/v1/targets | grep -q '"health":"up"' && break
  sleep 2
done
curl -s localhost:9090/api/v1/targets | grep -q '"health":"up"' || fail "prometheus target не up"
for i in $(seq 1 30); do
  curl -s -u admin:admin 'localhost:3000/api/search?query=AI' | grep -q 'ai-flight-assistant' && break
  sleep 2
done
curl -s -u admin:admin 'localhost:3000/api/search?query=AI' | grep -q 'ai-flight-assistant' || fail "дашборд не provisioned"
ok "prometheus scrape + grafana provisioning"

echo "SMOKE PASS"