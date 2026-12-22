"""Точка входа для uvicorn: ai_assistant.main:app.

Приложение собирается при импорте; обязательные настройки проверяются
здесь же, поэтому контейнер падает сразу при запуске без переменных
окружения, а не во время первого запроса.
"""

from ai_assistant.app import create_app
from ai_assistant.settings import get_settings

get_settings()  # проверка обязательных настроек при старте

app = create_app()
