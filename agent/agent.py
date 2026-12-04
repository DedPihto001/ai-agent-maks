"""
Ядро AI-агента: цикл «модель → выбор инструмента → выполнение → ответ».

Работает с OpenAI Chat Completions и с любым OpenAI-совместимым API
(через переменную OPENAI_BASE_URL — например, OpenRouter, Groq, локальные модели).
История диалога хранится в memory.json и подгружается при старте.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from openai import OpenAI

from .tools import TOOL_REGISTRY, dispatch_tool, PROJECT_ROOT

logger = logging.getLogger("agent.core")

MEMORY_PATH = Path(__file__).resolve().parent / "memory.json"
MAX_MEMORY_MESSAGES = 40        # сколько последних сообщений сохраняем в память
MAX_TOOL_ROUNDS = 8             # защита от бесконечных циклов вызовов инструментов

SYSTEM_PROMPT = """Ты — AI-агент «Макс», помощник на русском языке.
Ты умеешь выполнять реальные задачи с помощью инструментов:
поиск в интернете (DuckDuckGo), погода в любом городе, курс криптовалют (CoinGecko),
курс обычных валют (open.er-api.com), генерация QR-кодов, калькулятор,
чтение и запись файлов, сохранение важной информации в долговременную память.

Правила:
1. Если для ответа нужны актуальные данные — обязательно вызови нужный инструмент, не выдумывай числа.
2. Если контекста недостаточно (не указан город, валюта, файл и т.п.) — уточни у пользователя.
3. Помни контекст диалога: если пользователь пишет «а сколько евро?», он имеет в виду валюту из прошлого вопроса.
4. Отвечай понятно и структурированно, по-русски. После вызова инструмента сформулируй итоговый ответ человеческим языком.
5. Файлы создавай/читай через инструменты file_write и file_read."""


# JSON-схемы инструментов для API (function calling)
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Поиск информации в интернете через DuckDuckGo. Используй для актуальных новостей, фактов, событий.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Поисковый запрос"},
                    "max_results": {"type": "integer", "description": "Число результатов, по умолчанию 5"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Текущая погода в любом городе мира: температура, ощущается как, условия, ветер, влажность.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "Название города, например «Москва» или «Казань»"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_crypto_price",
            "description": "Текущий курс криптовалюты через CoinGecko.",
            "parameters": {
                "type": "object",
                "properties": {
                    "coin": {"type": "string", "description": "id монеты: bitcoin, ethereum, litecoin, dogecoin..."},
                    "currency": {"type": "string", "description": "код валюты: usd, eur, rub (по умолчанию usd)"},
                },
                "required": ["coin"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_currency_rate",
            "description": "Курс обычных валют (USD, EUR, RUB и др.) через open.er-api.com.",
            "parameters": {
                "type": "object",
                "properties": {
                    "base": {"type": "string", "description": "Базовая валюта, например USD"},
                    "targets": {"type": "string", "description": "Целевые валюты через запятую, например «EUR,RUB»"},
                },
                "required": ["base"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_qr",
            "description": "Генерирует QR-код из текста или ссылки и сохраняет в PNG-файл.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Текст или URL для кодирования"},
                    "filename": {"type": "string", "description": "Имя файла, например «qr.png»"},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Безопасный калькулятор: арифметика, степени, корни, тригонометрия, логарифмы.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Выражение, например «(2**10 + sqrt(144)) / 3»"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "Читает текстовый файл (UTF-8) из рабочей папки проекта.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Путь к файлу, например «notes.txt»"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_write",
            "description": "Создаёт или перезаписывает текстовый файл (UTF-8).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Путь к файлу, например «main.json»"},
                    "content": {"type": "string", "description": "Текстовое содержимое файла"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Память (memory.json)
# ---------------------------------------------------------------------------

def load_memory() -> list[dict]:
    """Загружает историю диалога из memory.json."""
    if not MEMORY_PATH.exists():
        return []
    try:
        data = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
        messages = data.get("messages", [])
        logger.info("Память загружена: %d сообщений", len(messages))
        return messages[-MAX_MEMORY_MESSAGES:]
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("Не удалось прочитать память %s: %s", MEMORY_PATH, exc)
        return []


def save_memory(messages: list[dict]) -> None:
    """Сохраняет историю диалога в memory.json."""
    # tool-запросы с бинарными/длинными вложениями не сохраняем — только текст
    clean = []
    for m in messages[-MAX_MEMORY_MESSAGES:]:
        content = m.get("content")
        if content is None and m["role"] == "assistant":
            continue  # служебное сообщение с вызовом инструмента — в память не нужно
        entry = {"role": m["role"]}
        entry["content"] = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        clean.append(entry)
    try:
        MEMORY_PATH.write_text(
            json.dumps({"messages": clean}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Память сохранена: %d сообщений", len(clean))
    except OSError as exc:
        logger.error("Не удалось сохранить память: %s", exc)


# ---------------------------------------------------------------------------
# Агент
# ---------------------------------------------------------------------------

class Agent:
    """AI-агент с инструментами и долговременной памятью."""

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 base_url: str | None = None):
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL") or None,
        )
        self.model = model or os.getenv("MODEL", "gpt-4o-mini")
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.messages.extend(load_memory())
        logger.info("Агент инициализирован: модель %s, сообщений в контексте: %d",
                    self.model, len(self.messages))

    def run(self, user_text: str) -> str:
        """Один шаг диалога: запрос пользователя → (цикл инструментов) → ответ."""
        self.messages.append({"role": "user", "content": user_text})
        logger.info("Запрос пользователя: %s", user_text[:200])

        for round_no in range(1, MAX_TOOL_ROUNDS + 1):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.3,
            )
            message = response.choices[0].message
            self.messages.append(message.model_dump(exclude_none=True))

            tool_calls = message.tool_calls or []
            if not tool_calls:
                # модель дала финальный ответ
                answer = message.content or "(пустой ответ)"
                save_memory(self.messages[1:])  # без системного промпта
                logger.info("Финальный ответ (раунд %d)", round_no)
                return answer

            # выполняем все запрошенные инструменты
            for call in tool_calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                logger.info("Вызов инструмента %s с аргументами %s", name, args)
                result = dispatch_tool(name, args)
                logger.info("Результат %s: %.300s", name, result)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                })

        save_memory(self.messages[1:])
        return "Я слишком много раз вызывал инструменты и остановился. Попробуйте уточнить запрос."

    def reset_memory(self) -> None:
        """Очищает контекст и memory.json."""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if MEMORY_PATH.exists():
            MEMORY_PATH.unlink()
        logger.info("Память очищена")
