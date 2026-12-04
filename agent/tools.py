"""
Инструменты (tools) AI-агента.

Каждая функция — это отдельный инструмент, который модель может вызвать
через function calling. Все функции возвращают строку: либо результат,
либо понятное сообщение об ошибке — так модель сможет его обработать.
"""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path

import requests

logger = logging.getLogger("agent.tools")

# Корень проекта — чтобы файлы и память лежали рядом с кодом,
# а не в случайной текущей директории оболочки.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = PROJECT_ROOT / "workdir"
WORK_DIR.mkdir(exist_ok=True)

DEFAULT_TIMEOUT = 15  # секунд, защита от зависших запросов (geocode timeout и т.п.)


def _resolve(path: str) -> Path:
    """Преобразует путь в абсолютный внутри рабочей папки проекта."""
    p = Path(path)
    if not p.is_absolute():
        p = WORK_DIR / p
    return p


# ---------------------------------------------------------------------------
# 1. Поиск в интернете (DuckDuckGo)
# ---------------------------------------------------------------------------

def web_search(query: str, max_results: int = 5) -> str:
    """Ищет информацию в интернете через DuckDuckGo."""
    try:
        from ddgs import DDGS  # duckduckgo-search >= 6 переименован в ddgs
    except ImportError:  # старая версия пакета
        from duckduckgo_search import DDGS  # type: ignore

    logger.info("web_search: %s", query)
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as exc:
        logger.error("web_search error: %s", exc)
        return f"Ошибка поиска: {exc}"

    if not results:
        return "По запросу ничего не найдено."

    lines = [f"{i}. {r['title']}\n   {r['href']}\n   {r['body']}"
             for i, r in enumerate(results, 1)]
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Погода (Open-Meteo, без ключа)
# ---------------------------------------------------------------------------

def geocode_city(city: str) -> tuple[float, float, str] | str:
    """Преобразует название города в координаты (широта, долгота, название)."""
    logger.info("geocode_city: %s", city)
    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "ru", "format": "json"},
            timeout=DEFAULT_TIMEOUT,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
        if not results:
            return f"Город «{city}» не найден. Проверьте название."
        place = results[0]
        name = place.get("name", city)
        country = place.get("country", "")
        return place["latitude"], place["longitude"], f"{name}, {country}".strip(", ")
    except requests.RequestException as exc:
        logger.error("geocode_city error: %s", exc)
        return f"Ошибка геокодинга: {exc}"


def get_weather(city: str) -> str:
    """Возвращает текущую погоду для любого города (Open-Meteo)."""
    geo = geocode_city(city)
    if isinstance(geo, str):  # сообщение об ошибке
        return geo
    lat, lon, name = geo
    logger.info("get_weather: %s (%s, %s)", name, lat, lon)
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                           "weather_code,wind_speed_10m,wind_direction_10m",
                "timezone": "auto",
            },
            timeout=DEFAULT_TIMEOUT,
        )
        resp.raise_for_status()
        c = resp.json()["current"]
    except requests.RequestException as exc:
        logger.error("get_weather error: %s", exc)
        return f"Ошибка запроса погоды: {exc}"

    codes = {
        0: "ясно", 1: "преимущественно ясно", 2: "переменная облачность",
        3: "пасмурно", 45: "туман", 48: "изморозь",
        51: "лёгкая морось", 53: "морось", 55: "сильная морось",
        61: "небольшой дождь", 63: "дождь", 65: "сильный дождь",
        71: "небольшой снег", 73: "снег", 75: "сильный снег", 77: "снежные зёрна",
        80: "слабые ливни", 81: "ливни", 82: "сильные ливни",
        85: "снежные ливни", 86: "сильные снежные ливни",
        95: "гроза", 96: "гроза с градом", 99: "гроза с сильным градом",
    }
    desc = codes.get(c["weather_code"], f"код погоды {c['weather_code']}")
    return (
        f"Погода в городе {name} ({c['time']}):\n"
        f"- температура: {c['temperature_2m']} °C (ощущается как {c['apparent_temperature']} °C)\n"
        f"- условия: {desc}\n"
        f"- ветер: {c['wind_speed_10m']} км/ч\n"
        f"- влажность: {c['relative_humidity_2m']} %"
    )


# ---------------------------------------------------------------------------
# 3. Курс криптовалют (CoinGecko, без ключа)
# ---------------------------------------------------------------------------

def get_crypto_price(coin: str, currency: str = "usd") -> str:
    """Возвращает текущий курс криптовалюты (например, bitcoin → usd, rub, eur)."""
    coin = coin.lower().strip()
    currency = currency.lower().strip()
    logger.info("get_crypto_price: %s -> %s", coin, currency)
    try:
        resp = requests.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": coin, "vs_currencies": currency},
            timeout=DEFAULT_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        logger.error("get_crypto_price error: %s", exc)
        return f"Ошибка запроса к CoinGecko: {exc}"

    if coin not in data or currency not in data[coin]:
        return (f"Не удалось найти курс для «{coin}» в валюте «{currency}». "
                f"Проверьте id монеты (например, bitcoin, ethereum, litecoin) "
                f"и код валюты (usd, eur, rub).")
    price = data[coin][currency]
    return f"1 {coin} = {price:,.2f} {currency.upper()}"


# ---------------------------------------------------------------------------
# 4. Курс обычных валют (open.er-api.com, без ключа, включает RUB)
# ---------------------------------------------------------------------------

def get_currency_rate(base: str, targets: str = "USD,EUR,RUB") -> str:
    """
    Возвращает курс обычных валют через API open.er-api.com.
    base — базовая валюта (USD, EUR, RUB...), targets — список через запятую.
    """
    base = base.upper().strip()
    wanted = [t.strip().upper() for t in targets.split(",") if t.strip()]
    logger.info("get_currency_rate: %s -> %s", base, ", ".join(wanted))
    try:
        resp = requests.get(
            f"https://open.er-api.com/v6/latest/{base}",
            timeout=DEFAULT_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        logger.error("get_currency_rate error: %s", exc)
        return f"Ошибка запроса курса валют: {exc}"

    if data.get("result") != "success":
        return (f"Не удалось получить курс {base}. Проверьте код валюты "
                f"(например, USD, EUR, RUB). Ответ API: {data.get('error-type', data)}")

    all_rates = data.get("rates", {})
    unknown = [c for c in wanted if c not in all_rates]
    if unknown:
        return f"Неизвестные коды валют: {', '.join(unknown)}. Доступны, например: USD, EUR, RUB, CNY, GBP."

    date = data.get("time_last_update_utc", "")
    lines = [f"Курс на {date} за 1 {base}:"]
    lines += [f"- 1 {base} = {all_rates[cur]:,.4g} {cur}" for cur in wanted]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Генерация QR-кодов
# ---------------------------------------------------------------------------

def generate_qr(text: str, filename: str = "qr.png") -> str:
    """Генерирует QR-код для текста или ссылки и сохраняет его в PNG-файл."""
    import qrcode

    if not filename.lower().endswith(".png"):
        filename += ".png"
    path = _resolve(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("generate_qr: %s -> %s", text[:50], path)

    try:
        img = qrcode.make(text)
        img.save(path)
    except Exception as exc:
        logger.error("generate_qr error: %s", exc)
        return f"Ошибка генерации QR-кода: {exc}"

    return f"QR-код для «{text[:100]}» сохранён в файл: {path}"


# ---------------------------------------------------------------------------
# 6. Калькулятор сложных вычислений (безопасный eval через AST)
# ---------------------------------------------------------------------------

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Num, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Load, ast.Call, ast.Name,
)
_ALLOWED_NAMES = {"sqrt", "sin", "cos", "tan", "log", "log2", "log10", "exp", "pi", "e", "abs", "round", "**"}


def calculator(expression: str) -> str:
    """
    Безопасно вычисляет математическое выражение.
    Поддерживает + - * / // % ** скобки, а также sqrt, sin, cos, tan,
    log, log2, log10, exp, abs, round, константы pi и e (угол в радианах).
    """
    import math

    funcs = {name: getattr(math, name) for name in
             ("sqrt", "sin", "cos", "tan", "log", "log2", "log10", "exp")}
    funcs.update({"abs": abs, "round": round})
    env = {**funcs, "pi": math.pi, "e": math.e}

    try:
        tree = ast.parse(expression, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_NODES):
                return f"В выражении запрещённая конструкция: {type(node).__name__}"
            if isinstance(node, ast.Name) and node.id not in env:
                return f"Неизвестное имя: {node.id}"
            if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
                return "Разрешены только вызовы простых математических функций."
        result = eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, env)  # noqa: S307 - AST проверен выше
    except Exception as exc:
        return f"Не удалось вычислить выражение: {exc}"

    return f"{expression} = {result}"


# ---------------------------------------------------------------------------
# 7. Работа с файлами
# ---------------------------------------------------------------------------

def file_read(path: str) -> str:
    """Читает текстовый файл (UTF-8) и возвращает его содержимое."""
    p = _resolve(path)
    logger.info("file_read: %s", p)
    if not p.exists():
        return f"Файл не найден: {p}"
    if not p.is_file():
        return f"Это не файл, а папка: {p}"
    try:
        return p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"Файл {p} не является текстовым (UTF-8)."
    except OSError as exc:
        return f"Ошибка чтения файла: {exc}"


def file_write(path: str, content: str) -> str:
    """Создаёт или перезаписывает текстовый файл (UTF-8)."""
    p = _resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    logger.info("file_write: %s (%d символов)", p, len(content))
    try:
        p.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"Ошибка записи файла: {exc}"
    return f"Файл успешно сохранён: {p} ({len(content)} символов)."


# ---------------------------------------------------------------------------
# Реестр инструментов: имя Python-функции → (ссылка, описание для модели)
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, tuple] = {
    "web_search": (web_search,
                   "Поиск информации в интернете через DuckDuckGo"),
    "get_weather": (get_weather,
                    "Текущая погода в любом городе мира"),
    "get_crypto_price": (get_crypto_price,
                         "Курс криптовалют (CoinGecko): coin (bitcoin, ethereum, litecoin...) и валюта (usd, eur, rub)"),
    "get_currency_rate": (get_currency_rate,
                          "Курс обычных валют (open.er-api.com): базовая валюта и список целевых через запятую"),
    "generate_qr": (generate_qr,
                    "Генерация QR-кода из текста или ссылки в PNG-файл"),
    "calculator": (calculator,
                   "Безопасный калькулятор сложных вычислений: + - * / ** %, скобки, sqrt, sin, cos, log, pi, e"),
    "file_read": (file_read,
                  "Чтение текстового файла"),
    "file_write": (file_write,
                   "Создание или перезапись текстового файла"),
}


def dispatch_tool(name: str, arguments: dict) -> str:
    """Вызывает инструмент по имени с JSON-аргументами и возвращает строку-результат."""
    if name not in TOOL_REGISTRY:
        return f"Неизвестный инструмент: {name}"
    func, _ = TOOL_REGISTRY[name]
    try:
        return str(func(**arguments))
    except TypeError as exc:
        return f"Неверные аргументы для инструмента {name}: {exc}"
    except Exception as exc:  # любая непредвиденная ошибка инструмента
        logger.exception("tool %s failed", name)
        return f"Ошибка выполнения инструмента {name}: {exc}"
