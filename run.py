"""
CLI-интерфейс агента.

Запуск:
    python run.py            # интерактивный чат
    python run.py "запрос"   # одиночный запрос (удобно для тестов)
"""

import logging
import sys

from colorama import Fore, Style, init
from dotenv import load_dotenv

load_dotenv()  # подхватывает OPENAI_API_KEY и другие настройки из .env

from agent.agent import Agent  # noqa: E402

init(autoreset=True)


def setup_logging() -> None:
    """Логирование всех шагов: в консоль и в файл agent.log."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.FileHandler("agent.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def chat_loop(agent: Agent) -> None:
    print(Fore.GREEN + "AI-агент «Макс» готов. Команды: /exit — выход, /reset — очистить память.")
    print(Fore.GREEN + "Спросите, например: «Какая погода в Казани?» или «Сколько стоит bitcoin в рублях?»\n")
    while True:
        try:
            user = input(Fore.CYAN + "Вы: " + Style.RESET_ALL).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nДо свидания!")
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            agent.reset_memory()
            print(Fore.YELLOW + "Память очищена.")
            continue
        try:
            answer = agent.run(user)
        except Exception as exc:  # ошибки API не должны ронять чат
            logging.getLogger("agent.cli").exception("Ошибка выполнения запроса")
            print(Fore.RED + f"Ошибка: {exc}\n")
            continue
        print(Fore.GREEN + f"Агент: {answer}\n")


def main() -> None:
    setup_logging()
    agent = Agent()
    if len(sys.argv) > 1:  # одиночный запрос: python run.py "текст"
        print(agent.run(" ".join(sys.argv[1:])))
    else:
        chat_loop(agent)


if __name__ == "__main__":
    main()
