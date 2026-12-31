"""Консольный ассистент ProxyAPI с двумя режимами и сохранением истории."""

from __future__ import annotations

import logging
import sys
import threading
import time

from agent import AgentError, ChatAgent, Reply
from config import (
    MODE_LABELS,
    MODES,
    ROOT_DIR,
    Settings,
    load_settings,
)
from history import DialogHistory

EXIT_COMMANDS = {"выход", "exit", "quit", "/exit", "/quit", "/q"}
HELP_TEXT = """\
При старте программа спрашивает модель: 1 — простая (ChatGPT), 2 — думающая (Claude Sonnet).
Команды:
  /help                 — эта справка
  /mode                 — показать текущий режим
  /mode normal          — обычная модель (OpenAI-совместимый Chat Completions)
  /mode thinking        — думающая модель Claude + reasoning
  /mode toggle          — переключить режим
  /reset                — очистить историю диалога
  /history              — показать историю (последние сообщения)
  выход / exit / quit   — завершить работу (история сохраняется)
"""

log = logging.getLogger("assistant")


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    # Служебные логи HTTP-клиента (openai/httpx) в консоль не выводим.
    for noisy in ("openai", "httpx", "httpcore", "httpx2", "httpcore2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def rel(path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


class AssistantApp:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.history = DialogHistory(settings.session_file, mode=settings.default_mode)
        self.agent: ChatAgent | None = None
        self.mode = settings.default_mode

    # ------------------------------------------------------------------ #
    #  Запуск
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        log.info("=== Консольный ассистент ProxyAPI ===")
        log.info("API: %s", self.settings.base_url)
        log.info("Ключ: %s", self.settings.masked_key if self.settings.api_key else "НЕ ЗАДАН")
        log.info("Модель normal:   %s", self.settings.normal_model)
        log.info(
            "Модель thinking: %s (reasoning_effort=%s)",
            self.settings.thinking_model,
            self.settings.reasoning_effort or "по умолчанию",
        )
        log.info(
            "Таймауты: подключение %.0f с, ответ %.0f с; повторов: %d",
            self.settings.connect_timeout,
            self.settings.timeout,
            self.settings.max_retries,
        )
        log.info("Файл истории: %s", rel(self.settings.session_file))

        if not self.settings.api_key:
            log.error(
                "Не найден OPENAI_API_KEY. Добавьте его в .env "
                "(OPENAI_API_KEY=sk-...) или в переменные окружения."
            )
            raise SystemExit(1)

        self.agent = ChatAgent(self.settings)

        loaded = self.history.load()
        if loaded:
            self.mode = self.history.mode
            log.info(
                "История загружена: %d сообщений (%d реплик пользователя), режим из сессии: %s",
                loaded,
                self.history.turns,
                self.mode,
            )
        else:
            log.info("История пуста — начинаем новый диалог.")
        log.info("Текущий режим: %s — %s", self.mode, MODE_LABELS[self.mode])
        self.choose_mode_on_start()
        print("Напишите сообщение. /help — команды, «выход» — завершить.", flush=True)

    def choose_mode_on_start(self) -> None:
        """Спрашивает у пользователя модель при старте диалога."""
        print("\nКакую модель использовать?", flush=True)
        print(
            f"  1 — простая (ChatGPT: {self.settings.normal_model})\n"
            f"  2 — думающая (Claude Sonnet: {self.settings.thinking_model})",
            flush=True,
        )
        default_label = "2" if self.mode == "thinking" else "1"
        prompt = f"Введите 1 или 2 [Enter — {default_label}]: "
        while True:
            try:
                raw = input(prompt)
            except (EOFError, KeyboardInterrupt):
                print("\nВыбор по умолчанию — продолжаем.", flush=True)
                return
            choice = raw.strip().lower()
            if not choice:
                chosen = self.mode
                break
            if choice in ("1", "normal", "простая", "обычная", "chatgpt"):
                chosen = "normal"
                break
            if choice in ("2", "thinking", "думающая", "claude", "sonnet"):
                chosen = "thinking"
                break
            print("Не понял выбор. Введите 1 (ChatGPT) или 2 (Claude Sonnet).", flush=True)
        self.mode = chosen
        self.history.mode = chosen
        self.history.save()
        log.info(
            "Выбрана модель: %s — %s (модель %s)",
            self.mode,
            MODE_LABELS[self.mode],
            self.settings.model_for(self.mode),
        )

    # ------------------------------------------------------------------ #
    #  Основной цикл
    # ------------------------------------------------------------------ #

    def run(self) -> None:
        self.start()
        while True:
            try:
                raw = input(f"\nВы [{self.mode}]: ")
            except (EOFError, KeyboardInterrupt):
                print("\nЗавершение работы.")
                break
            text = raw.strip()
            if not text:
                continue
            lowered = text.lower()
            if lowered in EXIT_COMMANDS:
                print("Диалог завершён. История сохранена.")
                break
            if text.startswith("/") or lowered in ("режим",):
                self.handle_command(text)
                continue
            self.handle_message(text)

        self.history.save()

    # ------------------------------------------------------------------ #
    #  Команды
    # ------------------------------------------------------------------ #

    def handle_command(self, text: str) -> None:
        parts = text.split()
        command = parts[0].lower().lstrip("/")
        arg = parts[1].lower() if len(parts) > 1 else ""

        if command in ("help", "?", "помощь"):
            print(HELP_TEXT)
        elif command in ("mode", "режим"):
            self.switch_mode(arg)
        elif command in ("reset", "clear", "сброс"):
            self.history.reset()
            self.history.save()
            log.info("История диалога очищена.")
            print("История диалога очищена.")
        elif command == "history":
            self.print_history()
        else:
            print(f"Неизвестная команда: {text}. Список команд — /help.")

    def switch_mode(self, arg: str) -> None:
        if not arg:
            print(f"Текущий режим: {self.mode} — {MODE_LABELS[self.mode]}")
            print(f"Модель: {self.settings.model_for(self.mode)}")
            return
        if arg == "toggle":
            new_mode = "thinking" if self.mode == "normal" else "normal"
        elif arg in MODES:
            new_mode = arg
        elif arg in ("обычный", "обычная"):
            new_mode = "normal"
        elif arg in ("думающий", "думающая"):
            new_mode = "thinking"
        else:
            print("Неизвестный режим. Доступно: /mode normal, /mode thinking, /mode toggle")
            return
        self.mode = new_mode
        self.history.mode = new_mode
        self.history.save()
        log.info(
            "Режим переключён: %s — %s (модель %s)",
            self.mode,
            MODE_LABELS[self.mode],
            self.settings.model_for(self.mode),
        )

    def print_history(self) -> None:
        if not self.history.messages:
            print("История пуста.")
            return
        print(f"История диалога ({len(self.history.messages)} сообщений):")
        for item in self.history.messages[-20:]:
            who = "Вы" if item["role"] == "user" else "Ассистент"
            content = item["content"].replace("\n", " ")
            if len(content) > 300:
                content = content[:300] + "…"
            print(f"  {who}: {content}")

    # ------------------------------------------------------------------ #
    #  Обработка сообщения
    # ------------------------------------------------------------------ #

    def handle_message(self, text: str) -> None:
        assert self.agent is not None
        self.history.add_user(text)
        messages = self.history.build_messages(self.settings.system_prompt)

        stop_spinner = self._start_spinner()
        stream_state = {"reasoning": False, "answer": False}

        def stop_spin() -> None:
            nonlocal stop_spinner
            if stop_spinner is not None:
                self._stop_spinner(stop_spinner)
                stop_spinner = None

        def on_reasoning(chunk: str) -> None:
            stop_spin()
            if not stream_state["reasoning"]:
                print("\nРазмышления: ", end="", flush=True)
                stream_state["reasoning"] = True
            print(chunk, end="", flush=True)

        def on_answer(chunk: str) -> None:
            stop_spin()
            if not stream_state["answer"]:
                chunk = chunk.lstrip()
                if not chunk:
                    return
                print("\n\nАссистент [thinking]: ", end="", flush=True)
                stream_state["answer"] = True
            print(chunk, end="", flush=True)

        try:
            if self.mode == "thinking":
                reply = self.agent.ask(
                    messages,
                    self.mode,
                    on_reasoning=on_reasoning,
                    on_answer=on_answer,
                )
            else:
                reply = self.agent.ask(messages, self.mode)
        except AgentError as exc:
            stop_spin()
            # Откатываем реплику, чтобы контекст остался согласованным.
            self.history.pop_last_user()
            if stream_state["reasoning"] or stream_state["answer"]:
                print()
            print(f"Ошибка: {exc}")
            return
        except KeyboardInterrupt:
            stop_spin()
            self.history.pop_last_user()
            print("\nЗапрос отменён.")
            return
        stop_spin()

        self.history.add_assistant(reply.text)
        self.history.save()
        if self.mode == "thinking" and (stream_state["reasoning"] or stream_state["answer"]):
            print()
            if not stream_state["reasoning"] and not stream_state["answer"]:
                self.print_reply(reply)
        else:
            self.print_reply(reply)

    # ------------------------------------------------------------------ #
    #  Индикатор ожидания (одна обновляемая строка, стирается перед выводом)
    # ------------------------------------------------------------------ #

    def _start_spinner(self) -> threading.Event | None:
        if not sys.stdout.isatty():
            return None
        stop = threading.Event()
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        started = time.perf_counter()
        text = "Ожидаю ответ модели…"

        def spin() -> None:
            index = 0
            while not stop.is_set():
                elapsed = time.perf_counter() - started
                line = f"{frames[index % len(frames)]} {text} {elapsed:.0f} с (Ctrl+C — отменить)"
                sys.stdout.write("\r" + line + " " * 8)
                sys.stdout.flush()
                index += 1
                stop.wait(0.2)

        thread = threading.Thread(target=spin, daemon=True)
        thread.start()
        return stop

    def _stop_spinner(self, stop: threading.Event | None) -> None:
        if stop is None:
            return
        stop.set()
        # Даём потоку завершить последнюю отрисовку и стираем строку.
        time.sleep(0.05)
        sys.stdout.write("\r" + " " * 90 + "\r")
        sys.stdout.flush()

    def print_reply(self, reply: Reply) -> None:
        if reply.mode == "thinking":
            if reply.reasoning_text:
                print(f"\nРазмышления: {reply.reasoning_text}")
            print(f"\nАссистент [{reply.mode}]: {reply.text}")
        else:
            print(f"\nАссистент: {reply.text}")


def main() -> None:
    setup_logging()
    settings = load_settings()
    app = AssistantApp(settings)
    try:
        app.run()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception("Критическая ошибка: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
