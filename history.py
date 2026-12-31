"""Хранение истории диалога между запусками.

История лежит в JSON-файле (по умолчанию sessions/dialog.json) и
сохраняется после каждого успешного обмена репликами.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

HISTORY_VERSION = 1
ALLOWED_ROLES = ("user", "assistant")


class DialogHistory:
    """Список сообщений user/assistant с загрузкой и атомарным сохранением."""

    def __init__(self, path: Path, mode: str = "normal") -> None:
        self.path = path
        self.mode = mode
        self.messages: list[dict[str, str]] = []

    # ------------------------------------------------------------------ #
    #  Загрузка / сохранение
    # ------------------------------------------------------------------ #

    def load(self) -> int:
        """Загружает историю из файла. Возвращает число сообщений."""
        self.messages = []
        if not self.path.is_file():
            log.info("Файл истории ещё не создан: %s", self.path)
            return 0
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("Не удалось прочитать историю %s: %s", self.path, exc)
            return 0
        if not isinstance(data, dict):
            log.warning("Файл истории %s имеет неверный формат — начинаем с чистого листа.", self.path)
            return 0
        loaded = []
        for item in data.get("messages") or []:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in ALLOWED_ROLES and isinstance(content, str) and content:
                loaded.append({"role": role, "content": content})
        saved_mode = data.get("mode")
        if saved_mode in ("normal", "thinking"):
            self.mode = saved_mode
        # История должна заканчиваться ответом ассистента — иначе отбрасываем
        # «висящую» реплику пользователя от прерванного запуска.
        while loaded and loaded[-1]["role"] != "assistant":
            loaded.pop()
        self.messages = loaded
        return len(self.messages)

    def save(self) -> None:
        """Атомарно сохраняет историю на диск."""
        payload = {
            "version": HISTORY_VERSION,
            "mode": self.mode,
            "messages": self.messages,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp, self.path)
        except OSError as exc:
            log.warning("Не удалось сохранить историю в %s: %s", self.path, exc)

    # ------------------------------------------------------------------ #
    #  Операции с диалогом
    # ------------------------------------------------------------------ #

    def build_messages(self, system_prompt: str) -> list[dict[str, str]]:
        """Полный список сообщений для API: system + вся история."""
        return [{"role": "system", "content": system_prompt}, *self.messages]

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})

    def pop_last_user(self) -> None:
        """Откат последней реплики пользователя (например, при ошибке API)."""
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages.pop()

    def reset(self) -> None:
        self.messages = []

    @property
    def turns(self) -> int:
        return sum(1 for m in self.messages if m["role"] == "user")
