"""Конфигурация консольного ассистента.

Все параметры читаются из .env / .env.local (без перезаписи уже заданных
переменных окружения) и имеют разумные значения по умолчанию.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
ENV_FILES = (".env", ".env.local")

DEFAULT_BASE_URL = "https://api.proxyapi.ru/v1"
DEFAULT_NORMAL_MODEL = "openai/gpt-5.4-mini"
DEFAULT_THINKING_MODEL = "anthropic/claude-sonnet-5-6"
DEFAULT_REASONING_EFFORT = "medium"
DEFAULT_TIMEOUT = 120.0
DEFAULT_CONNECT_TIMEOUT = 15.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_SESSION_FILE = "sessions/dialog.json"
DEFAULT_SYSTEM_PROMPT = (
    "Ты дружелюбный ассистент. Отвечай по-русски, кратко и по делу, "
    "опирайся на предыдущие сообщения диалога."
)

MODES = ("normal", "thinking")
MODE_LABELS = {
    "normal": "обычная модель (Chat Completions)",
    "thinking": "думающая модель (Claude + reasoning)",
}


def load_env_files() -> None:
    """Подхватывает KEY=VALUE из локальных env-файлов, не затирая уже заданное."""
    for name in ENV_FILES:
        path = ROOT_DIR / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8-sig")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.removeprefix("export ").strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


def _as_float(value: str | None, default: float) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return result if result > 0 else default


def _as_int(value: str | None, default: int) -> int:
    try:
        result = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return result if result >= 0 else default


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    normal_model: str
    thinking_model: str
    reasoning_effort: str
    system_prompt: str
    timeout: float
    connect_timeout: float
    max_retries: int
    session_file: Path
    default_mode: str

    @property
    def masked_key(self) -> str:
        if len(self.api_key) <= 8:
            return "***"
        return f"{self.api_key[:5]}…{self.api_key[-4:]}"

    def model_for(self, mode: str) -> str:
        return self.thinking_model if mode == "thinking" else self.normal_model


def load_settings() -> Settings:
    """Собирает настройки из окружения (после чтения .env-файлов)."""
    load_env_files()
    default_mode = (os.environ.get("DEFAULT_MODE") or "normal").strip().lower()
    if default_mode not in MODES:
        default_mode = "normal"
    session_raw = os.environ.get("SESSION_FILE") or DEFAULT_SESSION_FILE
    session_path = Path(session_raw)
    if not session_path.is_absolute():
        session_path = ROOT_DIR / session_path
    effort = (os.environ.get("REASONING_EFFORT") or DEFAULT_REASONING_EFFORT).strip().lower()
    return Settings(
        api_key=(os.environ.get("OPENAI_API_KEY") or "").strip(),
        base_url=(os.environ.get("PROXYAPI_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/"),
        normal_model=(os.environ.get("NORMAL_MODEL") or DEFAULT_NORMAL_MODEL).strip(),
        thinking_model=(os.environ.get("THINKING_MODEL") or DEFAULT_THINKING_MODEL).strip(),
        reasoning_effort=effort,
        system_prompt=(os.environ.get("SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT).strip(),
        timeout=_as_float(os.environ.get("REQUEST_TIMEOUT"), DEFAULT_TIMEOUT),
        connect_timeout=_as_float(os.environ.get("CONNECT_TIMEOUT"), DEFAULT_CONNECT_TIMEOUT),
        max_retries=_as_int(os.environ.get("MAX_RETRIES"), DEFAULT_MAX_RETRIES),
        session_file=session_path,
        default_mode=default_mode,
    )
