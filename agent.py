"""Общение с ProxyAPI через OpenAI-совместимый Chat Completions.

Поддерживает два режима:
* normal   — обычная модель (chat.completions без параметров reasoning);
* thinking — думающая модель (по умолчанию anthropic/claude-sonnet-5-6)
             с reasoning_effort и потоковым выводом хода рассуждений.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable

import httpx2
import openai
from openai import OpenAI

from config import Settings

log = logging.getLogger(__name__)

StreamCallback = Callable[[str], None]


class AgentError(RuntimeError):
    """Понятная пользователю ошибка запроса к ProxyAPI."""


@dataclass
class Reply:
    text: str
    model: str
    mode: str
    elapsed_sec: float
    reasoning_text: str = ""
    reasoning_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_rub: float | None = None
    extra: dict = field(default_factory=dict)


def _extract_reasoning(message: object) -> str:
    """Достаёт текст рассуждений, если провайдер его вернул."""
    for attr in ("reasoning", "reasoning_content"):
        value = getattr(message, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    extra = getattr(message, "model_extra", None) or {}
    for key in ("reasoning", "reasoning_content", "thinking"):
        value = extra.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            parts = []
            for block in value:
                if isinstance(block, dict):
                    text = block.get("text") or block.get("thinking") or ""
                    if isinstance(text, str):
                        parts.append(text)
                elif isinstance(block, str):
                    parts.append(block)
            joined = "\n".join(p for p in parts if p.strip()).strip()
            if joined:
                return joined
    return ""


def _extract_int(obj: object, *names: str) -> int:
    for name in names:
        value = getattr(obj, name, None)
        if isinstance(value, int):
            return value
    return 0


class ChatAgent:
    """Клиент ProxyAPI с выбором режима и разбором метрик."""

    _TRANSLATION_ATTEMPTS = 2
    ANSWER_WORD = "ответ:"  # метка начала итогового ответа (без учёта регистра)

    def __init__(self, settings: Settings) -> None:
        self._translation_cache: dict[str, str] = {}
        self.settings = settings
        self.client = OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=httpx2.Timeout(
                connect=settings.connect_timeout,
                read=settings.timeout,
                write=settings.connect_timeout,
                pool=settings.connect_timeout,
            ),
            max_retries=settings.max_retries,
        )

    # ------------------------------------------------------------------ #
    #  Запрос
    # ------------------------------------------------------------------ #

    def _with_russian_reasoning(
        self,
        messages: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Просит модель показать подробный ход рассуждений на русском.

        Скрытый reasoning, который отдаёт API, — только краткая сводка. Чтобы
        пользователь видел размышления целиком, модель просят сначала подробно
        объяснить решение по шагам, а затем с новой строки написать «Ответ:».
        """
        note = (
            " Сначала подробно объясни решение по шагам на русском языке, "
            "затем с новой строки напиши «Ответ:» и дай краткий итог."
        )
        prepared = [dict(message) for message in messages]
        if prepared and prepared[0].get("role") == "system":
            prepared[0]["content"] = f"{prepared[0].get('content', '')}{note}".strip()
        else:
            prepared.insert(0, {"role": "system", "content": note.strip()})
        return prepared

    def _fail(self, exc: Exception, model: str) -> None:
        """Превращает исключение SDK/сети в понятную ошибку AgentError."""
        if isinstance(exc, openai.APITimeoutError):
            raise AgentError(
                f"ProxyAPI не ответил вовремя (подключение до {self.settings.connect_timeout:.0f} с, "
                f"ответ до {self.settings.timeout:.0f} с). Сеть до сервиса сейчас недоступна "
                "или перегружена — попробуйте ещё раз позже. Таймауты можно изменить "
                "в .env (CONNECT_TIMEOUT, REQUEST_TIMEOUT)."
            ) from exc
        if isinstance(exc, openai.APIConnectionError):
            raise AgentError(
                f"Нет соединения с ProxyAPI ({self.settings.base_url}). "
                "Проверьте интернет и повторите попытку."
            ) from exc
        if isinstance(exc, openai.AuthenticationError):
            raise AgentError(
                "ProxyAPI отклонил ключ (401). Проверьте OPENAI_API_KEY в .env."
            ) from exc
        if isinstance(exc, openai.RateLimitError):
            raise AgentError(
                "Превышен лимит запросов или закончился баланс ProxyAPI (429). "
                "Подождите немного или пополните счёт."
            ) from exc
        if isinstance(exc, openai.NotFoundError):
            raise AgentError(
                f"Модель '{model}' недоступна на ProxyAPI (404). "
                "Проверьте имя модели в .env."
            ) from exc
        if isinstance(exc, openai.BadRequestError):
            detail = _error_detail(exc)
            raise AgentError(
                f"ProxyAPI отклонил запрос (400) для модели '{model}': {detail}"
            ) from exc
        if isinstance(exc, openai.APIStatusError):
            detail = _error_detail(exc)
            raise AgentError(
                f"ProxyAPI вернул ошибку {exc.status_code}: {detail}"
            ) from exc
        raise AgentError(f"Не удалось выполнить запрос: {exc}") from exc

    def ask(
        self,
        messages: list[dict[str, str]],
        mode: str,
        on_reasoning: StreamCallback | None = None,
        on_answer: StreamCallback | None = None,
    ) -> Reply:
        model = self.settings.model_for(mode)
        request_messages = (
            self._with_russian_reasoning(messages) if mode == "thinking" else messages
        )
        kwargs: dict = {"model": model, "messages": request_messages}
        if mode == "thinking" and self.settings.reasoning_effort not in ("", "none", "off"):
            kwargs["reasoning_effort"] = self.settings.reasoning_effort

        log.debug("Запрос: режим=%s, модель=%s, сообщений=%d", mode, model, len(messages))
        started = time.perf_counter()
        if mode == "thinking":
            return self._ask_thinking_streaming(
                kwargs, model, started, on_reasoning, on_answer
            )
        return self._ask_normal(kwargs, model, started)

    def _ask_normal(self, kwargs: dict, model: str, started: float) -> Reply:
        try:
            completion = self.client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, model)
        assert completion is not None
        elapsed = time.perf_counter() - started
        if not completion.choices:
            raise AgentError("ProxyAPI вернул пустой ответ без вариантов (choices).")
        message = completion.choices[0].message
        text = (message.content or "").strip()
        if not text:
            raise AgentError("Модель вернула пустой ответ.")
        usage = completion.usage
        metrics = _usage_metrics(usage)
        log.debug(
            "Ответ получен за %.2f с: prompt=%d, completion=%d",
            elapsed,
            metrics["prompt_tokens"],
            metrics["completion_tokens"],
        )
        return Reply(
            text=text,
            model=getattr(completion, "model", None) or model,
            mode="normal",
            elapsed_sec=elapsed,
            **metrics,
        )

    def _classify_line(self, line: str) -> str:
        """Классифицирует начало строки относительно метки «Ответ:».

        Возвращает "match" (метка найдена), "prefix" (строка ещё может
        оказаться меткой) или "no" (это обычный текст рассуждений).
        """
        text = line.lstrip()
        if not text:
            return "no" if "\n" in line else "prefix"
        for marker in ("**", "__", "*", "_"):
            if text.startswith(marker):
                text = text[len(marker):].lstrip()
                break
            if marker.startswith(text):
                return "prefix"
        if not text:
            return "prefix"
        lowered = text.lower()
        if lowered.startswith(self.ANSWER_WORD):
            return "match"
        if self.ANSWER_WORD.startswith(lowered):
            return "prefix"
        return "no"

    def _answer_remainder(self, line: str) -> str:
        """Возвращает текст после метки «Ответ:» (снимая markdown-выделение)."""
        text = line.lstrip()
        for marker in ("**", "__", "*", "_"):
            if text.startswith(marker):
                text = text[len(marker):].lstrip()
                break
        text = text[len(self.ANSWER_WORD):].lstrip()
        for marker in ("**", "__", "*", "_"):
            if text.startswith(marker):
                text = text[len(marker):].lstrip()
                break
        return text

    def _ask_thinking_streaming(
        self,
        kwargs: dict,
        model: str,
        started: float,
        on_reasoning: StreamCallback | None,
        on_answer: StreamCallback | None,
    ) -> Reply:
        """Потоковый запрос: рассуждения и ответ печатаются по мере генерации.

        Текст рассуждений выводится посимвольно, как только приходит от API;
        буферизуется лишь начало строки, пока не станет ясно, не метка ли это
        «Ответ:».
        """
        full_parts: list[str] = []
        reasoning_parts: list[str] = []
        answer_parts: list[str] = []
        provider_reasoning_parts: list[str] = []
        state = "reasoning"
        line_buf = ""
        line_is_reasoning = False
        model_name = model
        usage = None

        def emit(callback: StreamCallback | None, chunk: str) -> None:
            if callback is not None and chunk:
                callback(chunk)

        try:
            stream = self.client.chat.completions.create(**kwargs, stream=True)
            for chunk in stream:
                if getattr(chunk, "model", None):
                    model_name = chunk.model
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = choices[0].delta
                delta_reasoning = _extract_reasoning(delta)
                if delta_reasoning:
                    provider_reasoning_parts.append(delta_reasoning)
                content = getattr(delta, "content", None) or ""
                if not content:
                    continue
                full_parts.append(content)

                pos = 0
                while pos < len(content):
                    if state == "answer":
                        piece = content[pos:]
                        answer_parts.append(piece)
                        emit(on_answer, piece)
                        break
                    char = content[pos]
                    pos += 1
                    if line_is_reasoning:
                        reasoning_parts.append(char)
                        emit(on_reasoning, char)
                        if char == "\n":
                            line_is_reasoning = False
                            line_buf = ""
                        continue
                    line_buf += char
                    verdict = self._classify_line(line_buf)
                    if verdict == "match":
                        rest = self._answer_remainder(line_buf)
                        line_buf = ""
                        state = "answer"
                        if rest:
                            answer_parts.append(rest)
                            if rest.strip():
                                emit(on_answer, rest)
                    elif verdict == "no":
                        reasoning_parts.append(line_buf)
                        emit(on_reasoning, line_buf)
                        line_is_reasoning = not line_buf.endswith("\n")
                        line_buf = ""
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, model)

        if line_buf:
            if state == "reasoning":
                if self._classify_line(line_buf) == "match":
                    state = "answer"
                    rest = self._answer_remainder(line_buf)
                    if rest:
                        answer_parts.append(rest)
                        emit(on_answer, rest)
                else:
                    reasoning_parts.append(line_buf)
                    emit(on_reasoning, line_buf)
            else:
                answer_parts.append(line_buf)
                emit(on_answer, line_buf)

        elapsed = time.perf_counter() - started
        full_text = "".join(full_parts).strip()
        reasoning_text = "".join(reasoning_parts).strip()
        text = "".join(answer_parts).strip()

        if state == "reasoning":
            # Модель не написала «Ответ:» — весь текст уже показан как рассуждения.
            provider_reasoning = "".join(provider_reasoning_parts).strip()
            if provider_reasoning:
                translated = self._translate_reasoning_to_russian(provider_reasoning)
                reasoning_text = translated or reasoning_text
            text = full_text

        if not text and not reasoning_text:
            raise AgentError("Модель вернула пустой ответ.")

        metrics = _usage_metrics(usage)
        log.debug(
            "Ответ получен за %.2f с: prompt=%d, completion=%d, reasoning=%d",
            elapsed,
            metrics["prompt_tokens"],
            metrics["completion_tokens"],
            metrics["reasoning_tokens"],
        )
        return Reply(
            text=text,
            model=model_name,
            mode="thinking",
            elapsed_sec=elapsed,
            reasoning_text=reasoning_text,
            **metrics,
        )

    def _translate_reasoning_to_russian(self, text: str) -> str:
        """Переводит сводку размышлений на русский через простую модель.

        Если текст уже содержит кириллицу, возвращает его как есть. При сбое
        сети делает ещё несколько попыток; если все не удались — возвращает
        исходный текст, чтобы ответ не терялся. Результаты кэшируются.
        """
        if re.search(r"[А-Яа-яЁё]", text):
            return text
        cached = self._translation_cache.get(text)
        if cached is not None:
            return cached
        for attempt in range(1, self._TRANSLATION_ATTEMPTS + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.settings.normal_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Переведи текст на русский язык. Верни только перевод, "
                                "без пояснений и без кавычек."
                            ),
                        },
                        {"role": "user", "content": text},
                    ],
                )
                translated = (completion.choices[0].message.content or "").strip()
                if translated:
                    self._translation_cache[text] = translated
                    return translated
                log.debug("Перевод размышлений пуст (попытка %d).", attempt)
            except Exception as exc:  # noqa: BLE001 — перевод не должен ломать ответ
                log.debug(
                    "Не удалось перевести размышления (попытка %d/%d): %s",
                    attempt,
                    self._TRANSLATION_ATTEMPTS,
                    exc,
                )
        return text


def _usage_metrics(usage: object | None) -> dict:
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    prompt_details = getattr(usage, "prompt_tokens_details", None) if usage else None
    cost = getattr(usage, "cost_rub", None) if usage else None
    if not isinstance(cost, (int, float)):
        extra_usage = getattr(usage, "model_extra", None) or {}
        cost = extra_usage.get("cost_rub")
    if not isinstance(cost, (int, float)):
        cost = None
    return {
        "reasoning_tokens": _extract_int(details, "reasoning_tokens"),
        "prompt_tokens": _extract_int(usage, "prompt_tokens"),
        "completion_tokens": _extract_int(usage, "completion_tokens"),
        "total_tokens": _extract_int(usage, "total_tokens"),
        "cost_rub": float(cost) if cost is not None else None,
        "extra": {"cached_tokens": _extract_int(prompt_details, "cached_tokens")},
    }


def _error_detail(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("message") or body.get("error")
        if isinstance(detail, dict):
            detail = detail.get("message") or detail.get("detail")
        if detail:
            return str(detail)[:500]
    text = str(exc)
    return text[:500] if text else "без подробностей"
