"""Simple generation: query + retrieved context → answer via any LLMClient."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from typing import Any, Protocol

import groq
import openai
from groq import APIError as GroqAPIError
from groq import Groq
from openai import OpenAIError

from rag_condominios.core.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    RetryConfig,
    with_retry,
)

_log = logging.getLogger(__name__)

# Transient — worth retrying. AuthenticationError/BadRequestError are not
# included: retrying a bad API key or malformed request never succeeds.
# Groq and OpenAI SDKs mirror the same exception hierarchy, so one tuple
# of base names covers both clients.
_LLM_RETRYABLE: tuple[type[Exception], ...] = (
    groq.APIConnectionError,
    groq.APITimeoutError,
    groq.RateLimitError,
    groq.InternalServerError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.InternalServerError,
)

# One failure trips the breaker so a down primary provider fails fast on the
# *next* request and immediately falls back within the *current* one.
_generate_breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=30)

GROQ_MODEL = "llama-3.3-70b-versatile"
MAX_CONTEXT_CHUNKS = 5
SYSTEM_PROMPT = """Você é um assistente especializado em legislação condominial brasileira.
Responda APENAS com base nos trechos de lei fornecidos abaixo.
Se a resposta não puder ser encontrada nos trechos, diga isso claramente.
Não invente informações. Seja direto e cite o artigo quando possível."""


class _Chunk(Protocol):
    """Minimal interface required by build_context — satisfied by both
    RetrievalResult and RankedResult without explicit inheritance."""

    text: str
    lei: str
    artigo: str


class _LLMClient(Protocol):
    """Minimal interface satisfied by groq.Groq and openai.OpenAI."""

    @property
    def chat(self) -> Any:
        """Access to chat.completions.create(...)."""
        ...


def build_context(chunks: Sequence[_Chunk]) -> str:
    """Format retrieved chunks into a context string for the prompt."""
    parts: list[str] = []
    for i, chunk in enumerate(chunks[:MAX_CONTEXT_CHUNKS], start=1):
        header = f"[{i}] {chunk.lei} — {chunk.artigo}" if chunk.artigo else f"[{i}]"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n".join(parts)


def build_user_message(context: str, query: str) -> str:
    """Format the user turn: context blocks followed by the question."""
    return f"Trechos relevantes da legislação:\n\n{context}\n\nPergunta: {query}"


def _call_llm(client: _LLMClient, model: str, user_message: str) -> Any:
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0,
    )


def generate(
    query: str,
    chunks: Sequence[_Chunk],
    llm_client: _LLMClient,
    model: str = GROQ_MODEL,
    fallback_client: _LLMClient | None = None,
    fallback_model: str | None = None,
    sleep: Any = time.sleep,
) -> str:
    """Generate an answer given a query and retrieved context chunks.

    Accepts any client satisfying _LLMClient (Groq or OpenAI). Transient
    failures (rate limit, timeout, connection, 5xx) are retried with
    backoff; if the primary client's circuit breaker is open or retries are
    exhausted and a fallback client is provided, the fallback is tried once
    before giving up.
    """
    context = build_context(chunks)
    user_message = build_user_message(context, query)
    n_chunks = len(chunks)
    retry_config = RetryConfig(max_attempts=3, base_delay=0.5, retryable_exceptions=_LLM_RETRYABLE)

    try:
        response = _generate_breaker.call(
            lambda: with_retry(
                lambda: _call_llm(llm_client, model, user_message),
                config=retry_config,
                sleep=sleep,
            )
        )
    except (GroqAPIError, OpenAIError, CircuitOpenError) as exc:
        _log.error("LLM generation failed (model=%s, n_chunks=%d): %s", model, n_chunks, exc)
        if fallback_client is None or fallback_model is None:
            raise
        _log.warning("falling back to %s after primary model failure", fallback_model)
        response = with_retry(
            lambda: _call_llm(fallback_client, fallback_model, user_message),
            config=retry_config,
            sleep=sleep,
        )

    content: str | None = response.choices[0].message.content if response.choices else None
    if not content:
        _log.warning("LLM returned empty content (model=%s)", model)
        return ""
    return content


def generate_stream(
    query: str,
    chunks: Sequence[_Chunk],
    groq_client: Groq,
    model: str = GROQ_MODEL,
) -> Iterator[str]:
    """Stream token-by-token generation; yields non-empty content strings.

    Streaming is only used on the fast Groq path (simple queries).
    """
    context = build_context(chunks)
    user_message = build_user_message(context, query)

    try:
        stream = groq_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0,
            stream=True,
        )
        for delta in stream:
            if not delta.choices:
                continue
            content = delta.choices[0].delta.content or ""
            if content:
                yield content
    except GroqAPIError as exc:
        _log.error("stream generation failed: %s", exc)
        raise
