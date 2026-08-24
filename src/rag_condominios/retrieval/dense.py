"""Dense retrieval via OpenAI embeddings + Qdrant vector search."""

import logging
import time
from collections.abc import Callable

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import ScoredPoint

from rag_condominios.core.config import COLLECTION_NAME, EMBEDDING_MODEL, TOP_K_DEFAULT
from rag_condominios.core.resilience import CircuitBreaker, RetryConfig, with_retry

_log = logging.getLogger(__name__)

# Transient — worth retrying. AuthenticationError/BadRequestError are not
# included: retrying a bad API key or malformed request never succeeds.
_OPENAI_RETRYABLE: tuple[type[Exception], ...] = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)
_QDRANT_RETRYABLE: tuple[type[Exception], ...] = (ResponseHandlingException,)

_embed_breaker = CircuitBreaker(failure_threshold=5, recovery_timeout=30)
_search_breaker = CircuitBreaker(failure_threshold=5, recovery_timeout=30)


def embed_query(
    query: str,
    client: OpenAI,
    sleep: Callable[[float], None] = time.sleep,
) -> list[float]:
    """Embed a single query string using OpenAI, retrying transient failures."""
    config = RetryConfig(max_attempts=3, base_delay=0.5, retryable_exceptions=_OPENAI_RETRYABLE)
    try:
        response = _embed_breaker.call(
            lambda: with_retry(
                lambda: client.embeddings.create(model=EMBEDDING_MODEL, input=query),
                config=config,
                sleep=sleep,
            )
        )
        return response.data[0].embedding
    except OpenAIError as exc:
        _log.error("OpenAI embedding failed (model=%s, query_len=%d): %s", EMBEDDING_MODEL, len(query), exc)
        raise


def search_dense(
    query_vector: list[float],
    qdrant: QdrantClient,
    top_k: int = TOP_K_DEFAULT,
    sleep: Callable[[float], None] = time.sleep,
) -> list[ScoredPoint]:
    """Search Qdrant with a dense vector, retrying transient failures."""
    config = RetryConfig(max_attempts=3, base_delay=0.5, retryable_exceptions=_QDRANT_RETRYABLE)
    try:
        response = _search_breaker.call(
            lambda: with_retry(
                lambda: qdrant.query_points(
                    collection_name=COLLECTION_NAME,
                    query=query_vector,
                    limit=top_k,
                    with_payload=True,
                ),
                config=config,
                sleep=sleep,
            )
        )
        return response.points
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        _log.error("Qdrant dense search failed (top_k=%d): %s", top_k, exc)
        raise
