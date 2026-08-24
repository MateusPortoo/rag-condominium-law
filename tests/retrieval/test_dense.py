"""Unit tests for dense retrieval resilience — retries transient OpenAI/Qdrant errors."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from openai import APIConnectionError, AuthenticationError
from qdrant_client.http.exceptions import ResponseHandlingException

from rag_condominios.retrieval import dense


@pytest.fixture(autouse=True)
def _reset_breakers():
    """Circuit breakers are module-level singletons — reset state between tests."""
    dense._embed_breaker._reset()
    dense._search_breaker._reset()
    yield
    dense._embed_breaker._reset()
    dense._search_breaker._reset()


def _connection_error() -> APIConnectionError:
    return APIConnectionError(request=MagicMock())


def test_embed_query_retries_transient_connection_error_then_succeeds() -> None:
    client = MagicMock()
    client.embeddings.create.side_effect = [
        _connection_error(),
        MagicMock(data=[MagicMock(embedding=[0.1, 0.2])]),
    ]

    result = dense.embed_query("pergunta", client, sleep=lambda _: None)

    assert result == [0.1, 0.2]
    assert client.embeddings.create.call_count == 2


def test_embed_query_does_not_retry_authentication_error() -> None:
    client = MagicMock()
    client.embeddings.create.side_effect = AuthenticationError(
        message="bad key", response=MagicMock(status_code=401), body=None
    )

    with pytest.raises(AuthenticationError):
        dense.embed_query("pergunta", client, sleep=lambda _: None)

    assert client.embeddings.create.call_count == 1


def test_search_dense_retries_transient_qdrant_error_then_succeeds() -> None:
    qdrant = MagicMock()
    qdrant.query_points.side_effect = [
        ResponseHandlingException("connection reset"),
        MagicMock(points=["hit"]),
    ]

    result = dense.search_dense([0.1, 0.2], qdrant, sleep=lambda _: None)

    assert result == ["hit"]
    assert qdrant.query_points.call_count == 2
