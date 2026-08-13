"""Shared capped-exponential-backoff retry for the project's httpx clients.

One helper, :func:`request_with_retry`, replaces the retry loop previously copy-pasted across
:class:`backend.db.arcade_db.ArcadeClient`, :class:`backend.web.client.WebClient`,
:class:`backend.marketplace.MarketplaceClient`, :class:`backend.models.huggingface.HuggingFaceClient`
and :class:`backend.embeddings.Embedder`. Each client keeps its own semantics via the parameters:
which statuses are retryable (ArcadeDB retries ONLY 503; the others retry all 5xx), how chatty the
retry logging is (some clients log each retry, some are silent), and whether status exhaustion raises
a constructed error (ArcadeDB) or falls through to ``raise_for_status`` (everyone else).

A dependency-free leaf (stdlib + httpx only) so every client module can import it.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Awaitable, Callable, Protocol, TypeVar

import httpx


def backoff_delay(attempt: int, base_delay: float, max_delay: float) -> float:
    """Exponential backoff for ``attempt`` (0-based), capped at ``max_delay``."""
    return min(base_delay * (2 ** attempt), max_delay)


def retry_5xx(status: int) -> bool:
    """The default retryable-status predicate: any server error (5xx)."""
    return status >= 500


async def request_with_retry(
    send: Callable[[], Awaitable[httpx.Response]],
    *,
    max_retries: int,
    base_delay: float,
    max_delay: float,
    retryable_status: Callable[[int], bool] = retry_5xx,
    logger: logging.Logger | None = None,
    label: str = "http",
    target: str = "",
    log_transport_retries: bool = True,
    log_status_retries: bool = False,
    log_give_up: bool = False,
    status_error_message: str | None = None,
) -> httpx.Response:
    """Await ``send()`` (one HTTP request), retrying transient failures with capped backoff.

    Transient = an ``httpx.TransportError`` or a response whose status satisfies
    ``retryable_status``. Every other HTTP error status is raised immediately via
    ``raise_for_status``. On exhaustion:

    - a transport error is re-raised as-is;
    - a retryable status raises a constructed :class:`httpx.HTTPStatusError` carrying
      ``status_error_message`` when that is set, else falls through to ``raise_for_status``
      (httpx's own error message).

    ``logger``/``label``/``target`` drive the per-client log lines; the ``log_*`` flags preserve
    each client's historical verbosity (a client that never logged retries stays silent).
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await send()
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt < max_retries:
                if logger is not None and log_transport_retries:
                    logger.warning(
                        "%s transport error on %s (attempt %d/%d): %s; retrying",
                        label, target, attempt + 1, max_retries + 1, exc,
                    )
                await asyncio.sleep(backoff_delay(attempt, base_delay, max_delay))
                continue
            break
        if retryable_status(resp.status_code):
            if attempt < max_retries:
                if logger is not None and log_status_retries:
                    logger.warning(
                        "%s %d on %s (attempt %d/%d); retrying",
                        label, resp.status_code, target, attempt + 1, max_retries + 1,
                    )
                await asyncio.sleep(backoff_delay(attempt, base_delay, max_delay))
                continue
            if status_error_message is not None:
                last_exc = httpx.HTTPStatusError(
                    status_error_message, request=resp.request, response=resp
                )
                break
        resp.raise_for_status()
        return resp
    assert last_exc is not None  # the loop ran at least once
    if logger is not None and log_give_up:
        logger.error(
            "%s request to %s failed after %d attempt(s): %s",
            label, target, max_retries + 1, last_exc,
        )
    raise last_exc


class _Closeable(Protocol):
    async def aclose(self) -> None: ...


_ClientT = TypeVar("_ClientT", bound=_Closeable)


@asynccontextmanager
async def client_or(client: _ClientT | None, factory: Callable[[], _ClientT]) -> AsyncIterator[_ClientT]:
    """Yield ``client`` when injected (a test seam — left open for the caller), else build one from
    ``factory`` and close it on exit. The shared shape of the module-level tolerant helpers in
    :mod:`backend.marketplace` and :mod:`backend.models.huggingface`."""
    if client is not None:
        yield client
        return
    owned = factory()
    try:
        yield owned
    finally:
        await owned.aclose()


__all__ = ["backoff_delay", "retry_5xx", "request_with_retry", "client_or"]
