"""Small shared primitives for writes to evolving asset stores.

The locks here coordinate writers within one process and one asyncio event
loop.  They intentionally do not provide transactions, rollback, or retries.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any, AsyncIterator, Awaitable, Callable, Generic, TypeVar


T = TypeVar("T")


class MutationStatus(str, Enum):
    """Outcome of one best-effort asset mutation."""

    APPLIED = "applied"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class MutationResult(Generic[T]):
    """Normalized result returned by short asset apply operations."""

    status: MutationStatus
    value: T | None = None
    error: Exception | None = None

    @classmethod
    def applied(cls, value: T | None = None) -> "MutationResult[T]":
        return cls(MutationStatus.APPLIED, value=value)

    @classmethod
    def skipped(cls) -> "MutationResult[T]":
        return cls(MutationStatus.SKIPPED)

    @classmethod
    def failed(cls, error: Exception) -> "MutationResult[T]":
        return cls(MutationStatus.FAILED, error=error)


def asset_fingerprint(value: Any) -> str:
    """Return a stable, lightweight revision fingerprint for prepared writes."""

    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
    except (TypeError, ValueError):
        payload = repr(value)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PreparedRevision:
    """Fingerprint captured during prepare and checked again before apply."""

    fingerprint: str

    @classmethod
    def capture(cls, value: Any) -> "PreparedRevision":
        return cls(asset_fingerprint(value))

    def matches(self, value: Any) -> bool:
        return self.fingerprint == asset_fingerprint(value)


def store_write_lock(store: Any) -> asyncio.Lock:
    """Return one lazily-created write lock owned by ``store``.

    Reading ``__dict__`` directly avoids synthetic attributes produced by
    ``MagicMock`` and supports lightweight instances created with ``__new__``.
    """

    attributes = object.__getattribute__(store, "__dict__")
    lock = attributes.get("_write_lock")
    if not isinstance(lock, asyncio.Lock):
        lock = asyncio.Lock()
        attributes["_write_lock"] = lock
    return lock


async def normalize_mutation(
    operation: Callable[[], Awaitable[T]],
) -> MutationResult[T]:
    """Run a best-effort mutation, preserving task cancellation."""

    try:
        return MutationResult.applied(await operation())
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return MutationResult.failed(exc)


@asynccontextmanager
async def asset_write_guard(
    *,
    memory: Any | None = None,
    skill: Any | None = None,
    tool: Any | None = None,
) -> AsyncIterator[None]:
    """Acquire requested store locks in the fixed memory -> skill -> tool order."""

    stores = (memory, skill, tool)
    seen: set[int] = set()
    async with AsyncExitStack() as stack:
        for store in stores:
            if store is None:
                continue
            lock = store.write_lock
            lock_id = id(lock)
            if lock_id in seen:
                continue
            seen.add(lock_id)
            await stack.enter_async_context(lock)
        yield
