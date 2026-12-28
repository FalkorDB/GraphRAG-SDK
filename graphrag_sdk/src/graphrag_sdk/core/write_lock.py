"""The lock that keeps an update's orphan cleanup from running beside an ingest."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator


class IngestWriteLock:
    """Ingests share it; an update holds it alone.

    ``update()``'s orphan cleanup deletes an entity no chunk mentions, which
    is also the state of an entity an ingest running beside it has written but
    not yet linked. So an update waits for the running ingests, and ingests
    wait while it runs. An update that is waiting goes before ingests that
    come after it, so a stream of ingests cannot hold it off. A hold is given
    back on error and on cancellation. The task holding it alone may take it
    again, shared or alone, without waiting: an update can fall through to an
    ingest, or re-sync a table through update().
    """

    def __init__(self) -> None:
        self._cond = asyncio.Condition()
        self._ingests = 0
        self._updating = False
        self._updates_waiting = 0
        self._owner: asyncio.Task[object] | None = None

    def _held_by_me(self) -> bool:
        return self._updating and self._owner is asyncio.current_task()

    def held_alone_by_current_task(self) -> bool:
        """Whether the running task holds it alone, as an update does."""
        return self._held_by_me()

    @contextlib.asynccontextmanager
    async def shared(self) -> AsyncIterator[None]:
        """Held by an ingest: other ingests may hold it too, an update may not."""
        if self._held_by_me():
            yield
            return
        async with self._cond:
            await self._cond.wait_for(lambda: not self._updating and not self._updates_waiting)
            self._ingests += 1
        try:
            yield
        finally:
            self._ingests -= 1
            await self._wake()

    @contextlib.asynccontextmanager
    async def exclusive(self) -> AsyncIterator[None]:
        """Held by an update: nothing else holds it meanwhile."""
        if self._held_by_me():
            yield
            return
        async with self._cond:
            self._updates_waiting += 1
            try:
                await self._cond.wait_for(lambda: not self._updating and not self._ingests)
            except BaseException:
                self._updates_waiting -= 1
                # The ingests this update held back may go now.
                self._cond.notify_all()
                raise
            self._updates_waiting -= 1
            self._updating = True
            self._owner = asyncio.current_task()
        try:
            yield
        finally:
            self._updating = False
            self._owner = None
            await self._wake()

    async def _wake(self) -> None:
        async def notify() -> None:
            async with self._cond:
                self._cond.notify_all()

        # Shielded, so a holder cancelled on its way out still wakes the others.
        await asyncio.shield(notify())


class _DocumentHold:
    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.owner: asyncio.Task[object] | None = None
        self.users = 0


class DocumentLocks:
    """One lock per document id: writes of one id run one at a time.

    Two ingests of one id that is not stored yet would both find no document
    and both write their chunks under it. Different ids still run side by
    side. The task holding an id may take it again without waiting: a
    replacement can fall through to an ingest of the same id.
    """

    def __init__(self) -> None:
        self._holds: dict[str, _DocumentHold] = {}

    @contextlib.asynccontextmanager
    async def hold(self, document_id: str) -> AsyncIterator[None]:
        entry = self._holds.get(document_id)
        if entry is not None and entry.owner is asyncio.current_task():
            yield
            return
        if entry is None:
            entry = self._holds[document_id] = _DocumentHold()
        entry.users += 1
        try:
            async with entry.lock:
                entry.owner = asyncio.current_task()
                try:
                    yield
                finally:
                    entry.owner = None
        finally:
            entry.users -= 1
            if entry.users == 0:
                self._holds.pop(document_id, None)
