# GraphRAG SDK — Core: Locks
# A shared/exclusive lock that keeps orphan cleanup away from running ingests.

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator


class SharedExclusiveLock:
    """Ingests share it; a writer that runs orphan cleanup holds it alone.

    Orphan cleanup deletes an entity no chunk mentions, which is also the
    state of an entity an ingest running beside it has written but not yet
    linked. So a cleanup waits for the running ingests, and ingests wait
    while it runs. A cleanup that is waiting goes before ingests that come
    after it, so a stream of ingests cannot hold it off. A hold is given back
    on error and on cancellation. Which writers take it is up to its owner:
    see ``GraphRAG._writers_lock`` and the toolkit's ``_ingest_lock``.
    """

    def __init__(self) -> None:
        self._cond = asyncio.Condition()
        self._ingests = 0
        self._updating = False
        self._updates_waiting = 0

    @contextlib.asynccontextmanager
    async def shared(self) -> AsyncIterator[None]:
        """Held by an ingest: other ingests may hold it too, a cleanup may not."""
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
        """Held by a cleanup: nothing else holds it meanwhile."""
        async with self._cond:
            self._updates_waiting += 1
            try:
                await self._cond.wait_for(lambda: not self._updating and not self._ingests)
            except BaseException:
                self._updates_waiting -= 1
                # The ingests this cleanup held back may go now.
                self._cond.notify_all()
                raise
            self._updates_waiting -= 1
            self._updating = True
        try:
            yield
        finally:
            self._updating = False
            await self._wake()

    async def _wake(self) -> None:
        async def notify() -> None:
            async with self._cond:
                self._cond.notify_all()

        # Shielded, so a holder cancelled on its way out still wakes the others.
        await asyncio.shield(notify())
