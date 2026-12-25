"""Operation gate: a close() drain barrier shared by every Chroma owner.

``CodeIndexer`` and ``WorkingContextStore`` share one ``PersistentClient``
(``app.service`` attaches the store to ``indexer.chroma_client``), so the
drain barrier in ``CodeIndexer.close()`` must see *both* owners' in-flight
Chroma accesses — not just the indexer's. A store recall blocked inside
``collection.query()`` while ``close()`` flips the gate, closes the client
and releases the flock is exactly the race this gate exists to prevent:
the in-flight read then hits a closed client and the store's broad
``except`` degrades it to a lexical SQL fallback, silently losing the
semantic results.

The gate is a counter, not a lock held across an operation: reads never
block writes and vice versa. Nesting is tracked per thread by *depth* —
``begin()`` increments the calling thread's depth and only the matching
final ``end()`` (depth returning to zero) removes the thread from the
owner set. A thread already inside an admitted operation may still nest
further operations after close() has begun (``index_file`` ->
``_upsert_purpose_vectors``); only *new* operations from non-owner
threads are rejected.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager


class OperationGate:
    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._active = 0
        # thread ident -> nesting depth. Membership (depth > 0) is what
        # "this thread is inside an operation" means; a single set + one
        # unconditional discard on end() loses that information the moment
        # a nested operation ends while an outer one is still live.
        self._depths: dict[int, int] = {}
        self._closing = False

    @property
    def closing(self) -> bool:
        with self._cond:
            return self._closing

    @property
    def active(self) -> int:
        with self._cond:
            return self._active

    @property
    def owners(self) -> frozenset[int]:
        with self._cond:
            return frozenset(self._depths)

    def is_active_for_current_thread(self) -> bool:
        with self._cond:
            return threading.get_ident() in self._depths

    def begin(self) -> None:
        me = threading.get_ident()
        with self._cond:
            if self._closing and me not in self._depths:
                raise RuntimeError(
                    "owner is closing; new operations are not accepted"
                )
            self._depths[me] = self._depths.get(me, 0) + 1
            self._active += 1

    def end(self) -> None:
        me = threading.get_ident()
        with self._cond:
            if me in self._depths:
                depth = self._depths[me] - 1
                if depth <= 0:
                    del self._depths[me]
                else:
                    self._depths[me] = depth
            # Guarded so an unbalanced end() (should never happen — every
            # begin() is paired through the context manager) cannot drive
            # the counter negative and wedge wait_drained() forever.
            self._active = max(0, self._active - 1)
            if self._active == 0:
                self._cond.notify_all()

    @contextmanager
    def operation(self):
        self.begin()
        try:
            yield
        finally:
            self.end()

    def begin_close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()

    def wait_drained(self, timeout: float | None = None) -> bool:
        """Wait until no registered operation is in flight.

        Returns False on timeout, or immediately when the calling thread
        is itself inside an operation (waiting would self-deadlock;
        callers defer in that case via ``is_active_for_current_thread()``
        before ever reaching here).
        """
        me = threading.get_ident()
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._active > 0:
                if me in self._depths:
                    return False
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(remaining)
            return True
