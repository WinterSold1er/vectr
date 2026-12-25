"""Shared re-entrant write lock for every Chroma write on one client/DB.

chromadb 1.5.9's Rust HNSW backend (``updatePoint``/``persistDirty``) is not
safe under concurrent writers, and the Python client gives no per-collection
mutex. ``CodeIndexer`` and ``WorkingContextStore`` share one
``PersistentClient`` (``app.service`` attaches the store to
``indexer.chroma_client``), so the serialisation lock must be shared by both
owners — a per-instance lock on each side still lets a note upsert interleave
with a chunk upsert against the same Rust backend.

This is a ``threading.RLock``-shaped lock with two shutdown-aware additions:

* ``begin_close()`` — a one-way switch. From then on, a *new* acquisition by
  a non-owner thread raises :class:`ChromaWriteLockClosedError` instead of
  starting a write against a client that is about to close. The owner thread
  may still re-enter (nested helpers inside an in-flight write), so an
  in-flight write is never torn apart mid-flight by its own re-entry.
* ``wait_drained(timeout)`` / ``acquire(..., timeout=)`` — shutdown waits
  for the current owner to release the lock before closing the client and
  releasing the cross-process flock. ``wait_drained`` returns ``False``
  immediately when called by the owner thread itself (waiting would be a
  self-deadlock) so ``close()`` from a write thread defers instead of
  hanging; callers must then leave the client and flock held.

``acquire`` mirrors ``threading.Lock.acquire``: returns ``True`` on success,
``False`` on timeout (``blocking=False`` or elapsed ``timeout``). ``__enter__``
raises instead of returning ``False``, matching the ``with lock:`` idiom used
by every existing call site.
"""
from __future__ import annotations

import threading
import time


class ChromaWriteLockClosedError(RuntimeError):
    """A write was attempted after the owning lock began closing."""


class ChromaWriteLock:
    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._owner: int | None = None
        self._depth = 0
        self._closing = False

    # -- introspection -------------------------------------------------
    def is_owned_by_current_thread(self) -> bool:
        with self._cond:
            return self._owner == threading.get_ident()

    @property
    def closing(self) -> bool:
        with self._cond:
            return self._closing

    @property
    def owner_thread_id(self) -> int | None:
        with self._cond:
            return self._owner

    # -- acquisition ----------------------------------------------------
    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        me = threading.get_ident()
        with self._cond:
            if self._owner == me:
                # Re-entrant: allowed even while closing so an in-flight
                # write's nested helpers are not cut off by the drain.
                self._depth += 1
                return True
            if self._closing:
                raise ChromaWriteLockClosedError(
                    "Chroma write lock is closing; new writes are not accepted"
                )
            if not blocking:
                if self._owner is not None:
                    return False
                self._owner, self._depth = me, 1
                return True
            deadline = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            while self._owner is not None:
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(remaining)
                if self._owner == me:
                    self._depth += 1
                    return True
                if self._closing:
                    raise ChromaWriteLockClosedError(
                        "Chroma write lock is closing; new writes are not accepted"
                    )
            self._owner, self._depth = me, 1
            return True

    def acquire_for_close(self, timeout: float | None = None) -> bool:
        """Drain-side acquisition used by close(): wait until no other thread
        holds the lock, then take it — bypassing the closing rejection that
        ``acquire`` applies to *new* writes. Returns False on timeout or when
        called by the owner thread (which must defer instead of self-waiting).
        """
        me = threading.get_ident()
        with self._cond:
            if self._owner == me:
                return False
            deadline = None if timeout is None else time.monotonic() + timeout
            while self._owner is not None:
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(remaining)
            self._owner, self._depth = me, 1
            return True

    def release(self) -> None:
        me = threading.get_ident()
        with self._cond:
            if self._owner != me:
                raise RuntimeError("release() called by a thread that does not hold the lock")
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
                self._cond.notify_all()

    def __enter__(self) -> "ChromaWriteLock":
        if not self.acquire():
            raise RuntimeError("could not acquire Chroma write lock")
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()

    # -- shutdown -------------------------------------------------------
    def begin_close(self) -> None:
        """Reject new writes from non-owner threads (idempotent)."""
        with self._cond:
            self._closing = True
            self._cond.notify_all()

    def wait_drained(self, timeout: float | None = None) -> bool:
        """Wait until no thread holds the lock. Returns False on timeout, or
        immediately when called by the owner thread (self-wait would deadlock)."""
        with self._cond:
            if self._owner == threading.get_ident():
                return False
            if timeout is None:
                while self._owner is not None:
                    self._cond.wait()
                return True
            deadline = time.monotonic() + timeout
            while self._owner is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
            return True
