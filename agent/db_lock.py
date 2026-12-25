"""Cross-process single-owner lock for a vectr DB directory.

Two vectr daemons pointing at the same Chroma DB corrupted it in
production (2026-12-24/25): chromadb 1.5.9's Rust HNSW backend has a
thread/process-safety gap in ``updatePoint``/``persistDirty``, and the
previous instance-registry check (pid JSON -> Popen -> register) had a
race window in which both processes opened the same ``PersistentClient``
and wrote to it concurrently.

This module provides the missing guarantee with a plain ``fcntl.flock``
advisory lock on a file inside the DB directory:

* The lock is taken with ``LOCK_EX | LOCK_NB`` *before* any store
  (SQLite / Chroma) in that directory is opened, and the file descriptor
  is held for the lifetime of the owning object/process.  A second
  process attempting the same directory fails immediately with
  :class:`DbLockHeldError` instead of silently co-writing.
* A lock is released by closing the descriptor (explicit ``release()``,
  object teardown, or process death — the kernel drops ``flock``s on
  exit, including SIGKILL).  The lock *file itself is never unlinked*:
  unlinking it while a holder still has it open would let a third
  process create a fresh inode and acquire a "different" lock over the
  same DB.  A leftover lock file therefore means nothing by itself —
  only a live holder blocks acquisition.
* ``flock`` locks are associated with the open file description, so a
  second ``open()`` of the same path in the *same* process also fails.
  That is intentional: two live owners in one process are the same bug
  as two processes.

On platforms without ``fcntl`` (Windows) there is no equivalent in the
stdlib; acquisition degrades to a logged no-op rather than refusing to
start, since the in-process write lock in ``CodeIndexer`` still applies.
"""
from __future__ import annotations

import errno
import logging
import os
from pathlib import Path

try:  # POSIX only
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

LOCK_FILENAME = "vectr-db.lock"


class DbLockHeldError(RuntimeError):
    """Another live process (or owner) already holds the DB lock."""


class DbLock:
    """Non-blocking exclusive ``flock`` held over one DB directory."""

    def __init__(self, db_dir: str | Path, *, name: str = LOCK_FILENAME) -> None:
        self._lock_path = Path(db_dir) / name
        self._fd: int | None = None
        self._held = False

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    @property
    def held(self) -> bool:
        return self._held

    def acquire(self) -> "DbLock":
        if self._held:
            return self
        if fcntl is None:  # pragma: no cover - Windows degradation
            logger.warning(
                "fcntl unavailable on this platform — DB single-owner lock "
                "for %s disabled (in-process write serialisation still applies)",
                self._lock_path,
            )
            self._held = True
            return self
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                raise DbLockHeldError(
                    f"another vectr process already holds the lock for "
                    f"{self._lock_path.parent} (lock file: {self._lock_path}); "
                    f"refusing to open a second owner of the same DB"
                ) from exc
            raise
        self._fd = fd
        self._held = True
        # Record the owner for human debugging only — the flock itself is
        # the authority, never this pid (a stale pid in the file after the
        # holder dies must not be mistaken for a held lock).
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
            os.fsync(fd)
        except OSError:
            logger.debug("could not record pid in DB lock file %s", self._lock_path)
        return self

    def release(self) -> None:
        if not self._held:
            return
        fd, self._fd = self._fd, None
        self._held = False
        if fd is None:  # fcntl-less platform: nothing was taken
            return
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> "DbLock":
        return self.acquire()

    def __exit__(self, *exc_info: object) -> None:
        self.release()
