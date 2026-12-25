"""Cross-process DB single-owner lock + in-process Chroma write serialisation.

Regression tests for the 2026-12-24/25 double-daemon corruption: two
vectr processes opened the same Chroma PersistentClient concurrently and
the Rust HNSW backend corrupted its index. The fixes under test are real:

* ``agent.db_lock.DbLock`` — a non-blocking ``flock`` held for the life
  of the owner, taken before Chroma is opened.
* ``CodeIndexer._write_lock`` — every Chroma write entry point
  (``index_workspace``/``index_file``/``delete_file`` and the internal
  purpose upsert / delete / recreate helpers) serialised on one RLock,
  so the watcher, bulk indexing and the deferred purpose executor can
  never interleave writes.
* ``hnsw:num_threads=1`` on newly created collections.

No Chroma mocking: the collection-metadata and serialisation tests run
against a real PersistentClient in ``tmp_path`` with only the embed
provider replaced by the deterministic dummy from ``tests.conftest``.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from agent.db_lock import DbLock, DbLockHeldError
from tests.conftest import _DummyEmbedProvider, make_py


# ---------------------------------------------------------------------------
# DbLock unit behaviour
# ---------------------------------------------------------------------------

class TestDbLock:
    def test_second_acquire_same_dir_fails_then_succeeds_after_release(self, tmp_path):
        first = DbLock(tmp_path / "db").acquire()
        assert first.held
        with pytest.raises(DbLockHeldError, match="already holds the lock"):
            DbLock(tmp_path / "db").acquire()
        first.release()
        assert not first.held
        second = DbLock(tmp_path / "db").acquire()  # released lock is re-acquirable
        second.release()

    def test_leftover_lock_file_alone_does_not_block(self, tmp_path):
        # A lock file left by a dead process (stale pid inside) is not a lock:
        # flock state lives in the kernel, not in the file's contents.
        lock_file = tmp_path / "db" / "vectr-db.lock"
        lock_file.parent.mkdir(parents=True)
        lock_file.write_text("999999\n")
        with DbLock(tmp_path / "db") as lock:
            assert lock.held
        assert lock_file.exists()  # never unlinked — unlinking would race

    def test_acquire_is_idempotent_and_release_is_safe_to_repeat(self, tmp_path):
        lock = DbLock(tmp_path / "db").acquire()
        assert lock.acquire() is lock
        lock.release()
        lock.release()  # must not raise

    def test_acquire_on_file_path_raises_oserror_not_held_error(self, tmp_path):
        blocker = tmp_path / "not-a-dir"
        blocker.write_text("x")
        with pytest.raises(OSError):
            DbLock(blocker).acquire()


_HOLD_CHILD = r"""
import sys, time
from pathlib import Path
from agent.db_lock import DbLock, DbLockHeldError

db_dir, ready, release = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
try:
    lock = DbLock(db_dir).acquire()
except DbLockHeldError as exc:
    print(f"HELD: {exc}", flush=True)
    sys.exit(3)
ready.write_text("held")
while not release.exists():
    time.sleep(0.02)
lock.release()
print("released", flush=True)
"""


class TestDbLockCrossProcess:
    def test_second_process_fails_fast_and_restart_succeeds_after_first_exits(
        self, tmp_path
    ):
        db_dir = str(tmp_path / "db")
        ready, release = tmp_path / "ready", tmp_path / "release"

        first = subprocess.Popen(
            [sys.executable, "-c", _HOLD_CHILD, db_dir, str(ready), str(release)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        deadline = time.monotonic() + 15
        while not ready.exists():
            assert first.poll() is None, "holder child exited early"
            assert time.monotonic() < deadline, "holder child never acquired the lock"
            time.sleep(0.02)

        # A second, independent process on the same DB must fail immediately,
        # not co-write — and must say why.
        second = subprocess.run(
            [sys.executable, "-c", _HOLD_CHILD, db_dir, str(ready), str(release)],
            capture_output=True, text=True, timeout=15,
        )
        assert second.returncode == 3, second.stdout + second.stderr
        assert "already holds the lock" in second.stdout

        # The holder is still alive; only its exit (kernel drops the flock)
        # frees the DB for a restart.
        assert first.poll() is None
        release.write_text("go")
        out, _ = first.communicate(timeout=15)
        assert "released" in out

        lock = DbLock(db_dir).acquire()  # post-exit restart path
        lock.release()


# ---------------------------------------------------------------------------
# CodeIndexer: lock before opening Chroma, release on close
# ---------------------------------------------------------------------------

def _make_indexer(tmp_path, monkeypatch, db_path=None):
    import agent.indexer as idx_module
    from agent.indexer import CodeIndexer

    monkeypatch.setattr(
        idx_module, "get_embed_provider", lambda _model: _DummyEmbedProvider()
    )
    return CodeIndexer(
        workspace_root=str(tmp_path), db_path=db_path or str(tmp_path / "chroma")
    )


class TestCodeIndexerDbLock:
    def test_second_indexer_same_db_fails_and_reacquires_after_close(
        self, tmp_path, monkeypatch
    ):
        first = _make_indexer(tmp_path, monkeypatch)
        with pytest.raises(DbLockHeldError, match="already holds the lock"):
            _make_indexer(tmp_path, monkeypatch)
        first.close()
        second = _make_indexer(tmp_path, monkeypatch)
        assert second.total_chunks == 0
        second.close()

    def test_new_collections_use_single_threaded_hnsw(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        try:
            assert indexer._collection.metadata["hnsw:num_threads"] == 1
            assert indexer._purpose_collection.metadata["hnsw:num_threads"] == 1
        finally:
            indexer.close()

    def test_existing_collection_keeps_its_stored_hnsw_parameters(
        self, tmp_path, monkeypatch
    ):
        # get_or_create_collection ignores metadata for an existing
        # collection, so num_threads=1 only takes effect on creation (or
        # after _recreate_collections drops the collection). Pin that
        # documented limitation instead of silently assuming a migration.
        import chromadb

        db_path = str(tmp_path / "chroma")
        client = chromadb.PersistentClient(path=db_path)
        client.get_or_create_collection(
            name="code_chunks",
            metadata={"hnsw:space": "cosine", "hnsw:num_threads": 40},
        )
        client.close()

        indexer = _make_indexer(tmp_path, monkeypatch, db_path=db_path)
        try:
            assert indexer._collection.metadata["hnsw:num_threads"] == 40
            indexer._recreate_collections()
            assert indexer._collection.metadata["hnsw:num_threads"] == 1
        finally:
            indexer.close()


class TestVectrServiceDbLock:
    def test_second_service_same_db_fails_until_first_shuts_down(
        self, tmp_path, monkeypatch
    ):
        from app.service import VectrService

        monkeypatch.setenv("VECTR_DB_DIR", str(tmp_path / "db"))
        first = VectrService(
            workspace_root=str(tmp_path), defer_search_init=True, memory_only=True
        )
        try:
            with pytest.raises(DbLockHeldError, match="already holds the lock"):
                VectrService(
                    workspace_root=str(tmp_path),
                    defer_search_init=True, memory_only=True,
                )
        finally:
            first.shutdown()
        second = VectrService(
            workspace_root=str(tmp_path), defer_search_init=True, memory_only=True
        )
        second.shutdown()


# ---------------------------------------------------------------------------
# In-process write serialisation
# ---------------------------------------------------------------------------

class _RecordingEmbedProvider(_DummyEmbedProvider):
    def __init__(self):
        self.entered = threading.Event()

    def embed(self, texts):
        self.entered.set()
        return super().embed(texts)


class _BlockingEmbedProvider(_DummyEmbedProvider):
    """Blocks inside embed() on the marker text, tracking overlap."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self._active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def embed(self, texts):
        with self._lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            if any("BLOCK_ME" in t for t in texts):
                self.entered.set()
                assert self.release.wait(timeout=15)
            return super().embed(texts)
        finally:
            with self._lock:
                self._active -= 1


def _wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class TestWriteSerialisation:
    def test_index_file_blocks_while_write_lock_is_held(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        provider = _RecordingEmbedProvider()
        indexer._embed_provider = provider
        path = make_py(tmp_path, "a.py", "def a(): pass\n")

        indexer._write_lock.acquire()
        try:
            thread = threading.Thread(target=indexer.index_file, args=(path,))
            thread.start()
            # Must not reach the embed stage while the lock is held.
            assert not provider.entered.wait(timeout=2.0)
            assert thread.is_alive()
        finally:
            indexer._write_lock.release()
        thread.join(timeout=15)
        assert not thread.is_alive()
        assert provider.entered.is_set()
        assert indexer.total_chunks > 0
        indexer.close()

    def test_concurrent_index_file_calls_never_overlap_embed(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        provider = _BlockingEmbedProvider()
        indexer._embed_provider = provider
        path_a = make_py(tmp_path, "a.py", 'def a(): return "BLOCK_ME"\n')
        path_b = make_py(tmp_path, "b.py", 'def b(): return "other"\n')

        results: dict[str, int] = {}

        def run(key, path):
            results[key] = indexer.index_file(path)

        ta = threading.Thread(target=run, args=("a", path_a))
        ta.start()
        assert provider.entered.wait(timeout=10), "first index_file never reached embed"
        tb = threading.Thread(target=run, args=("b", path_b))
        tb.start()
        # Second call must queue behind the write lock, not embed concurrently.
        assert _wait_until(lambda: tb.is_alive(), timeout=2)
        assert provider.max_active == 1
        provider.release.set()
        ta.join(timeout=15)
        tb.join(timeout=15)
        assert not ta.is_alive() and not tb.is_alive()
        assert provider.max_active == 1
        assert results["a"] > 0 and results["b"] > 0
        assert indexer.total_chunks == results["a"] + results["b"]
        indexer.close()

    def test_upsert_purpose_vectors_takes_write_lock(self, tmp_path, monkeypatch):
        # The deferred purpose executor calls _upsert_purpose_vectors
        # directly, so it must acquire the lock itself.
        from agent.indexer import chunk_file

        indexer = _make_indexer(tmp_path, monkeypatch)
        provider = _RecordingEmbedProvider()
        indexer._embed_provider = provider
        path = make_py(tmp_path, "a.py", "def a():\n    return 1\n")
        indexer.index_file(path)
        provider.entered.clear()

        chunks = chunk_file(path)
        assert chunks
        indexer._write_lock.acquire()
        try:
            thread = threading.Thread(
                target=indexer._upsert_purpose_vectors, args=(chunks,)
            )
            thread.start()
            assert not provider.entered.wait(timeout=2.0)
            assert thread.is_alive()
        finally:
            indexer._write_lock.release()
        thread.join(timeout=15)
        assert not thread.is_alive()
        assert provider.entered.is_set()
        indexer.close()

    def test_reentrant_index_file_via_delete_and_purpose(self, tmp_path, monkeypatch):
        # index_file nests _delete_chunks_for_file + _upsert_purpose_vectors;
        # an RLock must let the same thread through instead of deadlocking.
        indexer = _make_indexer(tmp_path, monkeypatch)
        path = make_py(tmp_path, "a.py", "def a():\n    return 1\n")
        assert indexer.index_file(path) > 0
        assert indexer.index_file(path) > 0  # re-index: delete-then-reinsert
        assert indexer.delete_file(path) >= 0
        assert indexer.total_chunks == 0
        indexer.close()
