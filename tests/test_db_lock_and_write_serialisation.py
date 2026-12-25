"""Cross-process DB single-owner lock + in-process Chroma write serialisation.

Regression tests for the 2026-12-24/25 double-daemon corruption: two
vectr processes opened the same Chroma PersistentClient concurrently and
the Rust HNSW backend corrupted its index. The fixes under test are real:

* ``agent.db_lock.DbLock`` — a non-blocking ``flock`` held for the life
  of the owner, taken before Chroma is opened.
* ``CodeIndexer._write_lock`` — every actual Chroma write *call*
  (upsert/delete/modify/get_or_create/delete_collection in
  ``index_workspace``/``index_file``/``delete_file`` and the internal
  purpose upsert / delete / recreate helpers) serialised on one shared
  lock, so the watcher, bulk indexing, deferred purpose executor and
  working-memory note writes can never interleave writes. The lock is
  taken only around the Chroma call itself — never around embedding,
  pacing or file walking — so a long index cannot head-of-line block
  a note write; reads never take it.
* ``hnsw:num_threads=1`` on newly created collections, migrated in
  place for pre-existing ones (including ``metadata=None`` collections).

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

    def test_existing_collection_is_migrated_to_single_threaded_hnsw(self, tmp_path, monkeypatch):
        # get_or_create_collection ignores metadata for an existing
        # collection, so a pre-d9aaa27 collection (num_threads=40, and a
        # purpose collection with no num_threads field at all) must be
        # migrated in place via modify(configuration=...) — data preserved.
        import chromadb

        from tests.conftest import _DummyEmbedProvider

        db_path = str(tmp_path / "chroma")
        client = chromadb.PersistentClient(path=db_path)
        col = client.get_or_create_collection(
            name="code_chunks",
            metadata={"hnsw:space": "cosine", "hnsw:num_threads": 40},
        )
        col.upsert(ids=["keep-me"], embeddings=_DummyEmbedProvider().embed(["x"]), documents=["x"], metadatas=[{"language": "python", "file_path": "a.py"}])
        purpose = client.get_or_create_collection(
            name="code_chunks_purpose", metadata={"hnsw:space": "cosine"}
        )
        purpose.upsert(ids=["keep-me"], embeddings=_DummyEmbedProvider().embed(["x"]), documents=["x"], metadatas=[{"language": "python", "file_path": "a.py"}])
        client.close()

        indexer = _make_indexer(tmp_path, monkeypatch, db_path=db_path)
        try:
            assert indexer._collection.metadata["hnsw:num_threads"] == 1
            assert indexer._purpose_collection.metadata["hnsw:num_threads"] == 1
            assert indexer._collection.count() == 1
            assert indexer._purpose_collection.count() == 1
            assert indexer._collection.get(include=["documents"])["documents"] == ["x"]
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


class _UpsertConcurrencySpy:
    """Transparent collection wrapper: tracks concurrent `upsert` calls
    across every wrapped collection (shared counter) and flags entry.
    A short sleep inside upsert widens the overlap window so a missing
    write lock would be caught deterministically, not by luck."""

    def __init__(self, inner, shared: dict, entered: threading.Event | None = None):
        self._inner = inner
        self._shared = shared
        self._entered = entered

    def upsert(self, *args, **kwargs):
        shared = self._shared
        with shared["lock"]:
            shared["active"] += 1
            shared["max_active"] = max(shared["max_active"], shared["active"])
        if self._entered is not None:
            self._entered.set()
        try:
            time.sleep(0.05)
            return self._inner.upsert(*args, **kwargs)
        finally:
            with shared["lock"]:
                shared["active"] -= 1

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _shared_upsert_state():
    return {"lock": threading.Lock(), "active": 0, "max_active": 0}


class TestWriteSerialisation:
    def test_index_file_embeds_outside_write_lock_but_upsert_is_blocked(
        self, tmp_path, monkeypatch
    ):
        # Fine-grained lock: embedding must NOT hold _write_lock (a long
        # embed is not a Chroma write) — provable by taking the lock from
        # another thread while an index is blocked inside embed() — but
        # the actual collection.upsert call must queue behind the lock.
        indexer = _make_indexer(tmp_path, monkeypatch)
        provider = _BlockingEmbedProvider()
        indexer._embed_provider = provider
        upsert_entered = threading.Event()
        shared = _shared_upsert_state()
        indexer._collection = _UpsertConcurrencySpy(
            indexer._collection, shared, entered=upsert_entered
        )
        path = make_py(tmp_path, "a.py", 'def a(): return "BLOCK_ME"\n')

        thread = threading.Thread(target=indexer.index_file, args=(path,))
        thread.start()
        assert provider.entered.wait(timeout=10), "index never reached embed"
        # The write lock must be free while embed() is blocked.
        assert indexer._write_lock.acquire(timeout=5.0), (
            "write lock held during embed — lock granularity is too coarse"
        )
        try:
            provider.release.set()
            # Embed is done, but the upsert must queue behind our lock.
            assert not upsert_entered.wait(timeout=1.0)
            assert thread.is_alive()
        finally:
            indexer._write_lock.release()
        thread.join(timeout=15)
        assert not thread.is_alive()
        assert upsert_entered.is_set()
        assert indexer.total_chunks > 0
        indexer.close()

    def test_concurrent_index_file_calls_never_overlap_chroma_upserts(
        self, tmp_path, monkeypatch
    ):
        # Embeds may overlap (they are not Chroma writes), but the actual
        # upsert calls against the shared client must never run concurrently.
        indexer = _make_indexer(tmp_path, monkeypatch)
        provider = _BlockingEmbedProvider()
        indexer._embed_provider = provider
        shared = _shared_upsert_state()
        indexer._collection = _UpsertConcurrencySpy(indexer._collection, shared)
        indexer._purpose_collection = _UpsertConcurrencySpy(
            indexer._purpose_collection, shared
        )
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
        assert _wait_until(lambda: tb.is_alive(), timeout=2)
        provider.release.set()
        ta.join(timeout=15)
        tb.join(timeout=15)
        assert not ta.is_alive() and not tb.is_alive()
        assert shared["max_active"] == 1, (
            f"concurrent Chroma upserts observed: max_active={shared['max_active']}"
        )
        assert results["a"] > 0 and results["b"] > 0
        assert indexer.total_chunks == results["a"] + results["b"]
        indexer.close()

    def test_purpose_upsert_embeds_outside_lock_but_upsert_is_blocked(
        self, tmp_path, monkeypatch
    ):
        # The deferred purpose executor calls _upsert_purpose_vectors
        # directly, so it must take the write lock around its upserts
        # itself — but embedding (and purpose-text building) must run
        # outside the lock, exactly like the body path.
        from agent.indexer import chunk_file

        indexer = _make_indexer(tmp_path, monkeypatch)
        provider = _RecordingEmbedProvider()
        indexer._embed_provider = provider
        path = make_py(tmp_path, "a.py", "def a():\n    return 1\n")
        indexer.index_file(path)
        provider.entered.clear()
        upsert_entered = threading.Event()
        indexer._purpose_collection = _UpsertConcurrencySpy(
            indexer._purpose_collection, _shared_upsert_state(), entered=upsert_entered
        )

        chunks = chunk_file(path)
        assert chunks
        indexer._write_lock.acquire()
        try:
            thread = threading.Thread(
                target=indexer._upsert_purpose_vectors, args=(chunks,)
            )
            thread.start()
            assert provider.entered.wait(timeout=5.0), "purpose embed blocked by lock"
            assert not upsert_entered.wait(timeout=1.0)
            assert thread.is_alive()
        finally:
            indexer._write_lock.release()
        thread.join(timeout=15)
        assert not thread.is_alive()
        assert upsert_entered.is_set()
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


# ---------------------------------------------------------------------------
# Shutdown drain: close() must not release the flock / close the client while
# a write or purpose pass is still in flight (reviewer-6 P0).
# ---------------------------------------------------------------------------

class TestCloseDrainsInFlightWrites:
    def test_close_waits_for_blocked_write_before_releasing_flock(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        provider = _BlockingEmbedProvider()
        indexer._embed_provider = provider
        path = make_py(tmp_path, "a.py", 'def a(): return "BLOCK_ME"\n')

        write_thread = threading.Thread(target=indexer.index_file, args=(path,))
        write_thread.start()
        assert provider.entered.wait(timeout=10), "write never reached embed"

        close_thread = threading.Thread(target=indexer.close)
        close_thread.start()
        # close() must block on the in-flight write, not return instantly.
        assert close_thread.is_alive()
        assert not _wait_until(lambda: not close_thread.is_alive(), timeout=0.6)
        # Flock still held while the write is live: a second owner is refused.
        with pytest.raises(DbLockHeldError):
            DbLock(indexer._db_dir).acquire()

        provider.release.set()
        write_thread.join(timeout=15)
        close_thread.join(timeout=15)
        assert not write_thread.is_alive() and not close_thread.is_alive()
        assert indexer.total_chunks > 0
        # Only now may a successor acquire the DB.
        successor = DbLock(indexer._db_dir).acquire()
        successor.release()

    def test_close_from_write_thread_defers_instead_of_deadlocking(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        assert indexer._write_lock.acquire(timeout=5)
        try:
            # Owner thread calling close(): must return promptly with
            # False (deferred, NOT closed), leaving the client and flock
            # held (no self-deadlock, no mid-write close).
            assert indexer.close() is False
            with pytest.raises(DbLockHeldError):
                DbLock(indexer._db_dir).acquire()
        finally:
            indexer._write_lock.release()
        assert indexer.close() is True  # outer shutdown path completes teardown
        assert DbLock(indexer._db_dir).acquire().release() is None

    def test_close_from_inside_an_operation_defers(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        indexer._begin_operation()
        try:
            # Inside a registered operation (e.g. embed phase, where the
            # write lock is NOT held): waiting would self-deadlock on the
            # gate count, so close() must defer with False.
            assert indexer.close() is False
            with pytest.raises(DbLockHeldError):
                DbLock(indexer._db_dir).acquire()
        finally:
            indexer._end_operation()
        assert indexer.close() is True

    def test_close_waits_for_deferred_purpose_pass(self, tmp_path, monkeypatch):
        from agent.indexer import chunk_file

        indexer = _make_indexer(tmp_path, monkeypatch)
        path = make_py(tmp_path, "a.py", 'def a():\n    """BLOCK_ME"""\n    return 1\n')
        # Body index with the dummy provider first (purpose text carries BLOCK_ME).
        assert indexer.index_file(path) > 0
        provider = _BlockingEmbedProvider()
        indexer._embed_provider = provider
        chunks = chunk_file(path)
        assert chunks
        indexer._schedule_deferred_purpose_pass(chunks, governed=False)
        assert provider.entered.wait(timeout=10), "purpose pass never reached embed"

        close_thread = threading.Thread(target=indexer.close)
        close_thread.start()
        assert close_thread.is_alive()
        assert not _wait_until(lambda: not close_thread.is_alive(), timeout=0.6)
        with pytest.raises(DbLockHeldError):
            DbLock(indexer._db_dir).acquire()
        provider.release.set()
        close_thread.join(timeout=15)
        assert not close_thread.is_alive()
        assert DbLock(indexer._db_dir).acquire().release() is None

    def test_new_writes_rejected_after_close_begins(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        path = make_py(tmp_path, "a.py", "def a(): pass\n")
        assert indexer.close() is True
        with pytest.raises(RuntimeError, match="closing"):
            indexer.index_file(path)
        with pytest.raises(RuntimeError, match="closing"):
            indexer.query_vector([0.1] * 4)

    def test_close_drains_in_flight_query_before_closing_client(
        self, tmp_path, monkeypatch
    ):
        # close() only drained writes before; a concurrent query racing
        # client.close() used to die with AttributeError. The operation
        # gate must make close() wait for an in-flight query instead.
        indexer = _make_indexer(tmp_path, monkeypatch)
        path = make_py(tmp_path, "a.py", "def a():\n    return 1\n")
        assert indexer.index_file(path) > 0

        entered, release = threading.Event(), threading.Event()
        real_collection = indexer._collection

        class _QueryGate:
            def query(self, *args, **kwargs):
                entered.set()
                assert release.wait(timeout=15)
                return real_collection.query(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(real_collection, name)

        indexer._collection = _QueryGate()

        query_result: dict = {}

        def run_query():
            try:
                query_vec = indexer._embed_provider.embed(["x"])[0]
                query_result["res"] = indexer.query_vector(query_vec, n_results=1)
            except Exception as exc:  # surfaced via assertion below
                query_result["error"] = exc

        query_thread = threading.Thread(target=run_query)
        query_thread.start()
        assert entered.wait(timeout=10), "query never entered the collection"
        close_result: dict = {}

        def run_close():
            try:
                close_result["closed"] = indexer.close()
            except Exception as exc:
                close_result["error"] = exc

        close_thread = threading.Thread(target=run_close)
        close_thread.start()
        assert close_thread.is_alive()
        assert not _wait_until(lambda: not close_thread.is_alive(), timeout=0.6)
        release.set()
        query_thread.join(timeout=15)
        close_thread.join(timeout=15)
        assert not query_thread.is_alive() and not close_thread.is_alive()
        assert "error" not in query_result, query_result
        assert "error" not in close_result, close_result
        assert close_result["closed"] is True
        # The in-flight query completed against the still-open client.
        assert query_result["res"]["ids"], query_result
        assert DbLock(indexer._db_dir).acquire().release() is None


class TestWatcherStopJoinsBatch:
    def test_stop_joins_in_flight_batch_thread(self, tmp_path):
        from agent.watcher import CodeWatcher

        entered, release = threading.Event(), threading.Event()

        class _BlockingIndexer:
            all_roots = [str(tmp_path)]

            def index_file(self, path):
                entered.set()
                assert release.wait(timeout=15)
                return 1

            def delete_file(self, path):
                return 0

        watcher = CodeWatcher(_BlockingIndexer())
        watcher._submit_batch({str(tmp_path / "a.py")})
        assert entered.wait(timeout=10), "batch worker never started"
        assert watcher._batch_thread.is_alive()

        stop_thread = threading.Thread(target=watcher.stop)
        stop_thread.start()
        # stop() must wait for the batch write, not return mid-flight.
        assert not _wait_until(lambda: not stop_thread.is_alive(), timeout=0.6)
        assert watcher._batch_thread.is_alive()
        release.set()
        stop_thread.join(timeout=15)
        assert not stop_thread.is_alive()
        assert not watcher._batch_thread.is_alive()

    def test_submit_batch_dropped_after_stop(self, tmp_path):
        from agent.watcher import CodeWatcher

        class _Indexer:
            all_roots = [str(tmp_path)]

            def index_file(self, path):
                raise AssertionError("must not index after stop")

        watcher = CodeWatcher(_Indexer())
        watcher.stop()
        watcher._submit_batch({str(tmp_path / "a.py")})
        assert watcher._batch_thread is None

    def test_no_batch_launches_after_stop_returns(self, tmp_path):
        # TOCTOU regression: a finishing batch's tail must not spawn a
        # follow-up batch after stop() has taken its _batch_thread
        # snapshot. Whatever batches were legitimately launched must be
        # finished (and no new one started) by the time stop() returns.
        from agent.watcher import CodeWatcher

        entered, release = threading.Event(), threading.Event()
        calls: list[str] = []
        calls_lock = threading.Lock()

        class _Indexer:
            all_roots = [str(tmp_path)]

            def index_file(self, path):
                with calls_lock:
                    calls.append(path)
                if len(calls) == 1:
                    entered.set()
                    assert release.wait(timeout=15)
                return 1

            def delete_file(self, path):
                return 0

        watcher = CodeWatcher(_Indexer())
        watcher._submit_batch({str(tmp_path / "a.py")})
        assert entered.wait(timeout=10), "first batch never started"
        # Queue a pending batch behind the running one.
        watcher._submit_batch({str(tmp_path / "b.py")})
        stop_thread = threading.Thread(target=watcher.stop)
        stop_thread.start()
        assert _wait_until(lambda: watcher._stop_requested, timeout=5)
        release.set()
        stop_thread.join(timeout=15)
        assert not stop_thread.is_alive()
        assert watcher._batch_thread is not None
        assert not watcher._batch_thread.is_alive()
        with calls_lock:
            stable = list(calls)
        time.sleep(0.3)
        with calls_lock:
            assert calls == stable, "a batch launched after stop() returned"


# ---------------------------------------------------------------------------
# Service shutdown: finalizer always runs; flock released only after a
# successful indexer close (reviewer-6 P0).
# ---------------------------------------------------------------------------

class TestServiceShutdownOrdering:
    def _deferred_service(self, tmp_path, monkeypatch, memory_only=True):
        import agent.indexer as idx_module
        from unittest.mock import patch as _patch

        monkeypatch.setattr(idx_module, "get_embed_provider", lambda _: _DummyEmbedProvider())
        make_py(tmp_path, "a.py", "def foo(): pass\n")
        with _patch("integrations.vscode_bridge.configure_all"), \
             _patch("integrations.workspace_detect.find_workspace_root", return_value=str(tmp_path)), \
             _patch.dict("os.environ", {"VECTR_DB_DIR": str(tmp_path / "db")}):
            from app.service import VectrService
            return VectrService(
                workspace_root=str(tmp_path), memory_only=memory_only, defer_search_init=True
            )

    def test_indexer_close_failure_keeps_flock_but_runs_finalizer(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        svc = self._deferred_service(tmp_path, monkeypatch)
        finalizer = MagicMock()
        svc._chroma_executor_finalizer = finalizer
        svc._indexer = MagicMock()
        svc._indexer.close.side_effect = RuntimeError("boom")
        svc.shutdown()
        finalizer.assert_called_once()
        assert svc._db_lock.held, "flock must stay held when indexer.close() raised"
        # Retry with a healthy indexer finishes teardown.
        svc._indexer.close.side_effect = None
        svc.shutdown()
        assert not svc._db_lock.held

    def test_indexer_close_success_releases_flock_and_runs_finalizer(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        svc = self._deferred_service(tmp_path, monkeypatch)
        finalizer = MagicMock()
        svc._chroma_executor_finalizer = finalizer
        svc._indexer = MagicMock()
        svc.shutdown()
        finalizer.assert_called_once()
        svc._indexer.close.assert_called_once()
        assert not svc._db_lock.held

    def test_indexer_close_deferred_keeps_flock_but_runs_finalizer(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock

        svc = self._deferred_service(tmp_path, monkeypatch)
        finalizer = MagicMock()
        svc._chroma_executor_finalizer = finalizer
        svc._indexer = MagicMock()
        svc._indexer.close.return_value = False  # deferred: still mid-write
        svc.shutdown()
        finalizer.assert_called_once()
        assert svc._db_lock.held, "deferred close must not release the flock"
        # A later shutdown with a completed close releases it.
        svc._indexer.close.return_value = True
        svc.shutdown()
        assert not svc._db_lock.held


# ---------------------------------------------------------------------------
# WorkingContextStore shares the indexer's write lock (reviewer-6 P1).
# ---------------------------------------------------------------------------

class TestWorkingMemorySharedWriteLock:
    def test_attach_adopts_indexer_lock_and_serialises_note_upserts(self, tmp_path, monkeypatch):
        from agent.working_context_store import WorkingContextStore

        indexer = _make_indexer(tmp_path, monkeypatch)
        try:
            (tmp_path / "notesdb").mkdir(parents=True, exist_ok=True)
            store = WorkingContextStore(str(tmp_path / "notesdb"))
            assert store._chroma_write_lock is not None
            store.attach_embedder(
                embed_fn=_DummyEmbedProvider().embed,
                embed_query_fn=_DummyEmbedProvider().embed,
                notes_chroma_client=indexer.chroma_client,
                embed_model="dummy",
                chroma_write_lock=indexer._write_lock,
            )
            assert store._chroma_write_lock is indexer._write_lock

            upsert_entered = threading.Event()
            store._notes_col = _UpsertSpy(store._notes_col, upsert_entered)

            indexer._write_lock.acquire()
            try:
                result: dict = {}
                t = threading.Thread(
                    target=lambda: result.__setitem__(
                        "id", store.remember(str(tmp_path), "note while lock held")
                    )
                )
                t.start()
                # remember's upsert must queue behind the shared lock.
                assert not upsert_entered.wait(timeout=1.0)
                assert t.is_alive()
            finally:
                indexer._write_lock.release()
            t.join(timeout=15)
            assert not t.is_alive()
            assert upsert_entered.is_set()
            assert isinstance(result["id"], int)
        finally:
            indexer.close()

    def test_working_memory_collection_migrated_to_single_threaded_hnsw(self, tmp_path):
        import chromadb
        from agent.working_context_store import WorkingContextStore

        provider = _DummyEmbedProvider()
        db_dir = str(tmp_path / "chromadb")
        client = chromadb.PersistentClient(path=db_dir)
        col = client.get_or_create_collection(
            name="working_memory",
            metadata={"hnsw:space": "cosine", "hnsw:num_threads": 40},
        )
        col.upsert(ids=["1"], embeddings=provider.embed(["hello"]), documents=["hello"])
        client.close()

        (tmp_path / "notesdb").mkdir(parents=True, exist_ok=True)
        client2 = chromadb.PersistentClient(path=db_dir)
        store = WorkingContextStore(
            str(tmp_path / "notesdb"),
            embed_fn=provider.embed,
            embed_query_fn=provider.embed,
            notes_chroma_client=client2,
            embed_model="dummy",
        )
        try:
            assert store._notes_col.metadata["hnsw:num_threads"] == 1
            assert store._notes_col.count() == 1
        finally:
            client2.close()


# ---------------------------------------------------------------------------
# hnsw:num_threads migration — real PersistentClient, incl. metadata=None
# (chromadb 1.5.9: no-metadata collections report metadata is None and keep
# the cpu_count default in their stored schema; they must be migrated, not
# mistaken for already-single-threaded).
# ---------------------------------------------------------------------------

class TestHnswMigration:
    def test_metadata_none_collection_migrates_and_preserves_data(self, tmp_path):
        import chromadb

        from agent.chroma_hnsw import ensure_hnsw_single_threaded, hnsw_num_threads

        db_dir = str(tmp_path / "chroma")
        client = chromadb.PersistentClient(path=db_dir)
        col = client.get_or_create_collection(name="nometa")
        assert col.metadata is None
        assert hnsw_num_threads(col) is None, "None metadata must read as unknown"
        col.upsert(
            ids=["keep-me"],
            embeddings=_DummyEmbedProvider().embed(["x"]),
            documents=["x"],
            metadatas=[{"language": "python"}],
        )
        assert ensure_hnsw_single_threaded(col, collection_name="nometa") is True
        assert hnsw_num_threads(col) == 1
        assert col.metadata["hnsw:num_threads"] == 1
        assert col.count() == 1
        assert col.get(include=["documents"])["documents"] == ["x"]
        client.close()

        reopened = chromadb.PersistentClient(path=db_dir).get_collection(name="nometa")
        assert reopened.metadata["hnsw:num_threads"] == 1
        assert reopened.count() == 1
        # Fast path on the next open: already stamped.
        assert ensure_hnsw_single_threaded(reopened) is True

    def test_collection_with_space_only_metadata_migrates(self, tmp_path):
        import chromadb

        from agent.chroma_hnsw import ensure_hnsw_single_threaded, hnsw_num_threads

        client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
        col = client.get_or_create_collection(
            name="space_only", metadata={"hnsw:space": "cosine"}
        )
        assert hnsw_num_threads(col) is None
        col.upsert(ids=["1"], embeddings=_DummyEmbedProvider().embed(["x"]), documents=["x"])
        assert ensure_hnsw_single_threaded(col) is True
        assert col.metadata["hnsw:num_threads"] == 1
        assert "hnsw:space" not in col.metadata  # distance fn must not be re-stated
        assert col.count() == 1
        client.close()

    def test_failed_configuration_modify_returns_false_not_fake_success(self):
        from agent.chroma_hnsw import ensure_hnsw_single_threaded, hnsw_num_threads

        class _BrokenCollection:
            metadata = None

            def modify(self, **kwargs):
                raise RuntimeError("simulated chroma failure")

        assert hnsw_num_threads(_BrokenCollection()) is None
        assert ensure_hnsw_single_threaded(
            _BrokenCollection(), collection_name="broken"
        ) is False

    def test_multi_threaded_metadata_migrates_via_configuration(self, tmp_path):
        import chromadb

        from agent.chroma_hnsw import ensure_hnsw_single_threaded

        client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
        col = client.get_or_create_collection(
            name="mt40", metadata={"hnsw:space": "cosine", "hnsw:num_threads": 40}
        )
        col.upsert(ids=["1"], embeddings=_DummyEmbedProvider().embed(["x"]), documents=["x"])
        assert ensure_hnsw_single_threaded(col) is True
        assert col.metadata["hnsw:num_threads"] == 1
        assert col.count() == 1
        client.close()


# ---------------------------------------------------------------------------
# P1 headline: a long embed must not head-of-line block a note write.
# ---------------------------------------------------------------------------

class TestLongEmbedDoesNotBlockRemember:
    def test_remember_completes_while_index_embed_is_blocked(self, tmp_path, monkeypatch):
        from agent.working_context_store import WorkingContextStore

        indexer = _make_indexer(tmp_path, monkeypatch)
        provider = _BlockingEmbedProvider()
        indexer._embed_provider = provider
        (tmp_path / "notesdb").mkdir(parents=True, exist_ok=True)
        store = WorkingContextStore(str(tmp_path / "notesdb"))
        store.attach_embedder(
            embed_fn=_DummyEmbedProvider().embed,
            embed_query_fn=_DummyEmbedProvider().embed,
            notes_chroma_client=indexer.chroma_client,
            embed_model="dummy",
            chroma_write_lock=indexer._write_lock,
        )
        path = make_py(tmp_path, "a.py", 'def a(): return "BLOCK_ME"\n')
        index_thread = threading.Thread(target=indexer.index_file, args=(path,))
        index_thread.start()
        assert provider.entered.wait(timeout=10), "index never reached embed"

        # The write lock is free during embed; the note upsert (a single
        # Chroma call) must complete promptly instead of timing out.
        result: dict = {}

        def do_remember():
            result["id"] = store.remember(str(tmp_path), "during long index")

        remember_thread = threading.Thread(target=do_remember)
        remember_thread.start()
        remember_thread.join(timeout=10)
        assert not remember_thread.is_alive(), "remember blocked behind long embed"
        assert isinstance(result["id"], int)
        assert index_thread.is_alive(), "index should still be blocked in embed"

        provider.release.set()
        index_thread.join(timeout=15)
        assert not index_thread.is_alive()
        assert indexer.total_chunks > 0
        indexer.close()


class _UpsertSpy:
    """Transparent wrapper: delegates everything, flags upsert() entry."""

    def __init__(self, inner, entered):
        self._inner = inner
        self._entered = entered

    def upsert(self, *args, **kwargs):
        self._entered.set()
        return self._inner.upsert(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


# ---------------------------------------------------------------------------
# Reviewer-10 P1-1: index-op atomicity — a slow first index_file must not
# upsert stale chunks over a newer index, nor resurrect a deleted file.
# ---------------------------------------------------------------------------

class _BlockFirstOldProvider(_DummyEmbedProvider):
    """Blocks the first embed batch containing OLDBLOCK (the stale file)."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()
        self._blocked = False

    def embed(self, texts):
        with self._lock:
            block = (not self._blocked) and any("OLDBLOCK" in t for t in texts)
            if block:
                self._blocked = True
        if block:
            self.entered.set()
            assert self.release.wait(timeout=15)
        return super().embed(texts)


class TestIndexOpAtomicity:
    def test_stale_index_file_cannot_overwrite_newer_index(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        provider = _BlockFirstOldProvider()
        indexer._embed_provider = provider
        path = str(tmp_path / "f.py")
        with open(path, "w") as f:
            f.write('def old_fn():\n    return "OLDBLOCK"\n')

        t1 = threading.Thread(target=indexer.index_file, args=(path,))
        t1.start()
        assert provider.entered.wait(timeout=10), "T1 never reached embed"
        # File changes while T1 is blocked mid delete->embed->upsert.
        with open(path, "w") as f:
            f.write('def new_fn():\n    return "NEW"\n\n\ndef helper():\n    return 42\n')
        t2 = threading.Thread(target=indexer.index_file, args=(path,))
        t2.start()
        # T2 must wait for T1's whole operation, not interleave its upserts.
        assert not _wait_until(lambda: not t2.is_alive(), timeout=0.6), (
            "T2 completed while T1 was still blocked in embed"
        )
        provider.release.set()
        t1.join(timeout=15)
        t2.join(timeout=15)
        assert not t1.is_alive() and not t2.is_alive()
        body = indexer._collection.get(include=["documents"])
        assert not any("OLDBLOCK" in d for d in body["documents"]), body["documents"]
        assert any('"NEW"' in d for d in body["documents"]), body["documents"]
        purpose = indexer._purpose_collection.get(include=["documents"])
        assert not any("OLDBLOCK" in d for d in purpose["documents"])
        assert any("new_fn" in d for d in purpose["documents"])
        indexer.close()

    def test_delete_file_waits_for_blocked_index_then_stays_deleted(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        path = str(tmp_path / "f.py")
        with open(path, "w") as f:
            f.write('def a():\n    return 1\n')
        assert indexer.index_file(path) > 0
        provider = _BlockFirstOldProvider()
        # Re-index with OLDBLOCK content, blocked inside embed.
        with open(path, "w") as f:
            f.write('def a():\n    return "OLDBLOCK"\n')
        indexer._embed_provider = provider
        t1 = threading.Thread(target=indexer.index_file, args=(path,))
        t1.start()
        assert provider.entered.wait(timeout=10)
        deleter = threading.Thread(target=indexer.delete_file, args=(path,))
        deleter.start()
        assert deleter.is_alive(), "delete_file ran during blocked index"
        provider.release.set()
        t1.join(timeout=15)
        deleter.join(timeout=15)
        assert not t1.is_alive() and not deleter.is_alive()
        assert indexer._collection.count() == 0
        indexer.close()

    def _deferred_pass_setup(self, tmp_path, monkeypatch, old_content, new_content):
        """index_workspace blocked in body embed; file rewritten; a blocker
        task occupies the single purpose worker so the deferred pass the
        workspace schedules stays queued behind it."""
        indexer = _make_indexer(tmp_path, monkeypatch)
        provider = _BlockFirstOldProvider()
        indexer._embed_provider = provider
        path = str(tmp_path / "f.py")
        with open(path, "w") as f:
            f.write(old_content)

        blocker_entered, blocker_release = threading.Event(), threading.Event()

        def _blocker():
            blocker_entered.set()
            assert blocker_release.wait(timeout=15)

        indexer._purpose_executor.submit(_blocker)
        assert blocker_entered.wait(timeout=10), "purpose worker never picked blocker"

        ws_thread = threading.Thread(target=indexer.index_workspace)
        ws_thread.start()
        assert provider.entered.wait(timeout=10), "workspace never reached body embed"
        with open(path, "w") as f:
            f.write(new_content)
        return indexer, provider, path, blocker_release, ws_thread

    def test_deferred_purpose_pass_does_not_overwrite_newer_index_file(
        self, tmp_path, monkeypatch
    ):
        from tests.conftest import wait_for_deferred_purpose_pass

        indexer, provider, path, blocker_release, ws_thread = (
            self._deferred_pass_setup(
                tmp_path, monkeypatch,
                'def old_fn():\n    """OLDPURPOSE old doc"""\n    return "OLDBLOCK"\n',
                'def new_fn():\n    """NEWDOC"""\n    return "NEW"\n',
            )
        )
        try:
            t2 = threading.Thread(target=indexer.index_file, args=(path,))
            t2.start()
            assert t2.is_alive(), "index_file should wait on _index_op_lock"
            provider.release.set()
            ws_thread.join(timeout=15)
            assert not ws_thread.is_alive()
            assert _wait_until(lambda: indexer._purpose_pending_count >= 1, timeout=10), (
                "workspace did not schedule a deferred purpose pass"
            )
            t2.join(timeout=15)
            assert not t2.is_alive()
            body = indexer._collection.get(include=["documents"])
            assert any("new_fn" in d for d in body["documents"]), body["documents"]
            assert not any("OLDBLOCK" in d for d in body["documents"])
            purpose = indexer._purpose_collection.get(include=["documents"])
            assert any("new_fn" in d for d in purpose["documents"]), purpose["documents"]
            assert not any("OLDPURPOSE" in d for d in purpose["documents"])

            # Now let the stale deferred pass run: it must not clobber the
            # fresher purpose row written by index_file.
            blocker_release.set()
            wait_for_deferred_purpose_pass(indexer, timeout=15)
            assert indexer._purpose_pending_count == 0
            purpose = indexer._purpose_collection.get(include=["documents"])
            assert any("new_fn" in d for d in purpose["documents"]), purpose["documents"]
            assert not any("OLDPURPOSE" in d for d in purpose["documents"]), purpose["documents"]
            assert not any("old_fn" in d for d in purpose["documents"]), purpose["documents"]
        finally:
            blocker_release.set()
            indexer.close()

    def test_deferred_purpose_pass_does_not_resurrect_deleted_file(
        self, tmp_path, monkeypatch
    ):
        from tests.conftest import wait_for_deferred_purpose_pass

        indexer, provider, path, blocker_release, ws_thread = (
            self._deferred_pass_setup(
                tmp_path, monkeypatch,
                'def old_fn():\n    """OLDPURPOSE old doc"""\n    return "OLDBLOCK"\n',
                'def new_fn():\n    return "NEW"\n',
            )
        )
        try:
            deleter = threading.Thread(target=indexer.delete_file, args=(path,))
            deleter.start()
            assert deleter.is_alive(), "delete_file should wait on _index_op_lock"
            provider.release.set()
            ws_thread.join(timeout=15)
            assert not ws_thread.is_alive()
            assert _wait_until(lambda: indexer._purpose_pending_count >= 1, timeout=10), (
                "workspace did not schedule a deferred purpose pass"
            )
            deleter.join(timeout=15)
            assert not deleter.is_alive()
            assert indexer._collection.count() == 0
            assert indexer._purpose_collection.count() == 0

            blocker_release.set()
            wait_for_deferred_purpose_pass(indexer, timeout=15)
            assert indexer._purpose_pending_count == 0
            assert indexer._collection.count() == 0
            assert indexer._purpose_collection.count() == 0, (
                "deferred purpose pass resurrected a deleted chunk"
            )
        finally:
            blocker_release.set()
            indexer.close()


# ---------------------------------------------------------------------------
# Reviewer-10 P1-2: nested _operation() must track depth; close() from
# inside any nesting level defers, and exceptions unwind cleanly.
# ---------------------------------------------------------------------------

class TestNestedOperationGate:
    def test_nested_operation_keeps_owner_until_outermost_end(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        try:
            with indexer._operation():
                with indexer._operation():
                    pass
                # Inner ended, outer still live: still an owner.
                assert indexer._operation_gate.is_active_for_current_thread()
                assert indexer._operation_gate.active == 1
                assert indexer.close() is False
            assert not indexer._operation_gate.is_active_for_current_thread()
            assert indexer._operation_gate.active == 0
        finally:
            indexer.close()
        assert indexer.close() is True

    def test_begin_end_nesting_and_exception_safety(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        try:
            indexer._begin_operation()
            indexer._begin_operation()
            indexer._end_operation()
            assert indexer.close() is False  # one level still live
            indexer._end_operation()
            assert indexer._operation_gate.active == 0
            with pytest.raises(ValueError, match="boom"):
                with indexer._operation():
                    with indexer._operation():
                        raise ValueError("boom")
            assert indexer._operation_gate.active == 0
            assert not indexer._operation_gate.is_active_for_current_thread()
        finally:
            indexer.close()
        assert indexer.close() is True


# ---------------------------------------------------------------------------
# Reviewer-10 P1-3: store Chroma reads share the indexer's operation gate,
# so close() drains a blocked recall instead of closing under it.
# ---------------------------------------------------------------------------

class _BlockingQuerySpy:
    def __init__(self, inner):
        self._inner = inner
        self.entered = threading.Event()
        self.release = threading.Event()

    def query(self, *args, **kwargs):
        self.entered.set()
        assert self.release.wait(timeout=15)
        return self._inner.query(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class TestStoreReadsDrainOnClose:
    def test_close_waits_for_blocked_semantic_recall(self, tmp_path, monkeypatch):
        from agent.working_context_store import WorkingContextStore

        indexer = _make_indexer(tmp_path, monkeypatch)
        (tmp_path / "notesdb").mkdir(parents=True, exist_ok=True)
        store = WorkingContextStore(str(tmp_path / "notesdb"))
        store.attach_embedder(
            embed_fn=_DummyEmbedProvider().embed,
            embed_query_fn=_DummyEmbedProvider().embed,
            notes_chroma_client=indexer.chroma_client,
            embed_model="dummy",
            chroma_write_lock=indexer._write_lock,
            operation_gate=indexer._operation_gate,
        )
        assert store._operation_gate is indexer._operation_gate
        store.remember(str(tmp_path), "unique recall marker zebra")
        store._notes_col = _BlockingQuerySpy(store._notes_col)

        result: dict = {}

        def do_recall():
            try:
                result["notes"] = store.recall(str(tmp_path), query="zebra")
            except Exception as exc:  # noqa: BLE001 — surfaced by assertion below
                result["error"] = exc

        recall_thread = threading.Thread(target=do_recall)
        recall_thread.start()
        assert store._notes_col.entered.wait(timeout=10), "recall never reached query"
        close_thread = threading.Thread(target=lambda: result.__setitem__("closed", indexer.close()))
        close_thread.start()
        assert not _wait_until(lambda: not close_thread.is_alive(), timeout=0.6), (
            "close() returned while a store recall was blocked in query()"
        )
        store._notes_col.release.set()
        recall_thread.join(timeout=15)
        close_thread.join(timeout=15)
        assert not recall_thread.is_alive() and not close_thread.is_alive()
        assert "error" not in result, result.get("error")
        assert result.get("closed") is True
        assert any("zebra" in n.content for n in result["notes"])

    def test_close_waits_for_blocked_related_active_notes(self, tmp_path, monkeypatch):
        # _related.py's Chroma reads must register on the shared gate too:
        # a related lookup blocked inside col.query() while close() flips
        # the gate must be drained, not closed under and degraded to [].
        from agent.working_context_store import WorkingContextStore

        indexer = _make_indexer(tmp_path, monkeypatch)
        (tmp_path / "notesdb").mkdir(parents=True, exist_ok=True)
        store = WorkingContextStore(str(tmp_path / "notesdb"))
        store.attach_embedder(
            embed_fn=_DummyEmbedProvider().embed,
            embed_query_fn=_DummyEmbedProvider().embed,
            notes_chroma_client=indexer.chroma_client,
            embed_model="dummy",
            chroma_write_lock=indexer._write_lock,
            operation_gate=indexer._operation_gate,
        )
        store.remember(str(tmp_path), "related marker alpha")
        base_id = store.remember(str(tmp_path), "related marker beta")
        store._notes_col = _BlockingQuerySpy(store._notes_col)

        result: dict = {}

        def do_related():
            try:
                result["related"] = store.related_active_notes(
                    str(tmp_path), base_id, limit=5, min_similarity=-1.0
                )
            except Exception as exc:  # noqa: BLE001 — surfaced by assertion below
                result["error"] = exc

        related_thread = threading.Thread(target=do_related)
        related_thread.start()
        assert store._notes_col.entered.wait(timeout=10), "related lookup never reached query"
        assert indexer._operation_gate.active >= 1, "related lookup not registered on the gate"
        close_result: dict = {}

        def run_close():
            try:
                close_result["closed"] = indexer.close()
            except Exception as exc:  # noqa: BLE001
                close_result["error"] = exc

        close_thread = threading.Thread(target=run_close)
        close_thread.start()
        assert not _wait_until(lambda: not close_thread.is_alive(), timeout=0.6), (
            "close() returned while a related lookup was blocked in query()"
        )
        store._notes_col.release.set()
        related_thread.join(timeout=15)
        close_thread.join(timeout=15)
        assert not related_thread.is_alive() and not close_thread.is_alive()
        assert "error" not in result, result.get("error")
        assert "error" not in close_result, close_result.get("error")
        assert close_result.get("closed") is True
        # The lookup completed against the still-open client and actually
        # returned the other note, not a silently-degraded [].
        assert isinstance(result.get("related"), list)
        assert any(r["note_id"] != base_id for r in result["related"]), result["related"]


# ---------------------------------------------------------------------------
# Reviewer-10 P2-4: purpose executor workers are daemon; a timed-out close
# shuts the executor down (wait=False) so the interpreter can exit.
# ---------------------------------------------------------------------------

class TestDaemonPurposeExecutor:
    def test_purpose_executor_worker_is_daemon(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        try:
            indexer._purpose_executor.submit(lambda: None).result(timeout=10)
            workers = [t for t in threading.enumerate() if t.name.startswith("vectr-purpose")]
            assert workers, "purpose worker never started"
            assert all(t.daemon for t in workers)
            # Root cause of the hang this guards: CPython's atexit
            # _python_exit joins every thread in _threads_queues regardless
            # of daemon-ness. The custom executor must never register there.
            from concurrent.futures.thread import _threads_queues
            assert not any(t in _threads_queues for t in workers), (
                "purpose worker registered in _threads_queues — atexit join "
                "would hang interpreter exit on a stuck embed"
            )
        finally:
            indexer.close()

    def test_shutdown_wait_true_drains_queued_work(self, tmp_path, monkeypatch):
        indexer = _make_indexer(tmp_path, monkeypatch)
        done = []
        futures = [
            indexer._purpose_executor.submit(lambda i=i: done.append(i) or i * 10)
            for i in range(5)
        ]
        indexer._purpose_executor.shutdown(wait=True)
        assert [f.result(timeout=10) for f in futures] == [0, 10, 20, 30, 40]
        assert sorted(done) == list(range(5))
        assert indexer._purpose_executor._shutdown is True
        with pytest.raises(RuntimeError, match="after shutdown"):
            indexer._purpose_executor.submit(lambda: None)
        # close() on an already-shut-down executor must be a no-op, not raise.
        assert indexer.close() is True


_DAEMON_EXIT_CHILD = r"""
import sys, threading, time
sys.path.insert(0, sys.argv[1])
import agent.indexer as idxmod
from agent.indexer import CodeIndexer
import agent.indexer._core as core
core.CLOSE_DRAIN_TIMEOUT_S = 2.0
from tests.conftest import _DummyEmbedProvider
from agent.indexer import chunk_file

idxmod.get_embed_provider = lambda _m: _DummyEmbedProvider()
idx = CodeIndexer(workspace_root=sys.argv[2], db_path=sys.argv[3])
path = sys.argv[4]
with open(path, "w") as f:
    f.write("def old_fn():\n    '''PURPOSE_BLOCK doc'''\n    return 1\n")
# Body + purpose written with the dummy provider first.
assert idx.index_file(path) > 0

class BlockedPurpose(_DummyEmbedProvider):
    entered = threading.Event()
    def embed(self, texts):
        if any("PURPOSE_BLOCK" in t for t in texts):
            self.entered.set()
            time.sleep(60)  # stuck purpose worker: must not hang process exit
        return super().embed(texts)

idx._embed_provider = BlockedPurpose()
chunks = chunk_file(path)
assert chunks
# The purpose pass itself (not an index_file thread) is what blocks now.
idx._schedule_deferred_purpose_pass(chunks, governed=False)
assert BlockedPurpose.entered.wait(timeout=15), "purpose worker never reached embed"
print("purpose worker blocked in embed", flush=True)
print("purpose pending:", idx._purpose_pending_count, flush=True)
try:
    idx.close()
    print("close returned unexpectedly", flush=True)
except TimeoutError:
    print("close timed out", flush=True)
print("executor shutdown:", idx._purpose_executor._shutdown, flush=True)
"""


def test_close_timeout_then_process_exits(tmp_path):
    # The purpose worker is genuinely stuck inside embed() and close()
    # times out on the purpose drain. The child must then exit on its
    # own (daemon worker, no _threads_queues atexit join) well inside
    # the 20 s subprocess timeout — rc 124 would mean it hung.
    repo_root = str(Path(__file__).resolve().parents[1])
    proc = subprocess.run(
        [sys.executable, "-c", _DAEMON_EXIT_CHILD, repo_root,
         str(tmp_path), str(tmp_path / "chroma"), str(tmp_path / "a.py")],
        capture_output=True, text=True, timeout=20, cwd=repo_root,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "purpose worker blocked in embed" in proc.stdout, proc.stdout + proc.stderr
    assert "purpose pending: 1" in proc.stdout, proc.stdout + proc.stderr
    assert "close timed out" in proc.stdout, proc.stdout + proc.stderr
