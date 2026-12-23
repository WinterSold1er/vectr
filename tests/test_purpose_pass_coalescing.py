"""Coalescing of deferred purpose-vector passes (UPG-EMBED-CIRCUIT-BREAKER
sibling fix for the purpose-queue memory growth).

`_schedule_deferred_purpose_pass` used to submit one closure per
`index_workspace()` call, each capturing the entire `all_chunks + gap_chunks`
corpus, onto a single-worker executor with an unbounded queue. A stuck pass
therefore queued full-corpus lists without bound. The schedule must now be
latest-wins: while a pass is pending/running, new requests replace ONE
retained latest request instead of enqueueing another closure — and the
retained latest pass must still run (purpose_cache checkpointing happens
inside `_upsert_purpose_vectors` only on real completion, so a dropped
request re-detects on the next run instead of being checkpointed early).

These tests build a bare indexer via `__new__` and drive the real
`_schedule_deferred_purpose_pass` against a real single-worker executor
with a blocking `_upsert_purpose_vectors` stand-in, so the assertions are
about actual submission/call counts, not about a mocked scheduler.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from agent.indexer._core import CodeIndexer


def _bare_indexer():
    idx = CodeIndexer.__new__(CodeIndexer)
    idx._purpose_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-purpose")
    idx._purpose_pending_lock = threading.Lock()
    idx._purpose_pending_count = 0
    idx._purpose_latest_pending = None
    return idx


def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def test_consecutive_schedules_coalesce_to_one_pending_pass() -> None:
    idx = _bare_indexer()
    calls: list = []
    release = threading.Event()

    def fake_upsert(chunks, governed=False, file_mtimes=None):
        calls.append(chunks)
        if len(calls) == 1:
            release.wait(timeout=5)

    idx._upsert_purpose_vectors = fake_upsert
    try:
        first = ["first-corpus"]
        idx._schedule_deferred_purpose_pass(first, governed=False)
        assert _wait_until(lambda: len(calls) == 1), "first pass never started"

        # Four more schedules while the first is still running: none may
        # enqueue another full-corpus closure.
        latest_lists = [[f"corpus-{i}"] for i in range(4)]
        for chunks in latest_lists:
            idx._schedule_deferred_purpose_pass(chunks, governed=False)

        with idx._purpose_pending_lock:
            assert idx._purpose_pending_count == 1
        assert len(calls) == 1  # still only the first pass executing

        release.set()
        assert _wait_until(lambda: idx._purpose_pending_count == 0), "pending count never drained"

        # Exactly two real passes ran: the first and the LATEST request.
        assert len(calls) == 2
        assert calls[0] is first
        assert calls[1] is latest_lists[-1]
    finally:
        idx._purpose_executor.shutdown(wait=True)


def test_schedule_while_idle_submits_immediately() -> None:
    idx = _bare_indexer()
    calls: list = []
    idx._upsert_purpose_vectors = lambda chunks, governed=False, file_mtimes=None: calls.append(chunks)
    try:
        chunks = ["only"]
        idx._schedule_deferred_purpose_pass(chunks, governed=False)
        assert _wait_until(lambda: len(calls) == 1)
        assert calls[0] is chunks
        assert _wait_until(lambda: idx._purpose_pending_count == 0)
    finally:
        idx._purpose_executor.shutdown(wait=True)


def test_submit_failure_rolls_back_pending_count_instead_of_sticking_at_one() -> None:
    # Regression: _schedule_deferred_purpose_pass increments the count under
    # the lock, then submits outside it. If submit raises (executor shut
    # down), no closure ever runs to decrement — the count stuck at 1 and
    # purpose_vectors_pending stayed True forever, and every later schedule
    # coalesced into a slot that would never drain.
    from unittest.mock import MagicMock

    idx = _bare_indexer()
    idx._purpose_executor = MagicMock()
    idx._purpose_executor.submit.side_effect = RuntimeError(
        "cannot schedule new futures after shutdown"
    )
    idx._upsert_purpose_vectors = lambda chunks, governed=False, file_mtimes=None: None

    idx._schedule_deferred_purpose_pass(["corpus"], governed=False)  # must not raise

    with idx._purpose_pending_lock:
        assert idx._purpose_pending_count == 0
    assert idx._purpose_latest_pending is None


def test_submit_failure_after_shutdown_does_not_raise() -> None:
    idx = _bare_indexer()
    idx._upsert_purpose_vectors = lambda chunks, governed=False, file_mtimes=None: None
    try:
        idx._purpose_executor.shutdown(wait=True)  # submit now raises RuntimeError
        idx._schedule_deferred_purpose_pass(["corpus"], governed=False)
        with idx._purpose_pending_lock:
            assert idx._purpose_pending_count == 0
    finally:
        pass  # executor already shut down above


def test_coalesced_drop_is_redetected_from_purpose_cache_gap_on_next_run(
    tmp_path, monkeypatch
) -> None:
    """End-to-end recovery evidence (strongest feasible without touching the
    shared conftest): a coalesced-away purpose request is never checkpointed,
    so its only durable trace is a `purpose_cache.json` gap while the body
    (mtime_cache + body collection) is current. Simulate exactly that state
    against a REAL CodeIndexer + dummy embedder, then run an ordinary
    (no --force, no file touch) `index_workspace()` and prove the gap is
    re-detected from stored body chunks and re-dispatched, restoring the
    checkpoint — instead of only asserting internal slot bookkeeping."""
    import agent.indexer as idx_module
    import agent.indexer._core as core
    from agent.indexer import CodeIndexer
    from tests.conftest import _DummyEmbedProvider, make_py

    monkeypatch.setattr(idx_module, "get_embed_provider", lambda _m: _DummyEmbedProvider())
    monkeypatch.setattr(core, "_DUAL_VECTOR_ENABLED", True)
    monkeypatch.setattr(core, "_INDEX_GOVERNOR_DEFER_PURPOSE_PASS_ENABLED", True)

    fpath = make_py(
        tmp_path, "mod.py",
        '"""Module."""\n\n\ndef greet(name):\n    """Greet a person by name."""\n    return f"hi {name}"\n',
    )
    idx = CodeIndexer(workspace_root=str(tmp_path), db_path=str(tmp_path / "chroma"))
    try:
        idx.index_workspace()
        assert _wait_until(lambda: not idx.purpose_vectors_pending), "first pass never drained"
        cache, existed = idx._load_purpose_cache()
        assert existed and fpath in cache, "first pass must checkpoint purpose_cache"
        assert idx._purpose_collection.count() > 0

        # Simulate the dropped/coalesced request: body stays indexed, but the
        # purpose completion for this file was never checkpointed.
        cache.pop(fpath)
        idx._save_purpose_cache(cache)
        assert fpath not in idx._load_purpose_cache()[0]
        assert fpath in idx._load_mtime_cache()  # body still current

        seen: list[str] = []
        original_upsert = idx._upsert_purpose_vectors

        def counting_upsert(chunks, governed=False, file_mtimes=None):
            seen.extend({c.file_path for c in chunks})
            return original_upsert(chunks, governed=governed, file_mtimes=file_mtimes)

        idx._upsert_purpose_vectors = counting_upsert
        idx.index_workspace()  # ordinary run: no touch, no force
        assert _wait_until(
            lambda: not idx.purpose_vectors_pending and fpath in idx._load_purpose_cache()[0]
        ), "gap was not re-dispatched and checkpointed on the next run"

        assert fpath in seen, "backfill must re-fetch and re-dispatch this file's body chunks"
        assert idx._load_purpose_cache()[0][fpath] == idx._load_mtime_cache()[fpath]
    finally:
        idx.close()


def test_failed_pass_releases_slot_and_retained_latest_still_runs() -> None:
    idx = _bare_indexer()
    calls: list = []
    release = threading.Event()

    def fake_upsert(chunks, governed=False, file_mtimes=None):
        calls.append(chunks)
        if len(calls) == 1:
            release.wait(timeout=5)
            raise RuntimeError("purpose embed exploded")

    idx._upsert_purpose_vectors = fake_upsert
    try:
        idx._schedule_deferred_purpose_pass(["first"], governed=False)
        assert _wait_until(lambda: len(calls) == 1)
        retained = ["retained-latest"]
        idx._schedule_deferred_purpose_pass(retained, governed=False)
        release.set()

        assert _wait_until(lambda: len(calls) == 2), "retained pass never ran after failure"
        assert _wait_until(lambda: idx._purpose_pending_count == 0)
        assert calls[1] is retained
    finally:
        idx._purpose_executor.shutdown(wait=True)
