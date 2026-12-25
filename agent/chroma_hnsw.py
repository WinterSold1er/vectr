"""Migrate existing Chroma collections to single-threaded HNSW.

``get_or_create_collection`` ignores ``metadata`` for an already-existing
collection, so the ``hnsw:num_threads=1`` creation metadata only ever
applied to collections created after d9aaa27. Stock collections (created
with the legacy default, ``num_threads=cpu_count()``) kept the unsafe
multi-threaded HNSW configuration — the Rust writer race this fix exists
to remove.

Verified against chromadb 1.5.9 (real PersistentClient probes):

* A collection created without metadata reports ``metadata is None`` and
  its stored schema carries ``hnsw.num_threads=40`` (cpu_count) — it is a
  live multi-threaded collection, NOT a collection that needs no work.
  Any non-dict / missing metadata must therefore be treated as "unknown,
  needs migration", never as already-single-threaded.
* ``collection.modify(configuration={"hnsw": {"num_threads": 1}})``
  persists ``num_threads=1`` into the collection's stored schema
  (``schema_str`` in ``chroma.sqlite3``), preserving every other HNSW
  parameter and all stored vectors.
* The public ``collection.configuration`` property does NOT reliably
  surface ``num_threads`` after a reopen (it strips the key even when
  the schema holds ``num_threads=1``), so it can only be used as a
  positive signal (``== 1`` means a configuration modify is in effect
  on this handle), never as proof of multi-threading by its absence.
  The persistent fast-path marker is the legacy metadata stamp:
  ``modify(metadata={..., "hnsw:num_threads": 1})`` (with ``hnsw:space``
  stripped — chromadb rejects re-stating the distance function). A
  collection whose legacy metadata already says ``hnsw:num_threads == 1``
  (every collection created with the current creation metadata, and
  every collection this module has migrated) needs no work.

Failure is never reported as success: a failed ``configuration`` modify
logs an error with traceback and returns ``False``; a failed metadata
stamp logs a warning and returns ``True`` only if the configuration
itself migrated (the next open will simply retry the stamp).
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _parse_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _legacy_num_threads(metadata) -> int | None:
    """``hnsw:num_threads`` from a legacy metadata dict, or None when the
    metadata is missing / not a dict / carries no parseable value. None
    means "unknown" — never "already 1"."""
    if not isinstance(metadata, dict):
        return None
    return _parse_int(metadata.get("hnsw:num_threads"))


def _configuration_num_threads(collection) -> int | None:
    """``hnsw.num_threads`` from ``collection.configuration`` when the
    property exposes it, else None. Absence is NOT evidence of a
    multi-threaded schema (see module docstring): the property strips
    the key on reload. Only a positive ``== 1`` reading is meaningful."""
    try:
        configuration = collection.configuration
    except Exception:
        return None
    try:
        hnsw = configuration.get("hnsw") if isinstance(configuration, dict) else None
        if not isinstance(hnsw, dict):
            return None
        return _parse_int(hnsw.get("num_threads"))
    except Exception:
        return None


def hnsw_num_threads(collection) -> int | None:
    """Best-effort current ``hnsw:num_threads`` for ``collection``.

    Prefers the persistent legacy metadata stamp; falls back to the
    ``configuration`` property when it exposes the key. Returns None
    when neither source reports a value (metadata ``None`` / missing /
    non-dict included) — callers must treat None as "not known to be
    single-threaded" and attempt the migration.
    """
    try:
        legacy = _legacy_num_threads(collection.metadata)
    except Exception:
        legacy = None
    if legacy is not None:
        return legacy
    return _configuration_num_threads(collection)


def _stamp_metadata(collection, *, collection_name: str = "") -> bool:
    """Record ``hnsw:num_threads=1`` in legacy metadata (fast-path marker
    for the next open), preserving every other existing metadata key.
    ``hnsw:space`` is omitted: chromadb rejects re-stating the distance
    function. Returns False (with a warning) when the stamp fails — the
    configuration migration itself may still have succeeded."""
    try:
        current = collection.metadata
    except Exception:
        current = None
    merged = {
        k: v for k, v in (current if isinstance(current, dict) else {}).items()
        if k != "hnsw:space"
    }
    merged["hnsw:num_threads"] = 1
    try:
        collection.modify(metadata=merged)
    except Exception:
        logger.warning(
            "hnsw configuration migrated for collection %r but the metadata "
            "stamp failed; the migration will be retried on next open",
            collection_name or getattr(collection, "name", "?"),
            exc_info=True,
        )
        return False
    return True


def ensure_hnsw_single_threaded(collection, *, collection_name: str = "") -> bool:
    """Migrate ``collection`` to ``hnsw:num_threads=1`` if it is not already.

    Returns True when the collection is (or is now) single-threaded, False
    when the migration could not be applied — the caller must log/act on
    False rather than assume the collection is safe.
    """
    try:
        legacy = _legacy_num_threads(collection.metadata)
    except Exception:
        legacy = None
    if legacy == 1:
        return True
    if _configuration_num_threads(collection) == 1:
        # A configuration modify is in effect on this handle but the
        # persistent metadata stamp is missing/stale — stamp it so the
        # next open takes the fast path.
        _stamp_metadata(collection, collection_name=collection_name)
        return True
    try:
        collection.modify(configuration={"hnsw": {"num_threads": 1}})
    except Exception:
        logger.error(
            "hnsw migration failed for collection %r: could not set "
            "num_threads=1; leaving the existing (multi-threaded) HNSW "
            "configuration in place",
            collection_name or getattr(collection, "name", "?"),
            exc_info=True,
        )
        return False
    _stamp_metadata(collection, collection_name=collection_name)
    return True
