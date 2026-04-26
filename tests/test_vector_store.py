"""
Tests for recsys_local/vector_store/faiss_store.py.

All tests use pytest's tmp_path fixture and monkeypatch to redirect
settings.VECTOR_STORE_ROOT to a temporary directory, so each test is
fully isolated and leaves no side-effects on disk.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys_local.config import settings
from recsys_local.vector_store.faiss_store import VectorStore


# ── shared fixture ────────────────────────────────────────────────────────────

@pytest.fixture()
def store(tmp_path, monkeypatch):
    """VectorStore rooted at a fresh tmp_path; no interaction with real data."""
    monkeypatch.setattr(settings, "VECTOR_STORE_ROOT", tmp_path / "vectors")
    return VectorStore(root=tmp_path / "vectors")


# ── helpers ───────────────────────────────────────────────────────────────────

def _random_embs(n: int, dim: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, dim)).astype(np.float32)


def _article_ids(n: int) -> list[str]:
    return [f"article_{i:04d}" for i in range(n)]


# ═════════════════════════════════════════════════════════════════════════════
# 1. cosine build + single query
# ═════════════════════════════════════════════════════════════════════════════

def test_build_and_query_cosine(store):
    """Build a cosine index with 100 vectors; query[0] must be its own top hit."""
    embs = _random_embs(100, 16)
    ids = _article_ids(100)

    store.build_index("idx", embs, ids, metric="cosine")

    results = store.query("idx", embs[0], k=5)

    assert len(results) >= 1
    assert results[0]["article_id"] == "article_0000"
    assert abs(results[0]["score"] - 1.0) < 1e-5, (
        f"Expected self-similarity ≈ 1.0, got {results[0]['score']}"
    )


# ═════════════════════════════════════════════════════════════════════════════
# 2. L2 build + query
# ═════════════════════════════════════════════════════════════════════════════

def test_build_and_query_l2(store):
    """
    Build with identity matrix 16×16; query e_3 → article '3' is the
    nearest neighbour.  L2 distance to self = 0 → score = -0.0.
    """
    dim = 16
    embs = np.eye(dim, dtype=np.float32)
    ids = [str(i) for i in range(dim)]

    store.build_index("l2_idx", embs, ids, metric="l2")

    results = store.query("l2_idx", embs[3], k=3)

    assert results[0]["article_id"] == "3"
    assert abs(results[0]["score"]) < 1e-5, (
        f"Expected near-zero L2 distance, got score={results[0]['score']}"
    )


# ═════════════════════════════════════════════════════════════════════════════
# 3. k results count
# ═════════════════════════════════════════════════════════════════════════════

def test_top_k_count(store):
    """Query k=10 must return exactly 10 results when N >= 10."""
    embs = _random_embs(200, 16)
    store.build_index("big", embs, _article_ids(200), metric="cosine")

    results = store.query("big", embs[0], k=10)

    assert len(results) == 10, f"Expected 10 results, got {len(results)}"


# ═════════════════════════════════════════════════════════════════════════════
# 4. batch_query
# ═════════════════════════════════════════════════════════════════════════════

def test_batch_query(store):
    """batch_query on 3 vectors k=5 returns list[list[dict]] of shape (3, 5)."""
    embs = _random_embs(50, 16)
    store.build_index("batch", embs, _article_ids(50), metric="cosine")

    batch_results = store.batch_query("batch", embs[:3], k=5)

    assert len(batch_results) == 3, f"Expected 3 outer lists, got {len(batch_results)}"
    for i, inner in enumerate(batch_results):
        assert len(inner) == 5, f"Query {i}: expected 5 results, got {len(inner)}"
        # Each result must be a dict with the required keys
        assert all("article_id" in r and "score" in r for r in inner)


# ═════════════════════════════════════════════════════════════════════════════
# 5. metadata persists to disk
# ═════════════════════════════════════════════════════════════════════════════

def test_metadata_persists(store):
    """metadata.json must match the values passed to build_index."""
    embs = _random_embs(30, 8)
    ids = _article_ids(30)

    store.build_index("meta_test", embs, ids, metric="cosine")
    meta = store.get_metadata("meta_test")

    assert meta["n_vectors"] == 30
    assert meta["dim"] == 8
    assert meta["metric"] == "cosine"
    assert "build_timestamp" in meta
    assert "index_type" in meta


# ═════════════════════════════════════════════════════════════════════════════
# 6. scores are sorted descending
# ═════════════════════════════════════════════════════════════════════════════

def test_scores_sorted_descending(store):
    """For any query, result scores must be non-increasing."""
    embs = _random_embs(100, 16)
    store.build_index("sorted", embs, _article_ids(100), metric="cosine")

    results = store.query("sorted", embs[5], k=20)

    scores = [r["score"] for r in results]
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1], (
            f"Scores not sorted at position {i}: {scores[i]:.4f} < {scores[i+1]:.4f}"
        )


# ═════════════════════════════════════════════════════════════════════════════
# 7. missing index raises FileNotFoundError
# ═════════════════════════════════════════════════════════════════════════════

def test_missing_index_raises(store):
    """query / get_metadata on a non-existent index must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="nonexistent_index"):
        store.query("nonexistent_index", np.zeros(16, dtype=np.float32), k=5)

    with pytest.raises(FileNotFoundError, match="nonexistent_index"):
        store.get_metadata("nonexistent_index")


# ═════════════════════════════════════════════════════════════════════════════
# 8. delete_index removes the directory
# ═════════════════════════════════════════════════════════════════════════════

def test_delete_index(store, tmp_path):
    """After delete_index, the index directory must not exist."""
    embs = _random_embs(20, 16)
    store.build_index("to_delete", embs, _article_ids(20), metric="cosine")

    idx_dir = tmp_path / "vectors" / "to_delete"
    assert idx_dir.exists(), "Index directory should exist before deletion"
    assert "to_delete" in store.list_indexes()

    store.delete_index("to_delete")

    assert not idx_dir.exists(), "Index directory should be gone after deletion"
    assert "to_delete" not in store.list_indexes()
