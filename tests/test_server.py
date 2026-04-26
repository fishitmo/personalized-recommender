"""
Tests for recsys_local/serving/server.py using FastAPI's TestClient.

The strategy is to patch ``app.router.lifespan_context`` with a lightweight
no-op that installs mock objects directly into ``srv._state``, bypassing all
network and disk dependencies:

  - No Redis connection needed
  - No MLflow / real model needed
  - A tiny 50-vector FAISS index is built in tmp_path (real VectorStore, not mock)
  - Each test gets its own isolated state via the ``client`` fixture
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

# side-effect imports so server.py module-level code succeeds
import train_two_tower as _tt  # noqa: F401
import train_ranking as _tr    # noqa: F401

from fastapi.testclient import TestClient

import recsys_local.serving.server as srv
from recsys_local.config import settings
from recsys_local.serving.server import (
    _AppState,
    app,
    FEATURE_COLS,
    ARTICLE_FEATURE_COLS,
)
from recsys_local.vector_store.faiss_store import VectorStore


# ── Mock objects ──────────────────────────────────────────────────────────────

_N_ARTICLES = 50
_DIM = 16
_RNG = np.random.default_rng(0)


class _MockQueryModel:
    """Mimics TwoTowerModel.get_user_embedding(user_feat) → Tensor(1, 16)."""

    def get_user_embedding(self, user_feat: torch.Tensor) -> torch.Tensor:
        batch = user_feat.shape[0]
        return torch.from_numpy(
            _RNG.standard_normal((batch, _DIM)).astype(np.float32)
        )

    def to(self, device):          # noqa: D401
        return self

    def eval(self):
        return self


class _MockRanker:
    """Mimics CatBoostClassifier.predict_proba(X) → ndarray(N, 2)."""

    def predict_proba(self, X: Any) -> np.ndarray:
        n = len(X)
        scores = _RNG.uniform(0.1, 0.9, size=n).astype(np.float32)
        return np.column_stack([1 - scores, scores])


class _MockOnlineStore:
    """
    Mimics OnlineFeatureStore.get_feature_vector / get_feature_vectors.
    Returns zero-filled dicts with the minimum fields the server needs.
    """

    def get_feature_vector(self, group_name: str, entity: dict) -> dict:
        if group_name == "customers":
            return {
                "age": 30.0,
                "club_member_status": "ACTIVE",
                "age_group": "26-35",
                "postal_code": "abc123",
            }
        # articles (single)
        return {col: "MockValue" for col in ARTICLE_FEATURE_COLS}

    def get_feature_vectors(self, group_name: str, entities: list[dict]) -> list[dict]:
        return [
            {col: "MockValue" for col in ARTICLE_FEATURE_COLS}
            for _ in entities
        ]

    def health(self) -> bool:
        return True


class _MockOnlineStoreRaisesKeyError(_MockOnlineStore):
    """Version of MockOnlineStore that raises KeyError for customers."""

    def get_feature_vector(self, group_name: str, entity: dict) -> dict:
        if group_name == "customers":
            raise KeyError(entity)
        return super().get_feature_vector(group_name, entity)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def _tiny_vs(tmp_path):
    """Build a real 50-vector FAISS index in tmp_path, return the VectorStore."""
    vs = VectorStore(root=tmp_path / "vectors")
    embs = _RNG.standard_normal((_N_ARTICLES, _DIM)).astype(np.float32)
    ids = [f"article_{i:04d}" for i in range(_N_ARTICLES)]
    vs.build_index(settings.ITEM_INDEX_NAME, embs, ids, metric="cosine")
    return vs


def _make_state(vs: VectorStore, online_store=None) -> _AppState:
    return _AppState(
        query_model=_MockQueryModel(),
        ranking_model=_MockRanker(),
        online_store=online_store or _MockOnlineStore(),
        vector_store=vs,
        age_mean=35.0,
        age_std=12.0,
        device=torch.device("cpu"),
        models_loaded=True,
    )


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """
    TestClient whose lifespan is replaced with a no-op that installs mock state.

    Patching ``app.router.lifespan_context`` prevents the real lifespan from
    loading MLflow models or connecting to Redis, keeping tests fully isolated.

    We also monkeypatch settings.VECTOR_STORE_ROOT to tmp_path so the tiny test
    index never overwrites the real candidate_embeddings index on disk.
    """
    monkeypatch.setattr(settings, "VECTOR_STORE_ROOT", tmp_path / "vectors")
    vs = VectorStore(root=tmp_path / "vectors")
    embs = _RNG.standard_normal((_N_ARTICLES, _DIM)).astype(np.float32)
    ids = [f"article_{i:04d}" for i in range(_N_ARTICLES)]
    vs.build_index(settings.ITEM_INDEX_NAME, embs, ids, metric="cosine")
    state = _make_state(vs)

    @asynccontextmanager
    async def _mock_lifespan(app_):
        srv._state = state
        yield
        srv._state = None

    monkeypatch.setattr(app.router, "lifespan_context", _mock_lifespan)

    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestHealth:

    def test_health_ok(self, client):
        """GET /health → 200, status=='ok', both model flags true."""
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["models_loaded"] is True
        assert body["redis_ok"] is True


class TestPredict:

    def test_predict_returns_list(self, client):
        """POST /predict with n=10 → exactly 10 recommendations."""
        r = client.post("/predict", json={"customer_id": "cust_001", "n_recommendations": 10})
        assert r.status_code == 200
        body = r.json()
        assert len(body["recommendations"]) == 10

    def test_predict_scores_sorted_descending(self, client):
        """Scores in the response must be non-increasing."""
        r = client.post("/predict", json={"customer_id": "cust_002", "n_recommendations": 20})
        assert r.status_code == 200
        scores = [rec["score"] for rec in r.json()["recommendations"]]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1], (
                f"Scores not sorted at position {i}: {scores[i]:.4f} < {scores[i+1]:.4f}"
            )

    def test_predict_rank_field_increments(self, client):
        """rank field must be 1, 2, 3, … in order."""
        r = client.post("/predict", json={"customer_id": "cust_003", "n_recommendations": 5})
        assert r.status_code == 200
        ranks = [rec["rank"] for rec in r.json()["recommendations"]]
        assert ranks == list(range(1, 6))

    @pytest.mark.parametrize("n", [1, 5, 20])
    def test_predict_n_recommendations_respected(self, client, n):
        """n_recommendations must be honoured for various sizes."""
        r = client.post("/predict", json={"customer_id": "cust_004", "n_recommendations": n})
        assert r.status_code == 200
        recs = r.json()["recommendations"]
        # FAISS index has only _N_ARTICLES=50 articles; n <= 50 is guaranteed here
        assert len(recs) == n, f"Expected {n} recs, got {len(recs)}"

    def test_predict_customer_id_in_response(self, client):
        """response.customer_id must echo the request customer_id."""
        cid = "unique_customer_xyz_42"
        r = client.post("/predict", json={"customer_id": cid, "n_recommendations": 5})
        assert r.status_code == 200
        assert r.json()["customer_id"] == cid

    def test_predict_ranker_used_in_response(self, client):
        """response.ranker_used must reflect the request ranker field."""
        r = client.post("/predict", json={"customer_id": "cust_005", "ranker": "catboost"})
        assert r.status_code == 200
        assert r.json()["ranker_used"] == "catboost"

    def test_predict_unknown_customer_returns_404(self, tmp_path, monkeypatch):
        """If online_store raises KeyError for the customer, /predict returns 404."""
        monkeypatch.setattr(settings, "VECTOR_STORE_ROOT", tmp_path / "vectors_404")
        vs = VectorStore(root=tmp_path / "vectors_404")
        embs = _RNG.standard_normal((_N_ARTICLES, _DIM)).astype(np.float32)
        ids = [f"article_{i:04d}" for i in range(_N_ARTICLES)]
        vs.build_index(settings.ITEM_INDEX_NAME, embs, ids, metric="cosine")
        state = _make_state(vs, online_store=_MockOnlineStoreRaisesKeyError())

        @asynccontextmanager
        async def _mock_lifespan(app_):
            srv._state = state
            yield
            srv._state = None

        monkeypatch.setattr(app.router, "lifespan_context", _mock_lifespan)

        with TestClient(app) as c:
            r = c.post("/predict", json={"customer_id": "ghost_customer", "n_recommendations": 5})
        assert r.status_code == 404
        assert "ghost_customer" in r.json()["detail"]
