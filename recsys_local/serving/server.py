"""
FastAPI inference server — local replacement for the Hopsworks KServe deployments.

Original Hopsworks stack (two separate KServe microservices):
  1. recsys/inference/ranking_transformer.py  — query transformer + candidate retrieval
  2. recsys/inference/ranking_predictor.py    — CatBoost scorer
  Both deployed via recsys/hopsworks_integration/ranking_serving.py

Here both stages run inside a single FastAPI process.

4-stage inference pipeline
--------------------------
  Stage 1  Retrieval
    Redis  -> customer features (age, club_member_status)
    current date -> month_sin, month_cos
    PyTorch user tower -> 16-dim query embedding
    FAISS -> top-500 candidate article_ids by cosine similarity

  Stage 2  Filtering
    Keep top-100 candidates (mirrors k=100 in ranking_transformer.preprocess)

  Stage 3  Ranking
    Redis  -> article features for each candidate
    CatBoost predict_proba -> relevance score per article

  Stage 4  Re-rank + clip
    Sort by score descending, return top-N

Usage
-----
  uv run python -m uvicorn recsys_local.serving.server:app --reload
  curl http://localhost:8000/health
  curl -X POST http://localhost:8000/predict \\
       -H "Content-Type: application/json" \\
       -d '{"customer_id": "abc123", "n_recommendations": 10}'
"""

from __future__ import annotations

import math
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# scripts/ must be on path so mlflow can deserialise the TwoTowerModel class
_SCRIPTS = str(ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, status
from loguru import logger
from pydantic import BaseModel, Field

# Side-effect imports: make model classes importable for mlflow deserialisation
import train_two_tower as _tt  # noqa: F401
import train_ranking as _tr    # noqa: F401

from recsys_local.config import settings
from recsys_local.feature_store.online import OnlineFeatureStore
from recsys_local.model_registry import ModelRegistry
from recsys_local.vector_store import VectorStore

# ── constants shared with training scripts ────────────────────────────────────

FEATURE_COLS: list[str]         = _tr.FEATURE_COLS
ARTICLE_FEATURE_COLS: list[str] = _tr.ARTICLE_FEATURE_COLS
RETRIEVAL_K: int                = 500   # FAISS candidates fetched
RANKING_K: int                  = 100   # top-K passed to CatBoost


# ── Pydantic models ───────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    customer_id: str
    n_recommendations: int = Field(default=20, ge=1, le=200)
    ranker: str = Field(default="catboost")


class ArticleRecommendation(BaseModel):
    article_id: str
    score: float
    rank: int


class PredictResponse(BaseModel):
    customer_id: str
    recommendations: list[ArticleRecommendation]
    ranker_used: str


# ── App state ─────────────────────────────────────────────────────────────────

@dataclass
class _AppState:
    """
    Holds every resource loaded at startup.

    Hopsworks equivalent
    --------------------
    The __init__ methods in ranking_transformer.Transformer and
    query_transformer.Transformer each hold their own Hopsworks client handles
    (feature views, model registry references, deployment handles).
    A single shared _AppState replaces all of them.
    """
    query_model: Any              # TwoTowerModel (PyTorch)
    ranking_model: Any            # CatBoostClassifier
    online_store: OnlineFeatureStore
    vector_store: VectorStore
    age_mean: float
    age_std: float
    device: torch.device
    models_loaded: bool = field(default=False)


_state: _AppState | None = None


# ── lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load all models and stores once at startup; release on shutdown.

    Hopsworks equivalent
    --------------------
    ranking_transformer.Transformer.__init__() calls hopsworks.login(),
    retrieves feature views, and loads the ranking model from the registry.
    query_transformer.Transformer.__init__() does the same for the query side.
    Here a single lifespan replaces both constructors.
    """
    global _state

    logger.info("Starting up inference server ...")
    t0 = time.time()

    registry = ModelRegistry()

    # Two-Tower query model
    logger.info(f"  Loading '{settings.QUERY_MODEL_NAME}' from MLflow ...")
    query_model: Any = registry.load_torch_model(settings.QUERY_MODEL_NAME)
    query_model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    query_model = query_model.to(device)

    # CatBoost ranking model
    logger.info(f"  Loading '{settings.RANKING_MODEL_NAME}' from MLflow ...")
    ranking_model: Any = registry.load_sklearn_model(settings.RANKING_MODEL_NAME)

    # Online store (Redis)
    logger.info("  Connecting to Redis ...")
    try:
        online_store = OnlineFeatureStore()
    except ConnectionError as exc:
        logger.error(f"Redis not reachable: {exc}")
        raise

    # Vector store (FAISS)
    logger.info("  Loading FAISS vector store ...")
    vector_store = VectorStore()
    if settings.ITEM_INDEX_NAME not in vector_store.list_indexes():
        raise FileNotFoundError(
            f"FAISS index '{settings.ITEM_INDEX_NAME}' not found. "
            "Run: make create-embeddings"
        )

    # Age normalisation stats from training data
    # Must match the z-score applied in InteractionDataset (train_two_tower.py)
    train_path = (
        settings.OFFLINE_STORE_ROOT
        / "feature_views" / "retrieval" / "v1" / "train_X.parquet"
    )
    if train_path.exists():
        age_series = pd.read_parquet(train_path, columns=["age"])["age"]
        age_mean = float(age_series.mean())
        age_std  = float(age_series.std()) + 1e-8
    else:
        age_mean, age_std = 37.6, 14.5   # H&M dataset-level fallback

    _state = _AppState(
        query_model=query_model,
        ranking_model=ranking_model,
        online_store=online_store,
        vector_store=vector_store,
        age_mean=age_mean,
        age_std=age_std,
        device=device,
        models_loaded=True,
    )

    logger.info(
        f"Server ready  (device={device}, age_mean={age_mean:.1f}, "
        f"startup={time.time()-t0:.1f}s)"
    )
    yield

    logger.info("Shutting down inference server.")
    _state = None


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Personalized Recommender — Local Inference Server",
    description=(
        "Local replacement for Hopsworks KServe deployments. "
        "Implements the same 4-stage retrieval -> ranking pipeline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── GET /health ───────────────────────────────────────────────────────────────

@app.get("/health", summary="Health check")
def health() -> dict:
    """
    Return server health, model load status, and Redis connectivity.

    Hopsworks equivalent
    --------------------
    GET /v2/health/ready  (KServe standard liveness/readiness endpoint)
    """
    redis_ok = False
    if _state is not None:
        try:
            redis_ok = _state.online_store.health()
        except Exception:
            pass

    faiss_ok = (
        _state is not None
        and settings.ITEM_INDEX_NAME in _state.vector_store.list_indexes()
    )

    return {
        "status": "ok" if (_state and _state.models_loaded and redis_ok) else "degraded",
        "models_loaded": _state.models_loaded if _state else False,
        "redis_ok": redis_ok,
        "faiss_index_ok": faiss_ok,
        "device": str(_state.device) if _state else "unknown",
    }


# ── POST /predict ─────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse, summary="Generate recommendations")
def predict(req: PredictRequest) -> PredictResponse:
    """
    Full 4-stage recommendation pipeline for one customer.

    Hopsworks equivalent
    --------------------
    Combines:
      query_transformer.Transformer.preprocess()   — stages 1-2
      ranking_transformer.Transformer.preprocess() — stage 3 setup
      ranking_predictor.Predict.predict()          — stage 3 scoring
      ranking_transformer.Transformer.postprocess()— stage 4
    All four KServe calls collapsed into one synchronous HTTP handler.
    """
    if _state is None or not _state.models_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded — server is starting up",
        )

    t_req = time.time()

    query_emb = _compute_user_embedding(req.customer_id)
    candidates = _retrieve_candidates(query_emb)
    ranked_pairs = _rank_candidates(req.customer_id, candidates)
    top = ranked_pairs[: req.n_recommendations]

    recommendations = [
        ArticleRecommendation(article_id=aid, score=float(sc), rank=i + 1)
        for i, (aid, sc) in enumerate(top)
    ]

    logger.debug(
        f"predict  customer={req.customer_id[:16]}...  "
        f"candidates={len(candidates)}  ranked={len(ranked_pairs)}  "
        f"returned={len(recommendations)}  "
        f"latency={1000*(time.time()-t_req):.1f}ms"
    )

    return PredictResponse(
        customer_id=req.customer_id,
        recommendations=recommendations,
        ranker_used=req.ranker,
    )


# ── Pipeline stages ───────────────────────────────────────────────────────────

def _compute_user_embedding(customer_id: str) -> np.ndarray:
    """
    Fetch customer features from Redis, build the 4-dim user feature vector,
    and pass it through the query tower to produce a 16-dim query embedding.

    User feature vector layout (must match InteractionDataset in train_two_tower.py):
        index 0  age_norm        z-score normalised age
        index 1  month_sin       sin(month * 2pi/12) from current date
        index 2  month_cos       cos(month * 2pi/12) from current date
        index 3  club_active     1.0 if club_member_status=="ACTIVE" else 0.0

    Hopsworks equivalent
    --------------------
    # ranking_transformer.py lines 56-76
    customer_features = self.customer_fv.get_feature_vector({"customer_id": id})
    inputs["age"] = customer_features.age.values[0]
    feature_vector = self.ranking_fv._batch_scoring_server.compute_on_demand_features(
        feature_vectors=pd.DataFrame([inputs]), request_parameters={"month": month}
    )  # computes month_sin / month_cos via Hopsworks on-demand UDFs
    """
    try:
        feats = _state.online_store.get_feature_vector(
            "customers", {"customer_id": customer_id}
        )
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"customer_id '{customer_id}' not found in online store. "
                "Have you run the feature pipeline?"
            ),
        )

    age: float       = float(feats["age"])
    club_active: float = 1.0 if feats.get("club_member_status") == "ACTIVE" else 0.0

    month = datetime.now().month
    C = 2.0 * math.pi / 12.0
    month_sin = math.sin(month * C)
    month_cos = math.cos(month * C)

    age_norm = (age - _state.age_mean) / _state.age_std

    user_feat = torch.tensor(
        [[age_norm, month_sin, month_cos, club_active]],
        dtype=torch.float32,
    ).to(_state.device)

    with torch.no_grad():
        query_emb = _state.query_model.get_user_embedding(user_feat)

    return query_emb.squeeze(0).cpu().numpy()   # (16,)


def _retrieve_candidates(query_emb: np.ndarray) -> list[dict]:
    """
    Run ANN search in the FAISS index; return up to RANKING_K candidates.

    Returns
    -------
    list[{"article_id": str, "score": float}] sorted by cosine score desc.

    Hopsworks equivalent
    --------------------
    # ranking_transformer.py lines 67-83
    neighbors = self.candidate_index.find_neighbors(inputs["query_emb"], k=100)
    item_id_list = [id for id in neighbors if id not in already_bought_ids]
    """
    results = _state.vector_store.query(
        settings.ITEM_INDEX_NAME,
        query_emb,
        k=RETRIEVAL_K,
    )
    return results[:RANKING_K]


def _rank_candidates(
    customer_id: str,
    candidates: list[dict],
) -> list[tuple[str, float]]:
    """
    Fetch article features from Redis, build the 14-column ranking feature
    matrix, score with CatBoost, and return (article_id, score) pairs sorted
    by score descending.

    Feature matrix column order (FEATURE_COLS, 14 columns):
        age  |  product_type_name ... garment_group_name  |  month_sin  month_cos

    Hopsworks equivalent
    --------------------
    # ranking_transformer.py lines 85-130
    articles_data = [self.articles_fv.get_feature_vector({"article_id": id}) for id in ids]
    ranking_model_inputs["age"]       = customer_features.age.values[0]
    ranking_model_inputs["month_sin"] = inputs["month_sin"]
    ranking_model_inputs["month_cos"] = inputs["month_cos"]
    ranking_model_inputs = ranking_model_inputs[self.ranking_model_feature_names]

    # ranking_predictor.py
    scores = self.model.predict_proba(features)[:,1]

    # ranking_transformer.postprocess
    ranking = sorted(zip(scores, article_ids), reverse=True)
    """
    if not candidates:
        return []

    # Customer context (age + current-date cyclical features)
    try:
        cust_feats = _state.online_store.get_feature_vector(
            "customers", {"customer_id": customer_id}
        )
        age: float = float(cust_feats["age"])
    except KeyError:
        age = _state.age_mean

    month = datetime.now().month
    C = 2.0 * math.pi / 12.0
    month_sin = math.sin(month * C)
    month_cos = math.cos(month * C)

    # Batch-fetch article features from Redis in one pipeline call
    article_ids = [c["article_id"] for c in candidates]
    entities    = [{"article_id": aid} for aid in article_ids]
    art_feature_dicts = _state.online_store.get_feature_vectors("articles", entities)

    # Build ranking feature matrix
    rows: list[dict] = []
    valid_ids: list[str] = []

    for aid, art_feats in zip(article_ids, art_feature_dicts):
        if not art_feats:
            continue   # article not in Redis; appended as fallback below
        row = {"age": age}
        for col in ARTICLE_FEATURE_COLS:
            row[col] = art_feats.get(col, "")
        row["month_sin"] = month_sin
        row["month_cos"] = month_cos
        rows.append(row)
        valid_ids.append(aid)

    if not rows:
        logger.warning("No article features in Redis — falling back to retrieval order")
        return [(c["article_id"], float(c["score"])) for c in candidates]

    X = pd.DataFrame(rows, columns=FEATURE_COLS)
    ranking_scores: np.ndarray = _state.ranking_model.predict_proba(X)[:, 1]

    ranked = sorted(
        zip(valid_ids, ranking_scores.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )

    # Append any articles missing from Redis at the end (retrieval-score order)
    ranked_set = {aid for aid, _ in ranked}
    fallback = [
        (c["article_id"], float(c["score"]))
        for c in candidates
        if c["article_id"] not in ranked_set
    ]
    return ranked + fallback


# ── dev server ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn  # noqa: PLC0415

    uvicorn.run(
        "recsys_local.serving.server:app",
        host=settings.SERVER_HOST,
        port=settings.SERVER_PORT,
        reload=False,
        log_level="info",
    )
