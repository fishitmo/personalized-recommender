"""
Candidate embedding pipeline — local replacement for notebook
  4_ip_computing_item_embeddings.ipynb

What this script does
---------------------
1. Loads the trained Two-Tower model from the MLflow registry.
2. Loads all articles (article_id + SentenceTransformer embeddings) from the
   offline feature store.
3. Runs every article through the item tower (model.get_item_embedding) in
   batches of 1024, collecting 16-dim candidate embeddings.
4. Builds a FAISS index (IVF for the full 105 K catalogue, Flat for smaller sets).
5. Runs a sanity-check query: the first article should be its own nearest neighbour.
6. Prints a summary.

Data flow
---------
  articles FG → embeddings col (384-dim, SentenceTransformer)
                 └─ item tower ─→ candidate embeddings (16-dim)
                                   └─ FAISS index

  At inference (ranking_transformer / serving/server.py):
    user_emb   = model.get_user_embedding(user_features)          # 16-dim query
    candidates = vstore.query(ITEM_INDEX_NAME, user_emb, k=100)  # ANN lookup
    → list[{"article_id": "...", "score": float}]

Hopsworks equivalent
--------------------
  # notebook 4_ip_computing_item_embeddings.ipynb

  candidate_model, candidate_features = HopsworksCandidateModel.download(mr)

  item_df         = features.embeddings.preprocess(train_df, candidate_features)
  embeddings_df   = features.embeddings.embed(item_df, candidate_model)

  candidate_embeddings_fg = feature_store.create_candidate_embeddings_feature_group(
      fs=fs, df=embeddings_df, online_enabled=True
  )
  # ↑ This also builds an EmbeddingIndex inside Hopsworks (Lucene-based ANN).

  feature_view = feature_store.create_candidate_embeddings_feature_view(fs, fg)
  # Later at inference:
  neighbors = candidate_index.find_neighbors(query_emb, k=100)

Usage
-----
  uv run python scripts/create_embeddings.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Add scripts/ so mlflow can re-import TwoTowerModel when deserialising
_SCRIPTS = str(Path(__file__).parent)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

# Side-effect import: ensures TwoTowerModel is importable when mlflow
# deserialises the cloudpickle-saved model object.
import train_two_tower as _tt  # noqa: F401

import numpy as np
import torch
from loguru import logger

from recsys_local.config import settings
from recsys_local.feature_store.offline import OfflineFeatureStore
from recsys_local.model_registry import ModelRegistry
from recsys_local.vector_store import VectorStore

BATCH_SIZE = 1024


# ── helpers ───────────────────────────────────────────────────────────────────


def _load_model(registry: ModelRegistry) -> _tt.TwoTowerModel:
    """
    Load the Two-Tower model from the MLflow registry.

    We use the full TwoTowerModel (not just the item tower) because it was
    saved as a single unit.  Only model.get_item_embedding() is called here.

    Hopsworks equivalent
    --------------------
    candidate_model, candidate_features = (
        HopsworksCandidateModel.download(mr=mr)
    )
    # Hopsworks downloads a TF SavedModel of the candidate tower only.
    # Here we load the full PyTorch TwoTowerModel and call its item tower.
    """
    logger.info(
        f"Loading '{settings.QUERY_MODEL_NAME}' from MLflow "
        f"({settings.MLFLOW_TRACKING_URI}) …"
    )
    t0 = time.time()
    model = registry.load_torch_model(settings.QUERY_MODEL_NAME)
    model.eval()
    logger.info(
        f"  Loaded TwoTowerModel  "
        f"item_dim={model.item_dim}  embedding_dim={model.embedding_dim}  "
        f"({time.time()-t0:.1f}s)"
    )
    return model


def _load_articles(offline: OfflineFeatureStore) -> tuple[list[str], np.ndarray]:
    """
    Return (article_ids, emb_matrix) from the offline feature store.

    article_ids  — list of str, length N
    emb_matrix   — float32 numpy array, shape (N, 384)

    Hopsworks equivalent
    --------------------
    feature_view = fs.get_feature_view(name="retrieval", version=1)
    train_df, val_df, test_df, _, _, _ = feature_view.train_validation_test_split(...)
    item_df = features.embeddings.preprocess(train_df, candidate_features)
    # ↑ Hopsworks uses only the articles seen in training; we use all 105 K.
    """
    logger.info("Loading articles + SentenceTransformer embeddings from offline store …")
    t0 = time.time()
    articles_fg = offline.get_feature_group("articles", version=1)
    art_df = articles_fg.read(columns=["article_id", "embeddings"])

    article_ids: list[str] = art_df["article_id"].astype(str).tolist()
    emb_matrix: np.ndarray = np.stack(
        art_df["embeddings"].tolist()
    ).astype(np.float32)

    logger.info(
        f"  articles: {len(article_ids):,} rows  "
        f"input_emb_dim={emb_matrix.shape[1]}  ({time.time()-t0:.1f}s)"
    )
    return article_ids, emb_matrix


def _generate_embeddings(
    model: _tt.TwoTowerModel,
    raw_embs: np.ndarray,
) -> np.ndarray:
    """
    Run every article through the item tower in batches.

    Parameters
    ----------
    model:
        Trained TwoTowerModel.  Only the item_tower is used.
    raw_embs:
        SentenceTransformer embeddings, shape (N, 384).

    Returns
    -------
    np.ndarray of shape (N, embedding_dim=16), dtype float32.

    Hopsworks equivalent
    --------------------
    embeddings_df = features.embeddings.embed(
        df=item_df, candidate_model=candidate_model
    )
    # candidate_model is a TF SavedModel; here we use the PyTorch item tower.
    """
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model = model.to(device)
    n = len(raw_embs)

    logger.info(
        f"Generating {settings.TWO_TOWER_MODEL_EMBEDDING_SIZE}-dim candidate embeddings "
        f"on {device}  (N={n:,}, batch={BATCH_SIZE}) …"
    )
    t0 = time.time()
    chunks: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n, BATCH_SIZE):
            batch = torch.from_numpy(raw_embs[start : start + BATCH_SIZE]).to(device)
            out = model.get_item_embedding(batch)
            chunks.append(out.cpu().numpy())

            if (start // BATCH_SIZE) % 20 == 0:
                done = min(start + BATCH_SIZE, n)
                logger.debug(f"  {done:>6,}/{n:,}  ({done/n*100:.1f}%)")

    embeddings = np.concatenate(chunks, axis=0).astype(np.float32)
    logger.info(
        f"  Done: shape={embeddings.shape}  dtype={embeddings.dtype}  "
        f"({time.time()-t0:.1f}s)"
    )
    return embeddings


def _sanity_check(
    vstore: VectorStore,
    index_name: str,
    raw_embs: np.ndarray,
    candidate_embs: np.ndarray,
    article_ids: list[str],
) -> None:
    """
    Query the index with the first article's own embedding.

    The top result must be the article itself (score ≈ 1.0 for cosine).
    Raises AssertionError on failure so `make create-embeddings` fails loudly.
    """
    logger.info("Sanity check: querying index with embedding[0] …")

    # Use the candidate embedding (not the raw SentenceTransformer one)
    q = candidate_embs[0]
    results = vstore.query(index_name, q, k=5)

    top_id = results[0]["article_id"]
    top_score = results[0]["score"]
    expected = article_ids[0]

    logger.info(f"  Top-5 results: {[r['article_id'] for r in results]}")
    logger.info(f"  Top-1: article_id={top_id}  score={top_score:.4f}")

    assert top_id == expected, (
        f"Sanity check FAILED: expected article_id={expected} at rank 1, "
        f"got {top_id}. The index may be corrupt or article ordering changed."
    )
    assert top_score > 0.99, (
        f"Sanity check FAILED: self-similarity score={top_score:.6f}, expected > 0.99."
    )
    logger.info("  Sanity check passed.")


# ── entry point ───────────────────────────────────────────────────────────────


def run() -> None:
    start = time.time()
    offline = OfflineFeatureStore()
    registry = ModelRegistry()
    vstore = VectorStore()

    # ── Step 1: Load trained model ────────────────────────────────────────────
    logger.info("Step 1/5 — Loading Two-Tower model from MLflow registry")
    model = _load_model(registry)

    # ── Step 2: Load articles ─────────────────────────────────────────────────
    logger.info("Step 2/5 — Loading articles feature group")
    article_ids, raw_embs = _load_articles(offline)

    # ── Step 3: Generate 16-dim candidate embeddings ──────────────────────────
    logger.info("Step 3/5 — Generating item tower embeddings")
    candidate_embs = _generate_embeddings(model, raw_embs)

    # ── Step 4: Build FAISS index ─────────────────────────────────────────────
    n = len(article_ids)
    use_ivf = n > 50_000
    logger.info(
        f"Step 4/5 — Building FAISS index  "
        f"(index_name={settings.ITEM_INDEX_NAME}, "
        f"use_ivf={use_ivf} [N={n:,}])"
    )
    vstore.build_index(
        index_name=settings.ITEM_INDEX_NAME,
        embeddings=candidate_embs,
        article_ids=article_ids,
        metric="cosine",
        use_ivf=use_ivf,
    )

    # ── Step 5: Sanity check ──────────────────────────────────────────────────
    logger.info("Step 5/5 — Running sanity check query")
    _sanity_check(vstore, settings.ITEM_INDEX_NAME, raw_embs, candidate_embs, article_ids)

    # ── Summary ───────────────────────────────────────────────────────────────
    meta = vstore.get_metadata(settings.ITEM_INDEX_NAME)
    index_path = (
        settings.VECTOR_STORE_ROOT / settings.ITEM_INDEX_NAME / "index.faiss"
    )
    elapsed = time.time() - start

    logger.info("=" * 60)
    logger.info("Embedding pipeline complete")
    logger.info(f"  Total time    : {elapsed:.1f}s ({elapsed/60:.1f} min)")
    logger.info(f"  Articles      : {meta['n_vectors']:,}")
    logger.info(f"  Embedding dim : {meta['dim']}")
    logger.info(f"  FAISS type    : {meta['index_type']}")
    logger.info(f"  Metric        : {meta['metric']}")
    logger.info(f"  Index path    : {index_path}")
    logger.info("")
    logger.info(f"Next step → make start-server")
    logger.info("=" * 60)


if __name__ == "__main__":
    run()
