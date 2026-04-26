"""
Two-tower retrieval model training — local replacement for notebook
  2_tp_training_retrieval_model.ipynb

Architecture (PyTorch)
----------------------
  UserTower:  Linear(user_dim, 64) → ReLU → BatchNorm1d(64) → Linear(64, embedding_dim)
  ItemTower:  Linear(item_dim, 64) → ReLU → BatchNorm1d(64) → Linear(64, embedding_dim)

Both towers project their inputs into the same embedding_dim-dimensional space
(embedding_dim=16 by default, controlled by TWO_TOWER_MODEL_EMBEDDING_SIZE).

Feature encoding
----------------
  User features  (user_dim=4):
    age_norm       — z-score normalised age (float32)
    month_sin      — sin(month * 2π/12), already in [−1, 1]
    month_cos      — cos(month * 2π/12), already in [−1, 1]
    club_active    — 1.0 if club_member_status=="ACTIVE" else 0.0

  Item features  (item_dim=384):
    embeddings     — 384-dim SentenceTransformer (all-MiniLM-L6-v2) vector
                     from the articles feature group

Training
--------
  Triplet cosine contrastive loss:
    loss = mean(max(0, MARGIN − cos_sim(u, pos) + cos_sim(u, neg)))
  Adam(lr=TWO_TOWER_LEARNING_RATE, weight_decay=TWO_TOWER_WEIGHT_DECAY)
  StepLR(step_size=3, gamma=0.5)

Data sources
------------
  Offline feature store (written by scripts/run_feature_pipeline.py):
    • customers feature group  → age, club_member_status
    • articles feature group   → article_id, embeddings (384-dim)
    • retrieval feature view   → train_X.parquet  (positive pairs + context)
                                 val_X.parquet    (validation split)

  Note: the feature view is named "retrieval" in the local stack; the
  Hopsworks equivalent is called "retrieval" too (feature_store.create_retrieval_feature_view).

After training
--------------
  Both towers are saved under a single nn.Module to the MLflow model registry:
    registry.save_torch_model(model, settings.QUERY_MODEL_NAME, metrics=..., params=...)

Hopsworks equivalent
--------------------
  training.two_tower.TwoTowerTrainer(dataset, model).train(train_ds, val_ds)
  hopsworks_integration.two_tower_serving.HopsworksQueryModel.register(mr, ...)
  hopsworks_integration.two_tower_serving.HopsworksCandidateModel.register(mr, ...)

Usage
-----
  uv run python scripts/train_two_tower.py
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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader, Dataset

from recsys_local.config import settings
from recsys_local.feature_store.offline import OfflineFeatureStore

# ── constants ─────────────────────────────────────────────────────────────────

USER_DIM = 4    # age_norm, month_sin, month_cos, club_active
ITEM_DIM = 384  # all-MiniLM-L6-v2 SentenceTransformer dimension
TRIPLET_MARGIN = 0.3

# ── Model ─────────────────────────────────────────────────────────────────────


class UserTower(nn.Module):
    """
    Maps a user feature vector to a dense embedding.

    Hopsworks equivalent: QueryTower in recsys/training/two_tower.py
    (TF: StringLookup + Embedding + Normalization + Dense layers).
    Here we work with pre-computed numeric features, so the lookup layers
    are replaced by a plain feedforward network.
    """

    def __init__(self, user_dim: int = USER_DIM, embedding_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(user_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def get_user_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return the embedding for a batch of user feature vectors.

        Hopsworks equivalent: QueryModelModule.compute_embedding(instances)
        """
        return self.forward(x)


class ItemTower(nn.Module):
    """
    Maps an item feature vector (SentenceTransformer embedding) to a dense embedding.

    Hopsworks equivalent: ItemTower in recsys/training/two_tower.py
    (TF: StringLookup + one-hot + Dense layers).
    Here we use the pre-computed 384-dim description embedding as the sole input.
    """

    def __init__(self, item_dim: int = ITEM_DIM, embedding_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(item_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def get_item_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return the embedding for a batch of item feature vectors.

        Hopsworks equivalent: ItemTower.call(inputs)
        """
        return self.forward(x)


class TwoTowerModel(nn.Module):
    """
    Combined two-tower retrieval model.

    user_tower and item_tower project their respective inputs into the same
    embedding_dim-dimensional space, enabling dot-product or cosine-similarity
    retrieval at inference time.

    Hopsworks equivalent: TwoTowerModel in recsys/training/two_tower.py
    """

    def __init__(
        self,
        user_dim: int = USER_DIM,
        item_dim: int = ITEM_DIM,
        embedding_dim: int = settings.TWO_TOWER_MODEL_EMBEDDING_SIZE,
    ) -> None:
        super().__init__()
        self.user_tower = UserTower(user_dim, embedding_dim)
        self.item_tower = ItemTower(item_dim, embedding_dim)
        self.embedding_dim = embedding_dim
        self.user_dim = user_dim
        self.item_dim = item_dim

    def forward(
        self,
        user_features: torch.Tensor,
        item_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (user_embedding, item_embedding) for a batch."""
        return self.user_tower(user_features), self.item_tower(item_features)

    def get_user_embedding(self, user_features: torch.Tensor) -> torch.Tensor:
        """
        Embed a batch of user feature vectors.

        Hopsworks equivalent
        --------------------
        query_module.compute_embedding(instances)["query_emb"]
        """
        return self.user_tower.get_user_embedding(user_features)

    def get_item_embedding(self, item_features: torch.Tensor) -> torch.Tensor:
        """
        Embed a batch of item feature vectors.

        Hopsworks equivalent
        --------------------
        item_model(inputs)  # ItemTower TF call
        """
        return self.item_tower.get_item_embedding(item_features)


# ── Dataset ───────────────────────────────────────────────────────────────────


class InteractionDataset(Dataset):
    """
    PyTorch Dataset that yields (user_features, pos_item_emb, neg_item_emb) triplets.

    Positive item:  the article the customer bought (from train_X.parquet).
    Negative item:  a randomly pre-sampled article from the full catalogue.

    Hopsworks equivalent
    --------------------
    TwoTowerDataset.get_train_val_split() in recsys/training/two_tower.py
    which wraps Hopsworks Feature View data into tf.data.Dataset objects.
    Here we read Parquet directly from the offline feature store.
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        emb_matrix: np.ndarray,
        art_id_to_idx: dict[str, int],
        age_mean: float,
        age_std: float,
        seed: int = 42,
    ) -> None:
        """
        Parameters
        ----------
        train_df:
            Rows from train_X.parquet.  Required columns:
            article_id, age, month_sin, month_cos, club_member_status.
        emb_matrix:
            Float32 array of shape (n_articles, ITEM_DIM) with all article embeddings
            stacked in the same order as art_id_to_idx.
        art_id_to_idx:
            Maps article_id (str) → row index in emb_matrix.
        age_mean, age_std:
            Dataset-level statistics for z-score normalising age.
        seed:
            Random seed for pre-generating negative sample indices.
        """
        valid_mask = train_df["article_id"].astype(str).isin(art_id_to_idx)
        dropped = (~valid_mask).sum()
        if dropped:
            logger.warning(
                f"Dropped {dropped:,} rows with no article embedding "
                f"(article not in catalogue)"
            )
        self.df = train_df[valid_mask].reset_index(drop=True)

        self.emb_matrix = emb_matrix
        self.art_id_to_idx = art_id_to_idx
        self.n_articles = len(art_id_to_idx)

        # Pre-compute normalised user features for the full dataset (fast access)
        age_vals = self.df["age"].values.astype(np.float32)
        self._age_norm = ((age_vals - age_mean) / age_std).astype(np.float32)
        self._month_sin = self.df["month_sin"].values.astype(np.float32)
        self._month_cos = self.df["month_cos"].values.astype(np.float32)
        self._club_active = (
            self.df["club_member_status"].values == "ACTIVE"
        ).astype(np.float32)

        # Pre-generate negative sample indices (deterministic, avoids DataLoader race)
        rng = np.random.default_rng(seed)
        pos_indices = np.array(
            [art_id_to_idx.get(str(aid), 0) for aid in self.df["article_id"]],
            dtype=np.int64,
        )
        neg_indices = rng.integers(0, self.n_articles, size=len(self.df))
        # Ensure negatives differ from positives (shift by 1 on collision)
        collision = neg_indices == pos_indices
        neg_indices[collision] = (neg_indices[collision] + 1) % self.n_articles
        self._pos_indices = pos_indices
        self._neg_indices = neg_indices

        logger.info(
            f"InteractionDataset: {len(self.df):,} positive pairs, "
            f"{self.n_articles:,} articles in catalogue"
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user_feat = np.array(
            [
                self._age_norm[idx],
                self._month_sin[idx],
                self._month_cos[idx],
                self._club_active[idx],
            ],
            dtype=np.float32,
        )
        pos_emb = self.emb_matrix[self._pos_indices[idx]]
        neg_emb = self.emb_matrix[self._neg_indices[idx]]

        return (
            torch.from_numpy(user_feat),
            torch.from_numpy(pos_emb),
            torch.from_numpy(neg_emb),
        )


# ── Data loading ──────────────────────────────────────────────────────────────


def _load_article_embeddings(
    offline: OfflineFeatureStore,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Load all article embeddings from the offline feature store.

    Returns
    -------
    emb_matrix : np.ndarray of shape (n_articles, ITEM_DIM), float32
    art_id_to_idx : dict mapping article_id (str) → row index in emb_matrix
    """
    logger.info("Loading article embeddings from feature store …")
    t0 = time.time()
    articles_fg = offline.get_feature_group("articles", version=1)
    art_df = articles_fg.read(columns=["article_id", "embeddings"])
    art_ids = art_df["article_id"].astype(str).tolist()
    emb_lists = art_df["embeddings"].tolist()

    # Stack into a contiguous float32 matrix for fast indexing
    emb_matrix = np.array(emb_lists, dtype=np.float32)  # (N, 384)
    art_id_to_idx = {aid: i for i, aid in enumerate(art_ids)}

    logger.info(
        f"  Loaded {len(art_ids):,} article embeddings "
        f"(shape={emb_matrix.shape}, dtype={emb_matrix.dtype})  "
        f"({time.time()-t0:.1f}s)"
    )
    return emb_matrix, art_id_to_idx


def _load_train_val(
    fv_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train_X.parquet and val_X.parquet from the retrieval feature view directory."""
    train_path = fv_dir / "train_X.parquet"
    val_path = fv_dir / "val_X.parquet"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data not found: {train_path}\n"
            "Run the feature pipeline first:  uv run python scripts/run_feature_pipeline.py"
        )

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path) if val_path.exists() else pd.DataFrame()

    logger.info(
        f"  Loaded train_X: {train_df.shape}, "
        f"val_X: {val_df.shape if not val_df.empty else 'N/A (no val_X.parquet)'}"
    )
    return train_df, val_df


# ── Loss ──────────────────────────────────────────────────────────────────────


def triplet_cosine_loss(
    user_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    margin: float = TRIPLET_MARGIN,
) -> torch.Tensor:
    """
    Triplet loss with cosine similarity.

      loss = mean( max(0, margin − cos_sim(u, pos) + cos_sim(u, neg)) )

    A model that pushes cos_sim(u, pos) > cos_sim(u, neg) + margin satisfies
    the constraint and contributes 0 loss.
    """
    cos = nn.functional.cosine_similarity
    pos_sim = cos(user_emb, pos_emb, dim=1)
    neg_sim = cos(user_emb, neg_emb, dim=1)
    return torch.clamp(margin - pos_sim + neg_sim, min=0.0).mean()


# ── Training ──────────────────────────────────────────────────────────────────


def _make_dataset(
    df: pd.DataFrame,
    emb_matrix: np.ndarray,
    art_id_to_idx: dict[str, int],
    seed: int = 42,
) -> InteractionDataset:
    age_mean = float(df["age"].mean())
    age_std = float(df["age"].std()) + 1e-8
    return InteractionDataset(
        train_df=df,
        emb_matrix=emb_matrix,
        art_id_to_idx=art_id_to_idx,
        age_mean=age_mean,
        age_std=age_std,
        seed=seed,
    )


def train(
    model: TwoTowerModel,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    device: torch.device,
) -> float:
    """
    Run the full training loop.  Returns the best epoch training loss.

    Hopsworks equivalent
    --------------------
    TwoTowerTrainer(dataset, model).train(train_ds, val_ds)
    """
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings.TWO_TOWER_LEARNING_RATE,
        weight_decay=settings.TWO_TOWER_WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=3, gamma=0.5
    )

    best_loss = float("inf")
    best_state: dict | None = None

    for epoch in range(1, settings.TWO_TOWER_NUM_EPOCHS + 1):
        # ── train ─────────────────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        for user_feat, pos_item, neg_item in train_loader:
            user_feat = user_feat.to(device)
            pos_item = pos_item.to(device)
            neg_item = neg_item.to(device)

            user_emb = model.get_user_embedding(user_feat)
            pos_emb = model.get_item_embedding(pos_item)
            neg_emb = model.get_item_embedding(neg_item)

            loss = triplet_cosine_loss(user_emb, pos_emb, neg_emb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_loader)

        # ── validate ──────────────────────────────────────────────────────────
        val_msg = ""
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for user_feat, pos_item, neg_item in val_loader:
                    user_feat = user_feat.to(device)
                    pos_item = pos_item.to(device)
                    neg_item = neg_item.to(device)
                    user_emb = model.get_user_embedding(user_feat)
                    pos_emb = model.get_item_embedding(pos_item)
                    neg_emb = model.get_item_embedding(neg_item)
                    val_loss += triplet_cosine_loss(user_emb, pos_emb, neg_emb).item()
            avg_val_loss = val_loss / len(val_loader)
            val_msg = f", val_loss={avg_val_loss:.4f}"

        logger.info(
            f"Epoch {epoch:02d}/{settings.TWO_TOWER_NUM_EPOCHS} "
            f"— train_loss={avg_train_loss:.4f}{val_msg} "
            f"(lr={scheduler.get_last_lr()[0]:.5f})"
        )

        if avg_train_loss < best_loss:
            best_loss = avg_train_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info(f"Restored best weights (best train_loss={best_loss:.4f})")

    return best_loss


# ── Entry point ───────────────────────────────────────────────────────────────


def run() -> None:
    start = time.time()
    offline = OfflineFeatureStore()

    # ── Feature view directory ────────────────────────────────────────────────
    # The retrieval feature view is named "retrieval" in the local stack
    # (Hopsworks notebook uses the same name).
    # interactions.parquet lives in the same directory (written by run_feature_pipeline.py).
    fv = offline.get_feature_view("retrieval", version=1)
    fv_dir = fv.path  # Path to data/feature_store/offline/feature_views/retrieval/v1

    logger.info("Step 1/4 — Loading data from offline feature store")
    emb_matrix, art_id_to_idx = _load_article_embeddings(offline)
    train_df, val_df = _load_train_val(fv_dir)

    # ── Dataset + DataLoader ──────────────────────────────────────────────────
    logger.info("Step 2/4 — Building InteractionDataset")
    train_ds = _make_dataset(train_df, emb_matrix, art_id_to_idx, seed=42)
    val_ds = _make_dataset(val_df, emb_matrix, art_id_to_idx, seed=99) if not val_df.empty else None

    train_loader = DataLoader(
        train_ds,
        batch_size=settings.TWO_TOWER_MODEL_BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # 0 avoids Windows multiprocessing issues
        pin_memory=True,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=settings.TWO_TOWER_MODEL_BATCH_SIZE,
            shuffle=False,
            num_workers=0,
        )
        if val_ds is not None
        else None
    )

    # ── Model ────────────────────────────────────────────────────────────────
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model = TwoTowerModel(
        user_dim=USER_DIM,
        item_dim=ITEM_DIM,
        embedding_dim=settings.TWO_TOWER_MODEL_EMBEDDING_SIZE,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"TwoTowerModel  user_dim={USER_DIM}  item_dim={ITEM_DIM}  "
        f"embedding_dim={settings.TWO_TOWER_MODEL_EMBEDDING_SIZE}  "
        f"params={n_params:,}  device={device}"
    )

    # ── Train ────────────────────────────────────────────────────────────────
    logger.info(
        f"Step 3/4 — Training for {settings.TWO_TOWER_NUM_EPOCHS} epochs "
        f"(batch={settings.TWO_TOWER_MODEL_BATCH_SIZE}, "
        f"lr={settings.TWO_TOWER_LEARNING_RATE}, "
        f"wd={settings.TWO_TOWER_WEIGHT_DECAY})"
    )
    best_loss = train(model, train_loader, val_loader, device)

    # ── Save to MLflow model registry ─────────────────────────────────────────
    logger.info("Step 4/4 — Saving model to MLflow registry")

    hyperparams = {
        "embedding_dim": settings.TWO_TOWER_MODEL_EMBEDDING_SIZE,
        "batch_size": settings.TWO_TOWER_MODEL_BATCH_SIZE,
        "num_epochs": settings.TWO_TOWER_NUM_EPOCHS,
        "learning_rate": settings.TWO_TOWER_LEARNING_RATE,
        "weight_decay": settings.TWO_TOWER_WEIGHT_DECAY,
        "user_dim": USER_DIM,
        "item_dim": ITEM_DIM,
        "triplet_margin": TRIPLET_MARGIN,
    }

    try:
        from recsys_local.model_registry import ModelRegistry  # noqa: PLC0415
        registry = ModelRegistry()
        run_id = registry.save_torch_model(
            model=model.cpu(),
            name=settings.QUERY_MODEL_NAME,
            metrics={"train_loss": best_loss},
            params=hyperparams,
            tags={
                "model_type": "two_tower",
                "user_dim": str(USER_DIM),
                "item_dim": str(ITEM_DIM),
                "dataset_size": settings.CUSTOMER_DATA_SIZE.value,
            },
        )
        logger.info(
            f"Model '{settings.QUERY_MODEL_NAME}' saved to MLflow  run_id={run_id}"
        )
    except Exception as exc:
        logger.warning(
            f"MLflow save failed ({exc}) — model weights saved locally instead"
        )
        local_path = ROOT / "models" / "two_tower_model.pt"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state_dict": model.state_dict(), "hyperparams": hyperparams},
            local_path,
        )
        logger.info(f"Model saved locally to {local_path}")

    elapsed = time.time() - start
    logger.info(
        f"Training pipeline complete  "
        f"best_train_loss={best_loss:.4f}  "
        f"total_time={elapsed:.1f}s"
    )


if __name__ == "__main__":
    run()
