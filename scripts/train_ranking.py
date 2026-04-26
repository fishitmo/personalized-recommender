"""
CatBoost ranking model training — local replacement for notebook
  3_tp_training_ranking_model.ipynb

What this script does
---------------------
1. Loads customers, articles, and transactions from the offline feature store.
2. Builds a balanced ranking dataset:
     - Positive samples: actual (customer, article) purchase pairs  → label=1
     - Negative samples: random (customer, article) pairs that were NOT purchased → label=0
     - 1:1 positive-to-negative ratio (configurable via NEG_RATIO)
3. Joins USER_FEATURE_COLS from customers and ARTICLE_FEATURE_COLS from articles to every row.
   month_sin and month_cos are copied from the transaction row for positives and randomly
   sampled from the transaction pool for negatives (same distribution, unknown timestamp).
4. Trains CatBoostClassifier with AUC eval metric and early stopping.
5. Reports validation AUC with loguru.
6. Saves model to the MLflow registry.

Feature columns (MUST match what inference reads from Redis)
------------------------------------------------------------
  USER_FEATURE_COLS    = ["age"]
  ARTICLE_FEATURE_COLS = [11 categorical article features]
  CONTEXT_FEATURE_COLS = ["month_sin", "month_cos"]

  Final feature matrix column order: USER + ARTICLE + CONTEXT (14 features total)
  Categorical indices passed to CatBoost: positions of ARTICLE_FEATURE_COLS (indices 1–11)

  These column names and their order are shared with the inference stack
  (recsys/inference/ranking_transformer.py and recsys_local/serving/server.py)
  so that the model loaded from MLflow sees features in the exact same layout
  as data retrieved from Redis at serving time.

Hopsworks equivalent
--------------------
  feature_view_ranking.train_test_split(test_size=0.1)
  training.ranking.RankingModelFactory.build()
  training.ranking.RankingModelTrainer(model, train_dataset, eval_dataset).fit()
  hopsworks_integration.ranking_serving.HopsworksRankingModel.register(mr, fv, X_train, metrics)

Usage
-----
  uv run python scripts/train_ranking.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from loguru import logger
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from recsys_local.config import settings
from recsys_local.feature_store.offline import OfflineFeatureStore

# ── Feature column definitions ────────────────────────────────────────────────
# These MUST be kept in sync with the serving layer (ranking_transformer.py /
# recsys_local/serving/server.py) because the model is applied to feature
# vectors retrieved in this exact column order from Redis at inference time.

USER_FEATURE_COLS: list[str] = ["age"]

ARTICLE_FEATURE_COLS: list[str] = [
    "product_type_name",
    "product_group_name",
    "graphical_appearance_name",
    "colour_group_name",
    "perceived_colour_value_name",
    "perceived_colour_master_name",
    "department_name",
    "index_name",
    "index_group_name",
    "section_name",
    "garment_group_name",
]

CONTEXT_FEATURE_COLS: list[str] = ["month_sin", "month_cos"]

# Full feature matrix column order (no label, no IDs)
FEATURE_COLS: list[str] = USER_FEATURE_COLS + ARTICLE_FEATURE_COLS + CONTEXT_FEATURE_COLS

# CatBoost cat_features: all ARTICLE_FEATURE_COLS are strings → categorical
# Positional indices within FEATURE_COLS (USER[0], ARTICLE[1:12], CONTEXT[12:14])
CAT_FEATURE_INDICES: list[int] = list(
    range(len(USER_FEATURE_COLS), len(USER_FEATURE_COLS) + len(ARTICLE_FEATURE_COLS))
)  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

# ── Ranking model hyperparameters ─────────────────────────────────────────────
# Deliberately different from the Hopsworks-tuned settings.RANKING_* values;
# these are optimised for local training with a balanced (1:1) class ratio and
# AUC as the evaluation metric.
CATBOOST_PARAMS: dict = {
    "iterations": 300,
    "learning_rate": 0.05,
    "depth": 6,
    "eval_metric": "AUC",
    "early_stopping_rounds": 30,
    "random_seed": 42,
    "verbose": 50,
    "thread_count": -1,
}

NEG_RATIO: int = 1  # negatives per positive (1 = equal class ratio)


# ── Data loading ──────────────────────────────────────────────────────────────


def _load_feature_groups(
    offline: OfflineFeatureStore,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Return (transactions_df, customers_df, articles_df) from the offline store.

    Transactions are already sampled to the configured CUSTOMER_DATA_SIZE
    by the feature pipeline.

    Hopsworks equivalent
    --------------------
    trans_fg  = fs.get_feature_group("transactions", version=1)
    cust_fg   = fs.get_feature_group("customers",    version=1)
    art_fg    = fs.get_feature_group("articles",     version=1)
    """
    logger.info("Loading feature groups from offline store …")

    t0 = time.time()
    trans_fg = offline.get_feature_group("transactions", version=1)
    # month_sin/cos are NOT stored in the transactions FG — they are Hopsworks
    # on-demand UDFs computed from the `month` column at query time.
    # We replicate that computation here: month_sin = sin(month * 2π/12).
    trans_df = trans_fg.read(columns=["customer_id", "article_id", "month"])
    _C = 2.0 * np.pi / 12.0
    trans_df["month_sin"] = np.sin(trans_df["month"] * _C)
    trans_df["month_cos"] = np.cos(trans_df["month"] * _C)
    trans_df = trans_df.drop(columns=["month"])
    logger.info(f"  transactions: {trans_df.shape}  ({time.time()-t0:.1f}s)")

    t0 = time.time()
    cust_fg = offline.get_feature_group("customers", version=1)
    cust_df = cust_fg.read(columns=["customer_id"] + USER_FEATURE_COLS)
    logger.info(f"  customers:    {cust_df.shape}  ({time.time()-t0:.1f}s)")

    t0 = time.time()
    art_fg = offline.get_feature_group("articles", version=1)
    art_df = art_fg.read(columns=["article_id"] + ARTICLE_FEATURE_COLS)
    # Ensure article_id is string (same as transactions)
    art_df["article_id"] = art_df["article_id"].astype(str)
    logger.info(f"  articles:     {art_df.shape}  ({time.time()-t0:.1f}s)")

    return trans_df, cust_df, art_df


# ── Dataset building ──────────────────────────────────────────────────────────


def _build_ranking_dataset(
    trans_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    art_df: pd.DataFrame,
    neg_ratio: int = NEG_RATIO,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build a (X, y) ranking dataset with balanced positive and negative samples.

    Positive samples  — real (customer_id, article_id) purchase pairs.
    Negative samples  — random (customer_id, article_id) pairs that were
                        NOT purchased; month_sin/month_cos sampled uniformly
                        from the observed transaction context distribution.

    Returns
    -------
    X : pd.DataFrame with columns FEATURE_COLS
    y : pd.Series of {0, 1} labels

    Hopsworks equivalent
    --------------------
    recsys/features/ranking.py::compute_ranking_dataset(trans_fg, articles_fg, customers_fg)
    followed by feature_view_ranking.train_test_split(test_size=0.1)
    """
    rng = np.random.default_rng(seed)

    # ── positive pairs ────────────────────────────────────────────────────────
    # Every row in transactions is a purchase → label=1
    trans_df = trans_df.copy()
    trans_df["article_id"] = trans_df["article_id"].astype(str)
    n_pos = len(trans_df)
    logger.info(f"  Positive pairs: {n_pos:,}")

    # Build a set for fast "already purchased" lookup
    purchased_set: set[tuple[str, str]] = set(
        zip(trans_df["customer_id"], trans_df["article_id"])
    )

    # ── negative pairs ────────────────────────────────────────────────────────
    # Sample random (customer, article) combos not in purchased_set
    all_customers = trans_df["customer_id"].unique()
    all_articles = art_df["article_id"].unique()
    n_neg = n_pos * neg_ratio

    neg_customers: list[str] = []
    neg_articles: list[str] = []
    # Month context for negatives: uniform random sample from seen transactions
    seen_ctx = trans_df[["month_sin", "month_cos"]].values
    neg_ctx_indices = rng.integers(0, len(seen_ctx), size=n_neg * 2)

    attempts = 0
    max_attempts = n_neg * 20
    while len(neg_customers) < n_neg and attempts < max_attempts:
        batch = min(n_neg * 3, max_attempts - attempts)
        cust_sample = rng.choice(all_customers, size=batch)
        art_sample = rng.choice(all_articles, size=batch)
        for c, a in zip(cust_sample, art_sample):
            if (c, a) not in purchased_set:
                neg_customers.append(c)
                neg_articles.append(a)
                if len(neg_customers) >= n_neg:
                    break
        attempts += batch

    n_neg_actual = len(neg_customers)
    if n_neg_actual < n_neg:
        logger.warning(
            f"  Only {n_neg_actual:,} unique negatives found "
            f"(target {n_neg:,}); continuing with reduced set"
        )

    neg_ctx = seen_ctx[rng.integers(0, len(seen_ctx), size=n_neg_actual)]
    neg_df = pd.DataFrame(
        {
            "customer_id": neg_customers,
            "article_id": neg_articles,
            "month_sin": neg_ctx[:, 0].astype(np.float64),
            "month_cos": neg_ctx[:, 1].astype(np.float64),
        }
    )
    logger.info(f"  Negative pairs: {n_neg_actual:,}")

    # ── combine and label ─────────────────────────────────────────────────────
    pos_df = trans_df[["customer_id", "article_id", "month_sin", "month_cos"]].copy()
    pos_df["label"] = 1
    neg_df["label"] = 0
    combined = pd.concat([pos_df, neg_df], ignore_index=True)

    # ── join customer features ────────────────────────────────────────────────
    combined = combined.merge(cust_df, on="customer_id", how="left")

    # ── join article features ─────────────────────────────────────────────────
    combined = combined.merge(art_df, on="article_id", how="left")

    # Drop rows where any feature is missing (articles/customers not in FG)
    n_before = len(combined)
    combined.dropna(subset=FEATURE_COLS, inplace=True)
    n_dropped = n_before - len(combined)
    if n_dropped:
        logger.warning(f"  Dropped {n_dropped:,} rows with missing features")

    # Fill remaining NaN in categorical columns with "Unknown"
    for col in ARTICLE_FEATURE_COLS:
        if col in combined.columns:
            combined[col] = combined[col].fillna("Unknown")

    # ── final feature matrix in the exact inference-compatible column order ────
    X = combined[FEATURE_COLS].copy()
    y = combined["label"].astype(int)

    logger.info(
        f"  Dataset built: {len(X):,} rows, {len(FEATURE_COLS)} features  "
        f"(pos={y.sum():,}, neg={(y==0).sum():,}, ratio={y.mean():.3f})"
    )
    return X, y


# ── Training ──────────────────────────────────────────────────────────────────


def _train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[CatBoostClassifier, float]:
    """
    Train CatBoostClassifier and return (model, val_auc).

    Hopsworks equivalent
    --------------------
    training.ranking.RankingModelFactory.build()
    training.ranking.RankingModelTrainer(model, (X_train, y_train), (X_val, y_val)).fit()
    trainer.evaluate()
    """
    # CatBoost Pool wraps the DataFrame and knows which columns are categorical
    pool_train = Pool(
        data=X_train,
        label=y_train,
        cat_features=CAT_FEATURE_INDICES,
        feature_names=list(X_train.columns),
    )
    pool_val = Pool(
        data=X_val,
        label=y_val,
        cat_features=CAT_FEATURE_INDICES,
        feature_names=list(X_val.columns),
    )

    model = CatBoostClassifier(**CATBOOST_PARAMS)

    logger.info(
        f"Training CatBoostClassifier  "
        f"(iterations={CATBOOST_PARAMS['iterations']}, "
        f"lr={CATBOOST_PARAMS['learning_rate']}, "
        f"depth={CATBOOST_PARAMS['depth']}, "
        f"early_stop={CATBOOST_PARAMS['early_stopping_rounds']})"
    )
    model.fit(
        pool_train,
        eval_set=pool_val,
        use_best_model=True,
    )

    # Validation AUC
    val_proba = model.predict_proba(X_val)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_proba))
    logger.info(f"Validation AUC: {val_auc:.4f}")

    # Feature importance
    feat_importance = dict(
        sorted(
            zip(FEATURE_COLS, model.get_feature_importance()),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    logger.info("Feature importance (top 10):")
    for feat, score in list(feat_importance.items())[:10]:
        logger.info(f"  {feat:<40s} {score:.4f}")

    return model, val_auc


# ── Entry point ───────────────────────────────────────────────────────────────


def run() -> None:
    start = time.time()
    offline = OfflineFeatureStore()

    # ── Step 1: Load feature groups ───────────────────────────────────────────
    logger.info("Step 1/4 — Loading feature groups from offline store")
    trans_df, cust_df, art_df = _load_feature_groups(offline)

    # ── Step 2: Build ranking dataset ─────────────────────────────────────────
    logger.info(
        f"Step 2/4 — Building ranking dataset "
        f"(neg_ratio={NEG_RATIO}, dataset_size={settings.CUSTOMER_DATA_SIZE.value})"
    )
    X, y = _build_ranking_dataset(trans_df, cust_df, art_df, neg_ratio=NEG_RATIO)

    # ── Step 3: Train/val split and training ──────────────────────────────────
    logger.info(
        f"Step 3/4 — Splitting (val_size={settings.RANKING_DATASET_VALIDATON_SPLIT_SIZE}) "
        f"and training CatBoost"
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=settings.RANKING_DATASET_VALIDATON_SPLIT_SIZE,
        random_state=42,
        stratify=y,
    )
    logger.info(
        f"  Train: {len(X_train):,} rows  "
        f"(pos={y_train.sum():,}, neg={(y_train==0).sum():,})"
    )
    logger.info(
        f"  Val:   {len(X_val):,} rows  "
        f"(pos={y_val.sum():,}, neg={(y_val==0).sum():,})"
    )

    model, val_auc = _train(X_train, y_train, X_val, y_val)

    # ── Step 4: Save to MLflow model registry ─────────────────────────────────
    logger.info("Step 4/4 — Saving model to MLflow registry")

    params = {
        **CATBOOST_PARAMS,
        "neg_ratio": NEG_RATIO,
        "n_features": len(FEATURE_COLS),
        "n_cat_features": len(ARTICLE_FEATURE_COLS),
        "dataset_size": settings.CUSTOMER_DATA_SIZE.value,
        "n_train": len(X_train),
        "n_val": len(X_val),
    }
    # CatBoost verbose is an int, MLflow params must be strings
    params["verbose"] = str(params["verbose"])

    try:
        from recsys_local.model_registry import ModelRegistry  # noqa: PLC0415
        registry = ModelRegistry()
        run_id = registry.save_sklearn_model(
            model=model,
            name=settings.RANKING_MODEL_NAME,
            metrics={
                "val_auc": val_auc,
                "best_iteration": int(model.best_iteration_),
            },
            params={k: str(v) for k, v in params.items()},
            tags={
                "model_type": "catboost_ranking",
                "eval_metric": "AUC",
                "feature_cols": ",".join(FEATURE_COLS),
                "cat_feature_cols": ",".join(ARTICLE_FEATURE_COLS),
                "dataset_size": settings.CUSTOMER_DATA_SIZE.value,
            },
        )
        logger.info(
            f"Model '{settings.RANKING_MODEL_NAME}' saved to MLflow  "
            f"run_id={run_id}  val_auc={val_auc:.4f}"
        )
    except Exception as exc:
        logger.warning(
            f"MLflow save failed ({exc}) — model saved locally instead"
        )
        import joblib  # noqa: PLC0415
        local_path = ROOT / "models" / "ranking_model.pkl"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, local_path)
        logger.info(f"Model saved locally to {local_path}")

    elapsed = time.time() - start
    logger.info(
        f"Ranking training complete  "
        f"val_auc={val_auc:.4f}  "
        f"best_iter={model.best_iteration_}  "
        f"total_time={elapsed:.1f}s"
    )


if __name__ == "__main__":
    run()
