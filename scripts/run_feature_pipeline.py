"""
Feature pipeline — local replacement for notebooks/1_fp_computing_features.ipynb.

Runs every transformation step from the notebook in order and persists results to:
  Offline store  → Parquet files under settings.OFFLINE_STORE_ROOT
  Online store   → Redis hashes (if reachable; skipped with a warning if not)

Hopsworks call mapping
----------------------
  fs.get_or_create_feature_group(...).insert(df)
      → offline.get_or_create_feature_group(...).insert(df)
      → online.insert_from_df(df, group_name, primary_key)

  fs.get_or_create_feature_view(name="retrieval", query=..., version=1)
      → offline.create_feature_view(name="retrieval", ...)
      → manual parquet split written to the feature_view directory

Usage
-----
  uv run python scripts/run_feature_pipeline.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# ── env flags so sentence-transformers uses PyTorch, not TensorFlow ────────────
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

# ── make the project root importable ──────────────────────────────────────────
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import polars as pl
import torch
from loguru import logger
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

from recsys.config import CustomerDatasetSize as RecsysCustomerDatasetSize
from recsys.features.articles import compute_features_articles, generate_embeddings_for_dataframe
from recsys.features.customers import DatasetSampler, compute_features_customers
from recsys.features.interaction import generate_interaction_data
from recsys.raw_data_sources import h_and_m as h_and_m_raw_data
from recsys_local.config import settings
from recsys_local.feature_store.offline import OfflineFeatureStore

# ── online store is optional — skip if Redis is not running ───────────────────
try:
    from recsys_local.feature_store.online import OnlineFeatureStore
    _online: OnlineFeatureStore | None = OnlineFeatureStore()
except Exception as exc:  # ConnectionError or redis not installed
    logger.warning(f"Online store unavailable — Redis writes will be skipped. ({exc})")
    _online = None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _online_insert(df: pl.DataFrame, group_name: str, primary_key: str) -> None:
    """Push a feature group to Redis if the online store is reachable."""
    if _online is None:
        return
    try:
        _online.insert_from_df(df, group_name=group_name, primary_key=primary_key)
    except Exception as exc:
        logger.warning(f"Online insert for '{group_name}' failed: {exc}")


def _month_sin_cos(month: pl.Series) -> tuple[pl.Series, pl.Series]:
    """
    Compute cyclical month encoding.

    Hopsworks equivalent: the @udf month_sin / month_cos on-demand
    transformation functions in recsys/features/transactions.py.
    Here we compute them eagerly as plain columns.
    """
    C = 2 * np.pi / 12
    month_np = month.to_numpy().astype(float)
    return (
        pl.Series("month_sin", np.sin(month_np * C)),
        pl.Series("month_cos", np.cos(month_np * C)),
    )


def _compute_ranking_dataset(
    trans_fg_df: pl.DataFrame,
    articles_fg_df: pl.DataFrame,
    customers_fg_df: pl.DataFrame,
) -> pl.DataFrame:
    """
    Replicate recsys/features/ranking.py::compute_ranking_dataset() using
    local DataFrames instead of Hopsworks Feature Group query objects.

    The original uses:
        trans_fg.select(["article_id", "customer_id"]).read(dataframe_type="polars")
        articles_fg.select_except([...]).read(dataframe_type="polars")
        customers_fg.select(["customer_id", "age"]).read(dataframe_type="polars")

    Here we operate directly on the DataFrames already in memory.

    Logic is identical to the original ranking.py — do not simplify.
    """
    # ── column subsets (mirrors .select() / .select_except() calls) ───────────
    trans_df = trans_fg_df.select(["article_id", "customer_id"])
    articles_df = articles_fg_df.select([
        c for c in articles_fg_df.columns
        if c not in {"article_description", "embeddings", "image_url"}
    ])
    customers_df = customers_fg_df.select(["customer_id", "age"])

    # ── ensure article_id is string in both before joining ────────────────────
    trans_df = trans_df.with_columns(pl.col("article_id").cast(pl.Utf8))
    articles_df = articles_df.with_columns(pl.col("article_id").cast(pl.Utf8))

    # ── merge ─────────────────────────────────────────────────────────────────
    df = trans_df.join(articles_df, on="article_id", how="left")
    df = df.join(customers_df, on="customer_id", how="left")

    # ── select query features ─────────────────────────────────────────────────
    query_features = ["customer_id", "age", "article_id"]
    df = df.select(query_features)

    # ── positive pairs ────────────────────────────────────────────────────────
    positive_pairs = df.clone()

    # ── negative pairs (10× positive count) ───────────────────────────────────
    n_neg = len(positive_pairs) * 10

    article_ids = (
        df.select("article_id")
        .unique()
        .sample(n=n_neg, with_replacement=True, seed=2)
        .get_column("article_id")
    )
    customer_ids = (
        df.select("customer_id")
        .sample(n=n_neg, with_replacement=True, seed=3)
        .get_column("customer_id")
    )
    other_features = (
        df.select(["age"])
        .sample(n=n_neg, with_replacement=True, seed=4)
    )

    negative_pairs = pl.DataFrame({
        "article_id": article_ids,
        "customer_id": customer_ids,
        "age": other_features.get_column("age"),
    })

    # ── labels ────────────────────────────────────────────────────────────────
    positive_pairs = positive_pairs.with_columns(pl.lit(1).cast(pl.Int32).alias("label"))
    negative_pairs = negative_pairs.with_columns(pl.lit(0).cast(pl.Int32).alias("label"))

    # ── concatenate ───────────────────────────────────────────────────────────
    ranking_df = pl.concat([
        positive_pairs,
        negative_pairs.select(positive_pairs.columns),
    ])

    # ── item feature columns for final join ───────────────────────────────────
    item_cols = [
        "article_id",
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
    item_df = (
        articles_fg_df
        .with_columns(pl.col("article_id").cast(pl.Utf8))
        .unique(subset=["article_id"])
        .select([c for c in item_cols if c in articles_fg_df.columns])
    )

    ranking_df = ranking_df.join(item_df, on="article_id", how="left")

    return ranking_df


def _build_retrieval_view_df(
    transactions_df: pl.DataFrame,
    customers_df: pl.DataFrame,
    articles_df: pl.DataFrame,
) -> pl.DataFrame:
    """
    Construct the retrieval feature view DataFrame by joining the three
    feature groups — identical columns to what Hopsworks returns from
    feature_view.get_batch_data() in notebook 2.

    Hopsworks equivalent
    --------------------
    trans_fg.select(["customer_id", "article_id", "t_dat", "price", "month_sin", "month_cos"])
        .join(customers_fg.select(["age", "club_member_status", "age_group"]), on="customer_id")
        .join(articles_fg.select(["garment_group_name", "index_group_name"]), on="article_id")

    month_sin and month_cos are Hopsworks on-demand UDFs in the original.
    We compute them eagerly here from the already-computed month column.
    """
    month_sin, month_cos = _month_sin_cos(transactions_df["month"])

    txn = transactions_df.with_columns([
        month_sin,
        month_cos,
    ]).select([
        "customer_id", "article_id", "t_dat", "price", "month_sin", "month_cos",
    ])

    cust = customers_df.select(["customer_id", "age", "club_member_status", "age_group"])
    art = articles_df.select(["article_id", "garment_group_name", "index_group_name"])

    df = txn.join(cust, on="customer_id", how="left")
    df = df.join(art, on="article_id", how="left")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run() -> None:
    pipeline_start = time.time()
    offline = OfflineFeatureStore()

    # Intermediate checkpoint cache — avoids re-downloading / re-embedding on rerun
    CACHE_DIR = ROOT / "data" / "_pipeline_cache"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _raw_articles_cache = CACHE_DIR / "raw_articles.parquet"
    _raw_customers_cache = CACHE_DIR / "raw_customers.parquet"
    _raw_transactions_cache = CACHE_DIR / "raw_transactions.parquet"
    _articles_embedded_cache = CACHE_DIR / "articles_embedded.parquet"

    # ══════════════════════════════════════════════════════════════════════════
    # Step 1 — Load raw CSVs
    # Hopsworks equivalent: Kaggle dataset already uploaded to the project;
    #   h_and_m_raw_data.extract_*() reads from data/ or fetches remotely.
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("Step 1/8 — Loading raw H&M data")

    if _raw_articles_cache.exists() and _raw_customers_cache.exists() and _raw_transactions_cache.exists():
        t0 = time.time()
        articles_raw = pl.read_parquet(_raw_articles_cache)
        customers_raw = pl.read_parquet(_raw_customers_cache)
        transactions_raw = pl.read_parquet(_raw_transactions_cache)
        logger.info(
            f"  Loaded from cache — articles: {articles_raw.shape}, "
            f"customers: {customers_raw.shape}, "
            f"transactions: {transactions_raw.shape}  ({time.time()-t0:.1f}s)"
        )
    else:
        t0 = time.time()
        articles_raw = h_and_m_raw_data.extract_articles_df()
        customers_raw = h_and_m_raw_data.extract_customers_df()
        transactions_raw = h_and_m_raw_data.extract_transactions_df()
        logger.info(
            f"  Raw shapes — articles: {articles_raw.shape}, "
            f"customers: {customers_raw.shape}, "
            f"transactions: {transactions_raw.shape}  ({time.time()-t0:.1f}s)"
        )
        t0 = time.time()
        articles_raw.write_parquet(_raw_articles_cache)
        customers_raw.write_parquet(_raw_customers_cache)
        transactions_raw.write_parquet(_raw_transactions_cache)
        logger.info(f"  Raw CSVs cached to {CACHE_DIR}  ({time.time()-t0:.1f}s)")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 2 — Articles feature engineering
    # compute_features_articles:
    #   - casts article_id to string
    #   - adds prod_name_length
    #   - builds article_description (structured text from 9 columns)
    #   - adds image_url
    #   - drops columns with any null values
    #   - drops detail_desc / detail_desc_length
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("Step 2/8 — Articles feature engineering")

    if _articles_embedded_cache.exists():
        t0 = time.time()
        articles_df = pl.read_parquet(_articles_embedded_cache)
        logger.info(
            f"  Articles+embeddings loaded from cache: {articles_df.shape}  ({time.time()-t0:.1f}s)"
        )
    else:
        t0 = time.time()
        articles_df = compute_features_articles(articles_raw)
        logger.info(f"  articles: {articles_raw.shape} → {articles_df.shape}  ({time.time()-t0:.1f}s)")

        # ── Embed article descriptions ────────────────────────────────────────────
        # generate_embeddings_for_dataframe batches through SentenceTransformer
        # and appends an `embeddings` column (list[f64], dim=384 for MiniLM-L6-v2).
        device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        logger.info(
            f"  Loading '{settings.FEATURES_EMBEDDING_MODEL_ID}' "
            f"embedding model on {device}"
        )
        embed_model = SentenceTransformer(settings.FEATURES_EMBEDDING_MODEL_ID, device=device)

        t0 = time.time()
        articles_df = generate_embeddings_for_dataframe(
            articles_df,
            text_column="article_description",
            model=embed_model,
            batch_size=128,
        )
        logger.info(
            f"  Embeddings generated ({articles_df.shape[0]} articles, "
            f"dim={embed_model.get_sentence_embedding_dimension()})  ({time.time()-t0:.1f}s)"
        )
        t0 = time.time()
        articles_df.write_parquet(_articles_embedded_cache)
        logger.info(f"  Articles+embeddings cached  ({time.time()-t0:.1f}s)")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 3 — Customers feature engineering
    # compute_features_customers:
    #   - fills null club_member_status → "ABSENT"
    #   - drops rows with null age
    #   - adds age_group (bucketed string: "0-18", "19-25", …, "66+")
    #   - casts age to Float64
    #   - selects: customer_id, club_member_status, age, postal_code, age_group
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("Step 3/8 — Customers feature engineering")

    t0 = time.time()
    customers_df = compute_features_customers(customers_raw, drop_null_age=True)
    logger.info(
        f"  customers: {customers_raw.shape} → {customers_df.shape}  ({time.time()-t0:.1f}s)"
    )

    # ══════════════════════════════════════════════════════════════════════════
    # Step 4 — Transactions feature engineering
    # The original compute_features_transactions:
    #   - casts article_id to Utf8
    #   - extracts year, month, day, day_of_week
    #   - converts t_dat to epoch milliseconds (Int64 // 1_000_000)
    # month_sin / month_cos are Hopsworks on-demand UDFs in the original;
    # we attach them to the transactions DataFrame here so that the retrieval
    # feature view can be built without re-reading the raw dates.
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("Step 4/8 — Transactions feature engineering + dataset sampling")

    t0 = time.time()
    transactions_df = (
        transactions_raw
        .with_columns(pl.col("article_id").cast(pl.Utf8))
        .with_columns([
            pl.col("t_dat").dt.year().alias("year"),
            pl.col("t_dat").dt.month().alias("month"),
            pl.col("t_dat").dt.day().alias("day"),
            pl.col("t_dat").dt.weekday().alias("day_of_week"),
        ])
        .with_columns([(pl.col("t_dat").cast(pl.Int64) // 1_000_000).alias("t_dat")])
    )
    logger.info(
        f"  transactions engineered: {transactions_raw.shape} → {transactions_df.shape}  "
        f"({time.time()-t0:.1f}s)"
    )

    # ── Dataset sampling ──────────────────────────────────────────────────────
    # DatasetSampler randomly picks N customers then filters transactions to
    # only those customers. Seeds are fixed (random.seed(27)) for reproducibility.
    # Sizes: SMALL=1000, MEDIUM=5000, LARGE=50000
    t0 = time.time()
    sampler = DatasetSampler(size=RecsysCustomerDatasetSize(settings.CUSTOMER_DATA_SIZE.value))
    subset = sampler.sample(customers_df=customers_df, transations_df=transactions_df)
    customers_df = subset["customers"]
    transactions_df = subset["transactions"]
    logger.info(
        f"  After sampling ({settings.CUSTOMER_DATA_SIZE.value}): "
        f"customers={customers_df.shape[0]:,}, transactions={transactions_df.shape[0]:,}  "
        f"({time.time()-t0:.1f}s)"
    )

    # ══════════════════════════════════════════════════════════════════════════
    # Step 5 — Interaction data
    # generate_interaction_data builds synthetic click/ignore/purchase events:
    #   interaction_score=0  → ignored article (random, 40–60 per customer)
    #   interaction_score=1  → clicked article (before purchase + extra clicks)
    #   interaction_score=2  → purchased article
    # Adds prev_article_id (previous article in the customer's session).
    # Schema: t_dat (Int64), customer_id, article_id, interaction_score, prev_article_id
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("Step 5/8 — Generating interaction data")

    t0 = time.time()
    interaction_df = generate_interaction_data(transactions_df)
    logger.info(
        f"  interactions: {interaction_df.shape}  ({time.time()-t0:.1f}s)"
    )
    score_dist = (
        interaction_df
        .group_by("interaction_score")
        .agg(pl.count("interaction_score").alias("n"))
        .sort("interaction_score")
    )
    for row in score_dist.iter_rows(named=True):
        label = {0: "ignored", 1: "clicked", 2: "purchased"}[row["interaction_score"]]
        logger.info(f"    score={row['interaction_score']} ({label}): {row['n']:,}")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 6 — Ranking dataset
    # Replicates recsys/features/ranking.py::compute_ranking_dataset() using
    # local DataFrames (original uses Hopsworks FG query objects).
    # Positive pairs  → actual transactions  (label=1)
    # Negative pairs  → 10× random (customer, article) pairs (label=0)
    # Then joined with 12 article feature columns for the ranking model.
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("Step 6/8 — Computing ranking dataset")

    t0 = time.time()
    ranking_df = _compute_ranking_dataset(
        trans_fg_df=transactions_df,
        articles_fg_df=articles_df,
        customers_fg_df=customers_df,
    )
    label_counts = ranking_df.get_column("label").value_counts().sort("label")
    logger.info(
        f"  ranking: {ranking_df.shape}  "
        f"(pos={label_counts[1,'count']:,}, neg={label_counts[0,'count']:,})  "
        f"({time.time()-t0:.1f}s)"
    )

    # ══════════════════════════════════════════════════════════════════════════
    # Step 7 — Write feature groups
    # Hopsworks: fs.get_or_create_feature_group(...).insert(df, wait=True)
    # Local:     offline.get_or_create_feature_group(...).insert(df)
    #          + online.insert_from_df(df, group_name, primary_key)
    #
    # online_enabled=True → also pushed to Redis for low-latency inference.
    # online_enabled=False (ranking) → offline only; not served at request time.
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("Step 7/8 — Writing feature groups to offline + online store")

    # ── articles ──────────────────────────────────────────────────────────────
    logger.info("  Writing 'articles' feature group …")
    articles_fg = offline.get_or_create_feature_group(
        name="articles",
        version=1,
        primary_key=["article_id"],
        description=(
            "Fashion items data including type of item, "
            "visual description and category"
        ),
        online_enabled=True,
    )
    articles_fg.insert(articles_df)
    _online_insert(
        articles_df.select([c for c in articles_df.columns if c != "embeddings"]),
        group_name="articles",
        primary_key="article_id",
    )
    logger.info(f"    articles: {articles_df.shape[0]:,} rows written")

    # ── customers ─────────────────────────────────────────────────────────────
    logger.info("  Writing 'customers' feature group …")
    customers_fg = offline.get_or_create_feature_group(
        name="customers",
        version=1,
        primary_key=["customer_id"],
        description="Customers data including age and postal code",
        online_enabled=True,
    )
    customers_fg.insert(customers_df)
    _online_insert(customers_df, group_name="customers", primary_key="customer_id")
    logger.info(f"    customers: {customers_df.shape[0]:,} rows written")

    # ── transactions ──────────────────────────────────────────────────────────
    logger.info("  Writing 'transactions' feature group …")
    transactions_fg = offline.get_or_create_feature_group(
        name="transactions",
        version=1,
        primary_key=["customer_id", "article_id"],
        description=(
            "Transactions data including customer, item, price, "
            "sales channel and transaction date"
        ),
        online_enabled=True,
    )
    transactions_fg.insert(transactions_df)
    _online_insert(
        transactions_df,
        group_name="transactions",
        primary_key="customer_id",
    )
    logger.info(f"    transactions: {transactions_df.shape[0]:,} rows written")

    # ── interactions ──────────────────────────────────────────────────────────
    logger.info("  Writing 'interactions' feature group …")
    interactions_fg = offline.get_or_create_feature_group(
        name="interactions",
        version=1,
        primary_key=["customer_id", "article_id"],
        description=(
            "Customer interactions with articles including purchases, "
            "clicks, and ignores."
        ),
        online_enabled=True,
    )
    interactions_fg.insert(interaction_df)
    _online_insert(
        interaction_df,
        group_name="interactions",
        primary_key="customer_id",
    )
    logger.info(f"    interactions: {interaction_df.shape[0]:,} rows written")

    # ── ranking (offline-only — not served at inference time) ─────────────────
    logger.info("  Writing 'ranking' feature group …")
    ranking_fg = offline.get_or_create_feature_group(
        name="ranking",
        version=1,
        primary_key=["customer_id", "article_id"],
        description="Derived feature group for ranking",
        online_enabled=False,  # not used for online serving
    )
    ranking_fg.insert(ranking_df)
    logger.info(f"    ranking: {ranking_df.shape[0]:,} rows written")

    # ══════════════════════════════════════════════════════════════════════════
    # Step 8 — Build feature views and materialise training datasets
    #
    # Retrieval feature view
    #   Hopsworks: feature_view.get_batch_data() returns the joined table;
    #              TwoTowerDataset.get_train_val_split() splits it 90/10.
    #   Local:     we join the DataFrames in memory, split, and write Parquet.
    #
    # interactions.parquet
    #   Saved separately so train_two_tower.py can iterate over
    #   (customer_id, article_id) pairs when building TF datasets.
    # ══════════════════════════════════════════════════════════════════════════
    logger.info("Step 8/8 — Building retrieval feature view and train/val split")

    # ── retrieval view: join transactions + customers + articles ──────────────
    retrieval_df = _build_retrieval_view_df(
        transactions_df=transactions_df,
        customers_df=customers_df,
        articles_df=articles_df,
    )
    logger.info(f"  retrieval view full batch: {retrieval_df.shape}")

    # ── train / val split (mirrors TWO_TOWER_DATASET_VALIDATON_SPLIT_SIZE) ────
    val_frac = settings.TWO_TOWER_DATASET_VALIDATON_SPLIT_SIZE
    retrieval_pd = retrieval_df.to_pandas()
    train_df_pd, val_df_pd = train_test_split(
        retrieval_pd,
        test_size=val_frac,
        random_state=42,
        shuffle=True,
    )
    logger.info(
        f"  train={len(train_df_pd):,}, val={len(val_df_pd):,}  "
        f"(val_frac={val_frac})"
    )

    # ── persist via OfflineFeatureStore feature view ──────────────────────────
    fv_dir = (
        settings.OFFLINE_STORE_ROOT
        / "feature_views"
        / "retrieval"
        / "v1"
    )
    fv_dir.mkdir(parents=True, exist_ok=True)

    pl.from_pandas(train_df_pd).write_parquet(fv_dir / "train_X.parquet")
    pl.from_pandas(val_df_pd).write_parquet(fv_dir / "val_X.parquet")
    logger.info(f"  Saved train_X.parquet and val_X.parquet → {fv_dir}")

    # Register the feature view metadata so get_feature_view() can find it
    offline.create_feature_view(
        name="retrieval",
        version=1,
        description=(
            "Retrieval feature view: transactions joined with customers and articles. "
            "Used to train the two-tower model."
        ),
    )

    # ── interactions.parquet ──────────────────────────────────────────────────
    # Saved for train_two_tower.py which needs the raw (customer_id, article_id)
    # purchase pairs to build positive sample TensorFlow datasets.
    interactions_path = fv_dir / "interactions.parquet"
    (
        interaction_df
        .filter(pl.col("interaction_score") == 2)  # purchases only
        .select(["customer_id", "article_id"])
        .write_parquet(interactions_path)
    )
    n_interactions = interaction_df.filter(pl.col("interaction_score") == 2).shape[0]
    logger.info(
        f"  Saved interactions.parquet ({n_interactions:,} purchase rows) "
        f"→ {interactions_path}"
    )

    # ── ranking feature view (for train_ranking.py) ───────────────────────────
    offline.create_feature_view(
        name="ranking",
        version=1,
        labels=["label"],
        description=(
            "Ranking feature view: positive + negative (customer, article) pairs "
            "with item features. Used to train the CatBoost ranking model."
        ),
    )
    ranking_fv_dir = (
        settings.OFFLINE_STORE_ROOT / "feature_views" / "ranking" / "v1"
    )
    ranking_fv_dir.mkdir(parents=True, exist_ok=True)

    ranking_pd = ranking_df.to_pandas()
    y = ranking_pd[["label"]]
    X = ranking_pd.drop(columns=["label"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=settings.RANKING_DATASET_VALIDATON_SPLIT_SIZE,
        random_state=42,
    )
    pl.from_pandas(X_train).write_parquet(ranking_fv_dir / "train_X.parquet")
    pl.from_pandas(X_test).write_parquet(ranking_fv_dir / "test_X.parquet")
    pl.from_pandas(y_train).write_parquet(ranking_fv_dir / "train_y.parquet")
    pl.from_pandas(y_test).write_parquet(ranking_fv_dir / "test_y.parquet")
    logger.info(
        f"  Saved ranking train/test split "
        f"(train={len(X_train):,}, test={len(X_test):,}) → {ranking_fv_dir}"
    )

    # ══════════════════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════════════════
    elapsed = time.time() - pipeline_start
    logger.info("=" * 60)
    logger.info("Feature pipeline complete")
    logger.info(f"  Total time : {elapsed:.1f}s ({elapsed/60:.1f} min)")
    logger.info(f"  Offline root: {settings.OFFLINE_STORE_ROOT}")
    logger.info("")
    logger.info("Feature groups written:")
    logger.info(f"  articles      : {articles_df.shape[0]:>8,} rows, {articles_df.shape[1]} cols")
    logger.info(f"  customers     : {customers_df.shape[0]:>8,} rows, {customers_df.shape[1]} cols")
    logger.info(f"  transactions  : {transactions_df.shape[0]:>8,} rows, {transactions_df.shape[1]} cols")
    logger.info(f"  interactions  : {interaction_df.shape[0]:>8,} rows, {interaction_df.shape[1]} cols")
    logger.info(f"  ranking       : {ranking_df.shape[0]:>8,} rows, {ranking_df.shape[1]} cols")
    logger.info("")
    logger.info("Feature views written:")
    logger.info(f"  retrieval/v1  : train={len(train_df_pd):,}, val={len(val_df_pd):,}")
    logger.info(f"  ranking/v1    : train={len(X_train):,}, test={len(X_test):,}")
    logger.info(f"  interactions  : {n_interactions:,} purchase rows")
    logger.info("")
    logger.info("Next step → make train-retrieval")
    logger.info("=" * 60)


if __name__ == "__main__":
    run()
