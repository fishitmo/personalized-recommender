"""
Tests for recsys_local/feature_store/offline.py and online.py.

Offline tests use pytest's tmp_path fixture and monkeypatch to redirect
settings.OFFLINE_STORE_ROOT to a temporary directory so each test is fully
isolated and leaves no side-effects on disk.

Online tests are marked @pytest.mark.redis and are skipped automatically
when Redis is not reachable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

# ── make the project root importable ──────────────────────────────────────────
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys_local.config import settings
from recsys_local.feature_store.offline import (
    FeatureView,
    FeatureViewQuery,
    OfflineFeatureStore,
)


# ═════════════════════════════════════════════════════════════════════════════
# Shared fixtures
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture()
def store(tmp_path, monkeypatch):
    """
    Return an OfflineFeatureStore rooted at a fresh tmp_path.

    All path helper functions in offline.py read settings.OFFLINE_STORE_ROOT
    at call time, so monkeypatching the settings attribute is sufficient to
    isolate every file operation to tmp_path.
    """
    offline_root = tmp_path / "offline_store"
    monkeypatch.setattr(settings, "OFFLINE_STORE_ROOT", offline_root)
    return OfflineFeatureStore()


@pytest.fixture()
def customers_df_pd() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": ["c1", "c2", "c3"],
        "age": [25.0, 34.0, 45.0],
        "club_member_status": ["ACTIVE", "ACTIVE", "ABSENT"],
    })


@pytest.fixture()
def customers_df_pl(customers_df_pd) -> pl.DataFrame:
    return pl.from_pandas(customers_df_pd)


# ═════════════════════════════════════════════════════════════════════════════
# Offline store — FeatureGroup
# ═════════════════════════════════════════════════════════════════════════════

class TestOfflineFeatureGroup:

    def test_write_and_read_pandas(self, store, customers_df_pd):
        """Write 3 rows as a pandas DataFrame, read back, verify values."""
        fg = store.get_or_create_feature_group(
            name="customers", version=1, primary_key=["customer_id"]
        )
        fg.insert(customers_df_pd)

        result = fg.read()

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3
        assert list(result.columns) == ["customer_id", "age", "club_member_status"]
        assert set(result["customer_id"]) == {"c1", "c2", "c3"}
        assert result.loc[result["customer_id"] == "c2", "age"].iloc[0] == 34.0

    def test_write_and_read_polars(self, store, customers_df_pl):
        """Write a polars DataFrame, read back as polars, verify values."""
        fg = store.get_or_create_feature_group(
            name="customers", version=1, primary_key=["customer_id"]
        )
        fg.insert(customers_df_pl)

        result = fg.read(as_polars=True)

        assert isinstance(result, pl.DataFrame)
        assert len(result) == 3
        assert set(result["customer_id"].to_list()) == {"c1", "c2", "c3"}

    def test_append_mode(self, store):
        """Append a second batch; total rows should equal batch1 + batch2 (no duplicates)."""
        batch1 = pd.DataFrame({"article_id": ["a1", "a2"], "price": [9.99, 14.99]})
        batch2 = pd.DataFrame({"article_id": ["a3", "a4"], "price": [19.99, 4.99]})

        fg = store.get_or_create_feature_group(
            name="articles", version=1, primary_key=["article_id"]
        )
        fg.insert(batch1, mode="overwrite")
        fg.insert(batch2, mode="append")

        result = fg.read()
        assert len(result) == 4
        assert set(result["article_id"]) == {"a1", "a2", "a3", "a4"}

    def test_overwrite_mode(self, store):
        """Write v1 then overwrite; result should contain only the second batch."""
        first = pd.DataFrame({"customer_id": ["c1", "c2"], "age": [20.0, 30.0]})
        second = pd.DataFrame({"customer_id": ["c3", "c4", "c5"], "age": [40.0, 50.0, 60.0]})

        fg = store.get_or_create_feature_group(
            name="customers", version=1, primary_key=["customer_id"]
        )
        fg.insert(first)
        fg.insert(second, mode="overwrite")

        result = fg.read()
        assert len(result) == 3
        assert set(result["customer_id"]) == {"c3", "c4", "c5"}

    def test_missing_group_raises(self, store):
        """get_feature_group for a non-existent group must raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="ghost_group"):
            store.get_feature_group(name="ghost_group", version=1)

    def test_column_projection(self, store, customers_df_pd):
        """read(columns=[...]) returns only the requested columns."""
        fg = store.get_or_create_feature_group(
            name="customers", version=1, primary_key=["customer_id"]
        )
        fg.insert(customers_df_pd)

        result = fg.read(columns=["customer_id", "age"])

        assert list(result.columns) == ["customer_id", "age"]
        assert "club_member_status" not in result.columns
        assert len(result) == 3


# ═════════════════════════════════════════════════════════════════════════════
# Offline store — FeatureView
# ═════════════════════════════════════════════════════════════════════════════

class TestOfflineFeatureView:

    def test_feature_view_training_data(self, store, tmp_path, monkeypatch):
        """
        Manually write train_X and train_y parquets to the feature view
        directory, then verify get_training_data() loads them back correctly.
        """
        # The FV directory is computed from settings.OFFLINE_STORE_ROOT which
        # is already monkeypatched to tmp_path / "offline_store" by the store
        # fixture.  Derive the expected path the same way the code does.
        fv_dir = settings.OFFLINE_STORE_ROOT / "feature_views" / "ranking" / "v1"
        fv_dir.mkdir(parents=True, exist_ok=True)

        train_X = pd.DataFrame({"customer_id": ["c1", "c2"], "age": [25.0, 34.0]})
        train_y = pd.DataFrame({"label": [1, 0]})
        train_X.to_parquet(fv_dir / "train_X.parquet", index=False)
        train_y.to_parquet(fv_dir / "train_y.parquet", index=False)

        # Also write the metadata.json so get_feature_view can find it
        import json
        (fv_dir / "metadata.json").write_text(json.dumps({
            "name": "ranking", "version": 1, "labels": ["label"], "sources": []
        }))

        fv = store.get_feature_view(name="ranking", version=1)
        X_out, y_out = fv.get_training_data()

        assert isinstance(X_out, pd.DataFrame)
        assert list(X_out.columns) == ["customer_id", "age"]
        assert len(X_out) == 2
        assert list(y_out.columns) == ["label"]
        assert list(y_out["label"]) == [1, 0]

    def test_feature_view_training_data_no_labels(self, store, tmp_path):
        """
        A feature view with no labels returns an empty DataFrame for y_train.
        """
        fv_dir = settings.OFFLINE_STORE_ROOT / "feature_views" / "retrieval" / "v1"
        fv_dir.mkdir(parents=True, exist_ok=True)

        train_X = pd.DataFrame({
            "customer_id": ["c1", "c2", "c3"],
            "article_id": ["a1", "a2", "a3"],
        })
        train_X.to_parquet(fv_dir / "train_X.parquet", index=False)

        import json
        (fv_dir / "metadata.json").write_text(json.dumps({
            "name": "retrieval", "version": 1, "labels": [], "sources": []
        }))

        fv = store.get_feature_view(name="retrieval", version=1)
        X_out, y_out = fv.get_training_data()

        assert len(X_out) == 3
        assert y_out.empty


# ═════════════════════════════════════════════════════════════════════════════
# Online store — Redis (skipped if Redis is not running)
# ═════════════════════════════════════════════════════════════════════════════

# Use a unique prefix so tests never clash with real data and can be cleaned up
_TEST_GROUP = "pytest_test_group"


@pytest.fixture()
def redis_store():
    """
    Connect to Redis and yield an OnlineFeatureStore instance.
    Skips the test automatically if Redis is not reachable OR if the
    redis package is not installed in the current environment.
    Cleans up all test keys after each test.
    """
    try:
        from recsys_local.feature_store.online import OnlineFeatureStore
    except ModuleNotFoundError as exc:
        pytest.skip(f"redis package not installed: {exc}")

    try:
        store = OnlineFeatureStore()
    except (ConnectionError, Exception) as exc:
        pytest.skip(f"Redis not available: {exc}")

    yield store

    # Teardown: remove all keys written by this test
    store.delete_group(_TEST_GROUP)


@pytest.mark.redis
class TestOnlineFeatureStore:

    def test_insert_and_retrieve_single(self, redis_store):
        """Write 2 entities, retrieve one by primary key."""
        rows = [
            {"customer_id": "cu1", "age": 25.0, "club_member_status": "ACTIVE"},
            {"customer_id": "cu2", "age": 34.0, "club_member_status": "ABSENT"},
        ]
        redis_store.insert(
            group_name=_TEST_GROUP,
            primary_key="customer_id",
            rows=rows,
        )

        result = redis_store.get_feature_vector(
            group_name=_TEST_GROUP,
            entity={"customer_id": "cu1"},
        )

        assert result["age"] == 25.0
        assert result["club_member_status"] == "ACTIVE"
        assert "customer_id" not in result  # pk is the key, not a field

    def test_batch_retrieve(self, redis_store):
        """get_feature_vectors returns results in the same order as the input list."""
        rows = [
            {"customer_id": "cu10", "age": 10.0},
            {"customer_id": "cu20", "age": 20.0},
            {"customer_id": "cu30", "age": 30.0},
        ]
        redis_store.insert(
            group_name=_TEST_GROUP,
            primary_key="customer_id",
            rows=rows,
        )

        entities = [
            {"customer_id": "cu30"},
            {"customer_id": "cu10"},
            {"customer_id": "cu20"},
        ]
        results = redis_store.get_feature_vectors(
            group_name=_TEST_GROUP,
            entities=entities,
        )

        assert len(results) == 3
        # Order must match the input entity list
        assert results[0]["age"] == 30.0
        assert results[1]["age"] == 10.0
        assert results[2]["age"] == 20.0

    def test_missing_key_raises(self, redis_store):
        """get_feature_vector for an unknown entity must raise KeyError."""
        with pytest.raises(KeyError, match="no_such_id"):
            redis_store.get_feature_vector(
                group_name=_TEST_GROUP,
                entity={"customer_id": "no_such_id"},
            )

    def test_delete_group(self, redis_store):
        """insert 10 keys, delete_group, verify count returns 0."""
        rows = [
            {"customer_id": f"dx{i}", "age": float(i)}
            for i in range(10)
        ]
        redis_store.insert(
            group_name=_TEST_GROUP,
            primary_key="customer_id",
            rows=rows,
        )

        # Verify keys are present before deletion
        sample = redis_store.get_feature_vector(
            group_name=_TEST_GROUP, entity={"customer_id": "dx0"}
        )
        assert sample["age"] == 0.0

        deleted = redis_store.delete_group(_TEST_GROUP)
        assert deleted == 10

        # All keys should be gone; retrieve should raise
        with pytest.raises(KeyError):
            redis_store.get_feature_vector(
                group_name=_TEST_GROUP, entity={"customer_id": "dx0"}
            )
