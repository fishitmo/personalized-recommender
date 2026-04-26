"""
Parquet-based offline feature store — local replacement for the Hopsworks Feature Store.

Hopsworks stores feature data in a Hudi-backed Hive metastore (offline) and RonDB (online).
Here we use plain Parquet files on disk, organised to mirror the same concepts:
  Feature Group  → one Parquet file per (name, version)
  Feature View   → a JSON manifest that records which columns from which groups to read,
                   plus pre-split train/test Parquet files written by create_training_dataset()

Directory layout
----------------
{OFFLINE_STORE_ROOT}/
  feature_groups/
    {name}/
      metadata.json          ← primary_key, description, online_enabled, versions list
      v{version}/
        data.parquet         ← the actual rows
  feature_views/
    {name}/
      v{version}/
        metadata.json        ← source groups, selected columns, label columns
        train_X.parquet      ← written by create_training_dataset()
        train_y.parquet
        test_X.parquet
        test_y.parquet
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from loguru import logger

from recsys_local.config import settings

if TYPE_CHECKING:
    import polars as pl


# ── helpers ───────────────────────────────────────────────────────────────────

def _to_pandas(df: "pd.DataFrame | pl.DataFrame") -> pd.DataFrame:
    """Accept either pandas or polars, always return pandas."""
    try:
        import polars as _pl  # noqa: PLC0415
        if isinstance(df, _pl.DataFrame):
            return df.to_pandas()
    except ImportError:
        pass
    return df


def _maybe_polars(df: pd.DataFrame, as_polars: bool) -> "pd.DataFrame | pl.DataFrame":
    if not as_polars:
        return df
    import polars as _pl  # noqa: PLC0415
    return _pl.from_pandas(df)


def _fg_dir(name: str, version: int) -> Path:
    return settings.OFFLINE_STORE_ROOT / "feature_groups" / name / f"v{version}"


def _fg_meta_path(name: str) -> Path:
    return settings.OFFLINE_STORE_ROOT / "feature_groups" / name / "metadata.json"


def _fv_dir(name: str, version: int) -> Path:
    return settings.OFFLINE_STORE_ROOT / "feature_views" / name / f"v{version}"


# ── FeatureViewQuery (mirrors hsfs Query / join chain) ────────────────────────

@dataclass
class FeatureViewQuery:
    """
    Lightweight stand-in for the hsfs Query object returned by
    FeatureGroup.select() / select_all().

    In Hopsworks, a Query object encodes a lazily-evaluated SQL join
    that the platform executes at Feature View creation time.
    Here we just record which (group, columns) pairs are involved so
    FeatureView.get_training_data() knows what to read and merge.

    Hopsworks equivalent
    --------------------
    trans_fg.select(["customer_id", "article_id"])
        .join(customers_fg.select(["age"]), on="customer_id")
    """

    _sources: list[tuple["FeatureGroup", list[str] | None]] = field(default_factory=list)

    def join(
        self,
        other: "FeatureViewQuery",
        on: str | list[str] | None = None,
    ) -> "FeatureViewQuery":
        """
        Hopsworks equivalent: query.join(other_fg.select([...]), on="key")
        """
        merged = FeatureViewQuery(_sources=list(self._sources))
        for source in other._sources:
            merged._sources.append(source)
        return merged


# ── FeatureGroup ──────────────────────────────────────────────────────────────

class FeatureGroup:
    """
    Local replacement for hsfs.feature_group.FeatureGroup.

    Hopsworks FeatureGroup persists data to a Hudi table in the Hive metastore
    (offline store) and optionally to RonDB (online store).  Here we persist
    to a Parquet file on disk.  The online-store mirror lives in
    recsys_local/feature_store/online.py (Redis).

    Hopsworks equivalent
    --------------------
    fs.get_or_create_feature_group(
        name="customers",
        version=1,
        primary_key=["customer_id"],
        online_enabled=True,
    )
    """

    def __init__(
        self,
        name: str,
        version: int,
        primary_key: list[str],
        description: str = "",
        online_enabled: bool = True,
    ) -> None:
        self.name = name
        self.version = version
        self.primary_key = primary_key
        self.description = description
        self.online_enabled = online_enabled
        self._data_path = _fg_dir(name, version) / "data.parquet"

    # ── write ─────────────────────────────────────────────────────────────────

    def insert(
        self,
        df: "pd.DataFrame | pl.DataFrame",
        write_options: dict | None = None,
        mode: str = "overwrite",
    ) -> None:
        """
        Write rows into this feature group.

        Parameters
        ----------
        df:
            pandas or polars DataFrame whose columns match this feature group.
        write_options:
            Accepted for API compatibility (ignored locally).
            Hopsworks uses this for Spark/Flink write configuration.
        mode:
            "overwrite" (default) replaces any existing data.
            "append" adds new rows, deduplicating on primary_key.

        Hopsworks equivalent
        --------------------
        feature_group.insert(df, wait=True)
        """
        pdf = _to_pandas(df)
        self._data_path.parent.mkdir(parents=True, exist_ok=True)

        if mode == "append" and self._data_path.exists():
            existing = pd.read_parquet(self._data_path)
            combined = pd.concat([existing, pdf], ignore_index=True)
            pdf = combined.drop_duplicates(subset=self.primary_key, keep="last")
            logger.debug(
                f"[{self.name}/v{self.version}] appended {len(df)} rows "
                f"→ {len(pdf)} total after dedup on {self.primary_key}"
            )
        else:
            logger.debug(
                f"[{self.name}/v{self.version}] writing {len(pdf)} rows (overwrite)"
            )

        pdf.to_parquet(self._data_path, index=False)

    # ── read ──────────────────────────────────────────────────────────────────

    def read(
        self,
        as_polars: bool = False,
        columns: list[str] | None = None,
    ) -> "pd.DataFrame | pl.DataFrame":
        """
        Read all rows from this feature group.

        Parameters
        ----------
        as_polars:
            Return a polars DataFrame instead of pandas.
        columns:
            Subset of columns to load.  None → all columns.

        Hopsworks equivalent
        --------------------
        feature_group.read()              # returns a Spark/pandas DataFrame
        feature_view.get_batch_data()     # after creating a feature view
        """
        if not self._data_path.exists():
            raise FileNotFoundError(
                f"Feature group '{self.name}' v{self.version} has no data yet. "
                f"Expected: {self._data_path}"
            )
        df = pd.read_parquet(self._data_path, columns=columns)
        logger.debug(f"[{self.name}/v{self.version}] read {len(df)} rows")
        return _maybe_polars(df, as_polars)

    # ── query builders (mirror hsfs select / join DSL) ─────────────────────────

    def select(self, features: list[str]) -> FeatureViewQuery:
        """
        Return a query restricted to the given columns.

        Hopsworks equivalent
        --------------------
        feature_group.select(["customer_id", "age", "club_member_status"])
        """
        return FeatureViewQuery(_sources=[(self, features)])

    def select_all(self) -> FeatureViewQuery:
        """
        Return a query covering every column in this feature group.

        Hopsworks equivalent
        --------------------
        feature_group.select_all()
        """
        return FeatureViewQuery(_sources=[(self, None)])

    def select_except(self, exclude: list[str]) -> FeatureViewQuery:
        """
        Return a query covering all columns except those in *exclude*.

        Hopsworks equivalent
        --------------------
        feature_group.select_except(["embeddings"])
        """
        if not self._data_path.exists():
            raise FileNotFoundError(
                f"Feature group '{self.name}' v{self.version} has no data yet."
            )
        all_cols = pd.read_parquet(self._data_path, columns=None).columns.tolist()
        kept = [c for c in all_cols if c not in exclude]
        return FeatureViewQuery(_sources=[(self, kept)])

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def delete(self) -> None:
        """
        Remove all data for this (name, version) from disk.

        Hopsworks equivalent
        --------------------
        feature_group.delete()
        """
        import shutil
        version_dir = _fg_dir(self.name, self.version)
        if version_dir.exists():
            shutil.rmtree(version_dir)
            logger.info(f"Deleted feature group '{self.name}' v{self.version}")
        else:
            logger.warning(f"Feature group '{self.name}' v{self.version} not found on disk")


# ── FeatureView ───────────────────────────────────────────────────────────────

class FeatureView:
    """
    Local replacement for hsfs.feature_view.FeatureView.

    In Hopsworks a Feature View is a server-side object that:
      - stores a join query across feature groups
      - materialises training datasets on demand
      - serves low-latency online feature vectors

    Here we store the join spec in a metadata.json file and materialise
    training datasets as Parquet files on the first call to
    create_training_dataset().  Online serving is handled separately by
    recsys_local/feature_store/online.py.

    Hopsworks equivalent
    --------------------
    fs.get_or_create_feature_view(
        name="ranking",
        query=selected_features,
        labels=["label"],
        version=1,
    )
    """

    def __init__(
        self,
        name: str,
        version: int,
        query: FeatureViewQuery,
        labels: list[str] | None = None,
        description: str = "",
    ) -> None:
        self.name = name
        self.version = version
        self.query = query
        self.labels = labels or []
        self.description = description
        self._dir = _fv_dir(name, version)

    @property
    def path(self) -> Path:
        """Directory on disk that holds this feature view's Parquet files."""
        return self._dir

    # ── materialise ───────────────────────────────────────────────────────────

    def create_training_dataset(
        self,
        test_size: float = 0.2,
        description: str = "",
    ) -> None:
        """
        Materialise a train/test split from the query and write to Parquet.

        This is a no-op if the split files already exist (idempotent).
        Call get_training_data() afterwards to load them into memory.

        Parameters
        ----------
        test_size:
            Fraction of rows held out for the test split.
        description:
            Stored in metadata for documentation purposes.

        Hopsworks equivalent
        --------------------
        feature_view.train_test_split(
            test_size=0.1,
            description="ranking model dataset",
        )
        """
        train_X_path = self._dir / "train_X.parquet"
        if train_X_path.exists():
            logger.debug(
                f"[FV:{self.name}/v{self.version}] training dataset already exists, skipping"
            )
            return

        df = self._materialise_query()
        self._dir.mkdir(parents=True, exist_ok=True)

        from sklearn.model_selection import train_test_split  # noqa: PLC0415

        if self.labels:
            missing = [c for c in self.labels if c not in df.columns]
            if missing:
                raise ValueError(
                    f"Label column(s) {missing} not found in feature view '{self.name}'. "
                    f"Available columns: {df.columns.tolist()}"
                )
            y = df[self.labels]
            X = df.drop(columns=self.labels)
        else:
            y = pd.DataFrame()
            X = df

        if not y.empty:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            y_train.to_parquet(self._dir / "train_y.parquet", index=False)
            y_test.to_parquet(self._dir / "test_y.parquet", index=False)
        else:
            X_train, X_test = train_test_split(X, test_size=test_size, random_state=42)

        X_train.to_parquet(train_X_path, index=False)
        X_test.to_parquet(self._dir / "test_X.parquet", index=False)

        meta = self._read_meta()
        meta["description"] = description
        meta["test_size"] = test_size
        meta["n_train"] = len(X_train)
        meta["n_test"] = len(X_test)
        self._write_meta(meta)

        logger.info(
            f"[FV:{self.name}/v{self.version}] materialised "
            f"{len(X_train)} train / {len(X_test)} test rows"
        )

    # ── read ──────────────────────────────────────────────────────────────────

    def get_training_data(
        self,
        as_polars: bool = False,
    ) -> tuple["pd.DataFrame | pl.DataFrame", "pd.DataFrame | pl.DataFrame"]:
        """
        Return (X_train, y_train) from the previously materialised dataset.

        Calls create_training_dataset() automatically if the files don't exist yet.

        Returns
        -------
        X_train:
            Feature matrix (all columns except labels).
        y_train:
            Label column(s), or an empty DataFrame if no labels were declared.

        Hopsworks equivalent
        --------------------
        X_train, X_test, y_train, y_test = feature_view.train_test_split(
            test_size=0.1
        )
        # or for retrieval (no labels):
        df = feature_view.get_batch_data()
        """
        train_X_path = self._dir / "train_X.parquet"
        if not train_X_path.exists():
            logger.info(
                f"[FV:{self.name}/v{self.version}] no materialised dataset found — "
                "running create_training_dataset() with default settings"
            )
            self.create_training_dataset()

        X_train = pd.read_parquet(train_X_path)
        train_y_path = self._dir / "train_y.parquet"
        y_train = pd.read_parquet(train_y_path) if train_y_path.exists() else pd.DataFrame()

        logger.debug(
            f"[FV:{self.name}/v{self.version}] loaded "
            f"X_train={X_train.shape}, y_train={y_train.shape}"
        )
        return _maybe_polars(X_train, as_polars), _maybe_polars(y_train, as_polars)

    def get_batch_data(self, as_polars: bool = False) -> "pd.DataFrame | pl.DataFrame":
        """
        Return the full joined DataFrame without a train/test split.

        Hopsworks equivalent
        --------------------
        feature_view.get_batch_data()
        """
        df = self._materialise_query()
        return _maybe_polars(df, as_polars)

    # ── internals ─────────────────────────────────────────────────────────────

    def _materialise_query(self) -> pd.DataFrame:
        """Execute the in-memory join described by self.query."""
        if not self.query._sources:
            raise ValueError(f"Feature view '{self.name}' has an empty query.")

        first_fg, first_cols = self.query._sources[0]
        result = first_fg.read(columns=first_cols)

        for fg, cols in self.query._sources[1:]:
            right = fg.read(columns=cols)
            # Find the common column(s) to join on (the shared primary key columns).
            join_keys = [c for c in result.columns if c in right.columns]
            if not join_keys:
                raise ValueError(
                    f"Cannot join feature group '{fg.name}' onto the accumulated result: "
                    f"no common columns found.\n"
                    f"  Left columns:  {result.columns.tolist()}\n"
                    f"  Right columns: {right.columns.tolist()}"
                )
            result = result.merge(right, on=join_keys, how="left")

        return result

    def _meta_path(self) -> Path:
        return self._dir / "metadata.json"

    def _read_meta(self) -> dict:
        p = self._meta_path()
        return json.loads(p.read_text()) if p.exists() else {}

    def _write_meta(self, meta: dict) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._meta_path().write_text(json.dumps(meta, indent=2))


# ── OfflineFeatureStore ───────────────────────────────────────────────────────

class OfflineFeatureStore:
    """
    Entry point for the local offline feature store.

    Mirrors the subset of the Hopsworks FeatureStore client API used by
    recsys/hopsworks_integration/feature_store.py, so callers in
    recsys_local/ can be written in the same pattern.

    Hopsworks equivalent
    --------------------
    project, fs = hopsworks_integration.get_feature_store()
    # fs is a hsfs.feature_store.FeatureStore instance
    """

    def __init__(self, root: Path | None = None) -> None:
        self._root = root or settings.OFFLINE_STORE_ROOT
        self._root.mkdir(parents=True, exist_ok=True)
        logger.info(f"OfflineFeatureStore rooted at {self._root}")

    # ── feature groups ────────────────────────────────────────────────────────

    def get_or_create_feature_group(
        self,
        name: str,
        version: int = 1,
        primary_key: list[str] | None = None,
        description: str = "",
        online_enabled: bool = True,
    ) -> FeatureGroup:
        """
        Return the FeatureGroup if it already has data on disk, otherwise
        create and register a new empty one.

        Parameters
        ----------
        name:
            Logical name, e.g. "customers", "articles", "ranking".
        version:
            Integer version.  Increment to keep old data intact.
        primary_key:
            Column(s) that uniquely identify a row.  Used for upsert dedup.
        description:
            Human-readable description persisted in metadata.json.
        online_enabled:
            When True, the caller is expected to also push data to the online
            store (Redis) via recsys_local/feature_store/online.py.
            This flag is recorded in metadata but has no effect here.

        Hopsworks equivalent
        --------------------
        fs.get_or_create_feature_group(
            name="customers",
            version=1,
            primary_key=["customer_id"],
            online_enabled=True,
        )
        """
        fg = FeatureGroup(
            name=name,
            version=version,
            primary_key=primary_key or [],
            description=description,
            online_enabled=online_enabled,
        )
        meta_path = _fg_meta_path(name)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            logger.debug(f"Loaded existing feature group metadata for '{name}'")
        else:
            meta = {
                "name": name,
                "primary_key": primary_key or [],
                "description": description,
                "online_enabled": online_enabled,
                "versions": [],
            }
            meta_path.parent.mkdir(parents=True, exist_ok=True)

        if version not in meta.get("versions", []):
            meta.setdefault("versions", []).append(version)
            meta_path.write_text(json.dumps(meta, indent=2))
            logger.info(f"Registered feature group '{name}' v{version}")

        return fg

    def get_feature_group(self, name: str, version: int = 1) -> FeatureGroup:
        """
        Return a FeatureGroup for an existing (name, version) pair.

        Raises FileNotFoundError if the data file does not exist on disk.

        Hopsworks equivalent
        --------------------
        fs.get_feature_group(name="transactions", version=1)
        """
        data_path = _fg_dir(name, version) / "data.parquet"
        if not data_path.exists():
            raise FileNotFoundError(
                f"Feature group '{name}' v{version} not found. "
                f"Expected: {data_path}\n"
                "Run the feature pipeline first (make feature-engineering)."
            )
        meta_path = _fg_meta_path(name)
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return FeatureGroup(
            name=name,
            version=version,
            primary_key=meta.get("primary_key", []),
            description=meta.get("description", ""),
            online_enabled=meta.get("online_enabled", True),
        )

    # ── feature views ─────────────────────────────────────────────────────────

    def create_feature_view(
        self,
        name: str,
        version: int = 1,
        query: FeatureViewQuery | None = None,
        labels: list[str] | None = None,
        description: str = "",
    ) -> FeatureView:
        """
        Create (or overwrite) a Feature View from a query and persist its
        metadata to disk.

        Parameters
        ----------
        name:
            Logical name, e.g. "retrieval", "ranking".
        version:
            Integer version.
        query:
            A FeatureViewQuery built via FeatureGroup.select() / .join().
            If None, an empty query is stored (useful for manual data loading).
        labels:
            Column(s) treated as prediction targets.  Separated from X in
            create_training_dataset() / get_training_data().
        description:
            Stored in metadata.json.

        Hopsworks equivalent
        --------------------
        fs.get_or_create_feature_view(
            name="ranking",
            query=selected_features,
            labels=["label"],
            version=1,
        )
        """
        fv = FeatureView(
            name=name,
            version=version,
            query=query or FeatureViewQuery(),
            labels=labels,
            description=description,
        )
        fv._dir.mkdir(parents=True, exist_ok=True)

        # Serialise the source spec so it can be reconstructed later.
        sources_meta = [
            {
                "fg_name": fg.name,
                "fg_version": fg.version,
                "columns": cols,
            }
            for fg, cols in (query._sources if query else [])
        ]
        fv._write_meta(
            {
                "name": name,
                "version": version,
                "description": description,
                "labels": labels or [],
                "sources": sources_meta,
            }
        )
        logger.info(f"Created feature view '{name}' v{version}")
        return fv

    def get_or_create_feature_view(
        self,
        name: str,
        version: int = 1,
        query: FeatureViewQuery | None = None,
        labels: list[str] | None = None,
        description: str = "",
    ) -> FeatureView:
        """
        Return an existing Feature View if its metadata exists on disk,
        otherwise create a new one.

        Hopsworks equivalent
        --------------------
        fs.get_or_create_feature_view(name="retrieval", query=..., version=1)
        """
        meta_path = _fv_dir(name, version) / "metadata.json"
        if meta_path.exists():
            return self.get_feature_view(name, version, query=query, labels=labels)
        return self.create_feature_view(
            name=name,
            version=version,
            query=query,
            labels=labels,
            description=description,
        )

    def get_feature_view(
        self,
        name: str,
        version: int = 1,
        query: FeatureViewQuery | None = None,
        labels: list[str] | None = None,
    ) -> FeatureView:
        """
        Load a previously created Feature View from its on-disk metadata.

        The *query* and *labels* parameters override whatever was persisted —
        pass them when you need a live FeatureGroup reference for joins.
        If omitted, the metadata values are used (labels only; query sources
        are not reconstructed from metadata — pass the query again for joins).

        Raises FileNotFoundError if the metadata file does not exist.

        Hopsworks equivalent
        --------------------
        fs.get_feature_view(name="retrieval", version=1)
        """
        meta_path = _fv_dir(name, version) / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Feature view '{name}' v{version} not found. "
                f"Expected: {meta_path}\n"
                "Run the feature pipeline first (make feature-engineering)."
            )
        meta = json.loads(meta_path.read_text())
        return FeatureView(
            name=name,
            version=version,
            query=query or FeatureViewQuery(),
            labels=labels if labels is not None else meta.get("labels", []),
            description=meta.get("description", ""),
        )


# ── module-level singleton ────────────────────────────────────────────────────

offline_store = OfflineFeatureStore()
