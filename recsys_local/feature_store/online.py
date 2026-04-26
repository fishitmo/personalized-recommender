"""
Redis-backed online feature store — local replacement for the Hopsworks Online Feature Store.

In the original stack, Hopsworks uses RonDB (a high-throughput NDB cluster) as the online
store, accessed through the hsfs client with calls like:

    feature_view.get_feature_vector({"customer_id": "abc123"})
    feature_view.get_feature_vectors([{"customer_id": "abc"}, {"customer_id": "def"}])

Here we use Redis hashes with the key schema:

    {group_name}:{pk_value}

e.g.  "customers:abc123"  →  HSET with one field per feature column.

All values are JSON-encoded so that lists (embeddings), booleans, and None
survive the Redis round-trip without type loss.  numpy scalars and arrays are
normalised to plain Python types before serialisation.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import redis
from loguru import logger

from recsys_local.config import settings

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl


# ── JSON serialiser that handles numpy scalars / arrays ───────────────────────

def _json_default(obj: Any) -> Any:
    """Fallback encoder for json.dumps — converts numpy types to plain Python."""
    try:
        import numpy as np  # noqa: PLC0415
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
    except ImportError:
        pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def _encode(value: Any) -> str:
    return json.dumps(value, default=_json_default)


def _decode(raw: str | bytes | None) -> Any:
    if raw is None:
        return None
    return json.loads(raw)


def _to_pandas(df: "pd.DataFrame | pl.DataFrame") -> "pd.DataFrame":
    try:
        import polars as _pl  # noqa: PLC0415
        if isinstance(df, _pl.DataFrame):
            return df.to_pandas()
    except ImportError:
        pass
    return df


def _redis_key(group_name: str, pk_value: Any) -> str:
    return f"{group_name}:{pk_value}"


# ── OnlineFeatureStore ────────────────────────────────────────────────────────

class OnlineFeatureStore:
    """
    Thin wrapper around a Redis connection that stores and retrieves
    per-entity feature vectors as Redis hashes.

    Hopsworks equivalent
    --------------------
    The Hopsworks online store is accessed implicitly through a FeatureView:

        feature_view = fs.get_feature_view(name="customers", version=1)
        vector = feature_view.get_feature_vector({"customer_id": "abc"})

    Here the same operations are explicit and direct.
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
    ) -> None:
        """
        Connect to Redis and verify the connection with a PING.

        Parameters
        ----------
        host:
            Redis hostname.  Defaults to settings.REDIS_HOST.
        port:
            Redis port.  Defaults to settings.REDIS_PORT.

        Raises
        ------
        ConnectionError
            If Redis is not reachable, with a docker run command printed to
            stderr so the developer can start it immediately.
        """
        self._host = host or settings.REDIS_HOST
        self._port = port or settings.REDIS_PORT

        self._client = redis.Redis(
            host=self._host,
            port=self._port,
            decode_responses=True,  # all responses are str, not bytes
        )
        self._check_connection()

    def _check_connection(self) -> None:
        try:
            self._client.ping()
            logger.info(f"Connected to Redis at {self._host}:{self._port}")
        except (redis.ConnectionError, redis.TimeoutError) as exc:
            msg = (
                f"\n[OnlineFeatureStore] Cannot reach Redis at {self._host}:{self._port}.\n"
                "Start it with Docker:\n\n"
                f"  docker run -d --name redis -p {self._port}:6379 redis:7-alpine "
                f"--save 60 1\n\n"
                "Or via the project compose stack:\n\n"
                "  make services-up\n"
            )
            logger.error(msg)
            raise ConnectionError(msg) from exc

    # ── write ─────────────────────────────────────────────────────────────────

    def insert(
        self,
        group_name: str,
        primary_key: str,
        rows: list[dict],
        ttl_seconds: int | None = None,
    ) -> None:
        """
        Write a list of feature-row dicts to Redis as hashes in a single
        pipeline (one round-trip for the whole batch).

        Each row must contain the primary_key column.  All other columns
        become hash fields.  Values are JSON-encoded to preserve types.

        Parameters
        ----------
        group_name:
            Logical name of the feature group, e.g. "customers".
        primary_key:
            The column name whose value forms the Redis key suffix,
            e.g. "customer_id" → key "customers:abc123".
        rows:
            List of dicts, one per entity.  Must include *primary_key*.
        ttl_seconds:
            Optional TTL applied to each key after writing.
            None → keys persist indefinitely.

        Hopsworks equivalent
        --------------------
        feature_group.insert(df, wait=True)
        # Hopsworks writes to both the offline store (Hudi/Parquet) and,
        # when online_enabled=True, to the RonDB online store atomically.
        # Here, online and offline writes are explicit and separate.
        """
        if not rows:
            logger.debug(f"[{group_name}] insert called with 0 rows — nothing to do")
            return

        # Chunk into batches of 2000 to avoid overflowing the Redis send buffer
        # on large inserts (e.g. 105 K article rows with ~20 fields each).
        BATCH_SIZE = 2000
        for batch_start in range(0, len(rows), BATCH_SIZE):
            batch = rows[batch_start : batch_start + BATCH_SIZE]
            pipe = self._client.pipeline(transaction=False)
            for row in batch:
                pk_value = row.get(primary_key)
                if pk_value is None:
                    raise ValueError(
                        f"Row is missing primary key column '{primary_key}': {row}"
                    )
                key = _redis_key(group_name, pk_value)
                # Store every column except the primary key as a hash field.
                mapping = {
                    col: _encode(val)
                    for col, val in row.items()
                    if col != primary_key
                }
                if not mapping:
                    raise ValueError(
                        f"Row for key '{key}' has no feature columns after removing "
                        f"the primary key '{primary_key}'."
                    )
                pipe.hset(key, mapping=mapping)
                if ttl_seconds is not None:
                    pipe.expire(key, ttl_seconds)
            pipe.execute()

        logger.debug(
            f"[{group_name}] inserted {len(rows)} rows "
            f"(ttl={ttl_seconds}s, pk={primary_key})"
        )

    def insert_from_df(
        self,
        df: "pd.DataFrame | pl.DataFrame",
        group_name: str,
        primary_key: str,
        ttl_seconds: int | None = None,
    ) -> None:
        """
        Convenience wrapper: convert a pandas or polars DataFrame to a list
        of dicts then call insert().

        Parameters
        ----------
        df:
            pandas or polars DataFrame.
        group_name:
            Logical feature group name, e.g. "articles".
        primary_key:
            Column whose value identifies each entity, e.g. "article_id".
        ttl_seconds:
            Optional key expiry.

        Hopsworks equivalent
        --------------------
        feature_group.insert(df, wait=True)
        # Same as insert() above — the DataFrame path is the typical call site
        # in the feature pipeline.
        """
        pdf = _to_pandas(df)
        rows = pdf.to_dict(orient="records")
        self.insert(
            group_name=group_name,
            primary_key=primary_key,
            rows=rows,
            ttl_seconds=ttl_seconds,
        )
        logger.info(
            f"[{group_name}] inserted {len(rows)} rows from DataFrame "
            f"(pk={primary_key})"
        )

    # ── read ──────────────────────────────────────────────────────────────────

    def get_feature_vector(
        self,
        group_name: str,
        entity: dict[str, Any],
        features: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Retrieve the feature vector for a single entity.

        Parameters
        ----------
        group_name:
            Logical feature group name, e.g. "customers".
        entity:
            Dict with exactly one key — the primary key column and its value,
            e.g. {"customer_id": "abc123"}.
        features:
            Subset of feature names to return.  None → all stored features.

        Returns
        -------
        dict
            {feature_name: decoded_value, ...}

        Raises
        ------
        KeyError
            If the entity key does not exist in Redis.

        Hopsworks equivalent
        --------------------
        feature_view.get_feature_vector({"customer_id": "abc123"})
        """
        if len(entity) != 1:
            raise ValueError(
                f"entity must have exactly one key (the primary key), got: {entity}"
            )
        pk_col, pk_val = next(iter(entity.items()))
        key = _redis_key(group_name, pk_val)

        if features:
            raw_values = self._client.hmget(key, features)
            if all(v is None for v in raw_values):
                self._raise_missing(key, group_name, pk_col, pk_val)
            return {
                f: _decode(v)
                for f, v in zip(features, raw_values)
                if v is not None
            }
        else:
            raw = self._client.hgetall(key)
            if not raw:
                self._raise_missing(key, group_name, pk_col, pk_val)
            return {f: _decode(v) for f, v in raw.items()}

    def get_feature_vectors(
        self,
        group_name: str,
        entities: list[dict[str, Any]],
        features: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve feature vectors for multiple entities in a single Redis
        pipeline (one network round-trip).

        Parameters
        ----------
        group_name:
            Logical feature group name.
        entities:
            List of single-key dicts, e.g.
            [{"customer_id": "abc"}, {"customer_id": "def"}].
        features:
            Subset of feature names to return.  None → all stored features.

        Returns
        -------
        list[dict]
            One dict per entity, in the same order as *entities*.
            Entities not found in Redis yield an empty dict (rather than
            raising, so a partially-warm cache doesn't break a batch request).

        Hopsworks equivalent
        --------------------
        feature_view.get_feature_vectors(
            [{"customer_id": "abc"}, {"customer_id": "def"}]
        )
        """
        if not entities:
            return []

        pipe = self._client.pipeline(transaction=False)
        keys: list[str] = []
        for entity in entities:
            _, pk_val = next(iter(entity.items()))
            key = _redis_key(group_name, pk_val)
            keys.append(key)
            if features:
                pipe.hmget(key, features)
            else:
                pipe.hgetall(key)

        raw_results = pipe.execute()

        vectors: list[dict[str, Any]] = []
        for key, raw in zip(keys, raw_results):
            if features:
                # hmget returns a list aligned with *features*; None = missing field
                vec = {
                    f: _decode(v)
                    for f, v in zip(features, raw)
                    if v is not None
                }
            else:
                # hgetall returns a dict; empty dict = key not found
                vec = {f: _decode(v) for f, v in raw.items()}

            if not vec:
                logger.warning(
                    f"[{group_name}] key '{key}' not found in Redis — "
                    "returning empty dict for this entity"
                )
            vectors.append(vec)

        return vectors

    # ── delete ────────────────────────────────────────────────────────────────

    def delete_group(self, group_name: str) -> int:
        """
        Delete all keys belonging to a feature group (pattern "{group_name}:*").

        Uses SCAN to avoid blocking Redis on large keyspaces (safe for prod).

        Returns
        -------
        int
            Number of keys deleted.

        Hopsworks equivalent
        --------------------
        feature_group.delete()
        # In Hopsworks this deletes from both offline (Hudi) and online (RonDB).
        # Here it only clears the Redis keys; offline Parquet is managed separately
        # by FeatureGroup.delete() in offline.py.
        """
        pattern = f"{group_name}:*"
        deleted = 0
        cursor = 0
        while True:
            cursor, keys = self._client.scan(cursor=cursor, match=pattern, count=500)
            if keys:
                deleted += self._client.delete(*keys)
            if cursor == 0:
                break
        logger.info(f"[{group_name}] deleted {deleted} Redis keys (pattern={pattern})")
        return deleted

    # ── health ────────────────────────────────────────────────────────────────

    def health(self) -> bool:
        """
        Return True if Redis responds to PING, False otherwise.

        Hopsworks equivalent
        --------------------
        No direct equivalent — Hopsworks manages its own health internally.
        Useful for a FastAPI /health endpoint to confirm the online store
        is reachable before serving recommendations.
        """
        try:
            return self._client.ping()
        except (redis.ConnectionError, redis.TimeoutError):
            return False

    # ── internals ─────────────────────────────────────────────────────────────

    @staticmethod
    def _raise_missing(
        key: str, group_name: str, pk_col: str, pk_val: Any
    ) -> None:
        raise KeyError(
            f"[OnlineFeatureStore] Key '{key}' not found in Redis.\n"
            f"  group_name : {group_name}\n"
            f"  {pk_col}   : {pk_val}\n"
            "Possible causes:\n"
            "  1. The feature pipeline has not been run yet  →  make feature-engineering\n"
            "  2. The entity ID does not exist in the dataset\n"
            "  3. A TTL expired and the key was evicted\n"
        )


# ── module-level singleton ────────────────────────────────────────────────────
# Wrapped in try/except so that importing this module never raises when Redis
# is not running.  Code that needs the singleton should check for None.

try:
    online_store: OnlineFeatureStore | None = OnlineFeatureStore()
except ConnectionError:
    online_store = None
    logger.warning(
        "online_store singleton is None — Redis is not reachable. "
        "Start Redis with: make services-up"
    )
