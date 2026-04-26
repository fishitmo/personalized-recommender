"""
FAISS-backed vector store — local replacement for the Hopsworks Embedding Index.

In the original stack, candidate item embeddings are stored in a Hopsworks
Feature Group with an EmbeddingIndex, exposed through a Feature View that
provides ANN (Approximate Nearest Neighbour) search:

    # Write (notebook 4_ip_computing_item_embeddings.ipynb)
    candidate_embeddings_fg = feature_store.create_candidate_embeddings_feature_group(
        fs=fs, df=embeddings_df, online_enabled=True
    )
    feature_view = feature_store.create_candidate_embeddings_feature_view(fs, fg)

    # Read (inference: ranking_transformer.py)
    neighbors = candidate_index.find_neighbors(query_emb, k=100)
    article_ids = [neighbor[0] for neighbor in neighbors]

    # Read (UI: recommenders.py)
    articles_fv.find_neighbors(description_embedding, k=25)

Here we use FAISS on disk.  Three index types are supported:

    "cosine" (default) — L2-normalise all vectors, then use IndexFlatIP.
                         cos_sim(a, b) = inner_product(a/|a|, b/|b|).
    "dot"              — IndexFlatIP with no normalisation.
    "l2"               — IndexFlatL2.

For N > 50 000 vectors (e.g. the full article catalogue), pass use_ivf=True to
build IndexIVFFlat instead of IndexFlat.  IVF clusters vectors at build time
and only probes a subset of clusters at query time (nprobe=10 by default),
trading a small accuracy hit for a large speed gain.

Storage layout
--------------
{VECTOR_STORE_ROOT}/{index_name}/
    index.faiss    ← FAISS binary index (portable, version-independent)
    ids.npy        ← str numpy array, position i → article_id
    metadata.json  ← dim, metric, n_vectors, index_type, build_timestamp
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from recsys_local.config import settings

if TYPE_CHECKING:
    import faiss as _faiss_type


# ── path helpers ──────────────────────────────────────────────────────────────

def _index_dir(index_name: str) -> Path:
    return settings.VECTOR_STORE_ROOT / index_name


def _index_path(index_name: str) -> Path:
    return _index_dir(index_name) / "index.faiss"


def _ids_path(index_name: str) -> Path:
    return _index_dir(index_name) / "ids.npy"


def _meta_path(index_name: str) -> Path:
    return _index_dir(index_name) / "metadata.json"


# ── VectorStore ───────────────────────────────────────────────────────────────

class VectorStore:
    """
    Thin wrapper around FAISS that mirrors the Hopsworks Embedding Index API.

    All public methods document their Hopsworks equivalent in the docstring so
    that scripts/create_embeddings.py and the serving layer remain easy to compare.
    """

    def __init__(self, root: Path | None = None) -> None:
        """
        Initialise the store rooted at settings.VECTOR_STORE_ROOT (or *root*).

        The root directory is created on first use; no connection is needed
        (unlike Hopsworks which requires hopsworks.login()).
        """
        self._root = root or settings.VECTOR_STORE_ROOT
        self._root.mkdir(parents=True, exist_ok=True)
        logger.info(f"VectorStore rooted at {self._root}")

    # ── write ─────────────────────────────────────────────────────────────────

    def build_index(
        self,
        index_name: str,
        embeddings: np.ndarray,
        article_ids: list[str],
        metric: str = "cosine",
        use_ivf: bool = False,
    ) -> None:
        """
        Build a FAISS index from *embeddings* and persist it to disk.

        Parameters
        ----------
        index_name:
            Logical name of the index, e.g. ``"candidate_embeddings"``.
            Stored under ``{VECTOR_STORE_ROOT}/{index_name}/``.
        embeddings:
            Float32 array of shape ``(N, D)``.  Converted to float32 automatically
            if a different dtype is provided.
        article_ids:
            List of N article ID strings in the same row order as *embeddings*.
        metric:
            Distance / similarity metric:
            - ``"cosine"`` (default) — L2-normalise then inner product.
            - ``"dot"``              — raw inner product, no normalisation.
            - ``"l2"``               — Euclidean distance.
        use_ivf:
            When ``True``, build ``IndexIVFFlat`` instead of ``IndexFlat``.
            Recommended for N > 50 000 (e.g. the full 105 K article catalogue).
            At query time, ``nprobe=10`` clusters are probed (speed vs. recall
            tradeoff).

        Hopsworks equivalent
        --------------------
        # Step 1 — Feature Group with EmbeddingIndex
        embedding_index = embedding.EmbeddingIndex()
        embedding_index.add_embedding("embeddings", dim)          # declare vector column
        candidate_embeddings_fg = fs.get_or_create_feature_group(
            name="candidate_embeddings",
            embedding_index=embedding_index,
            primary_key=["article_id"],
            online_enabled=True,
        )
        candidate_embeddings_fg.insert(df, wait=True)

        # Step 2 — Feature View (exposes find_neighbors())
        feature_view = fs.get_or_create_feature_view(
            name="candidate_embeddings", version=1,
            query=fg.select(["article_id"]),
        )
        """
        import faiss  # noqa: PLC0415

        t0 = time.time()
        embeddings = np.asarray(embeddings, dtype=np.float32)
        n, dim = embeddings.shape

        if len(article_ids) != n:
            raise ValueError(
                f"embeddings has {n} rows but article_ids has {len(article_ids)} entries."
            )

        # ── normalise for cosine similarity ───────────────────────────────────
        if metric == "cosine":
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            embeddings = embeddings / norms

        # ── choose FAISS index type ───────────────────────────────────────────
        if metric == "l2":
            if use_ivf:
                n_cells = max(4, int(np.sqrt(n)))
                quantiser = faiss.IndexFlatL2(dim)
                index = faiss.IndexIVFFlat(quantiser, dim, n_cells, faiss.METRIC_L2)
                index_type = f"IVFFlat_L2_cells={n_cells}"
            else:
                index = faiss.IndexFlatL2(dim)
                index_type = "FlatL2"
        else:
            # cosine (pre-normalised) and dot both use inner product
            if use_ivf:
                n_cells = max(4, int(np.sqrt(n)))
                quantiser = faiss.IndexFlatIP(dim)
                index = faiss.IndexIVFFlat(quantiser, dim, n_cells, faiss.METRIC_INNER_PRODUCT)
                index_type = f"IVFFlat_IP_cells={n_cells}"
            else:
                index = faiss.IndexFlatIP(dim)
                index_type = "FlatIP"

        # ── train (required for IVF) and add vectors ──────────────────────────
        if use_ivf:
            logger.debug(f"[{index_name}] Training IVF index on {n:,} vectors …")
            index.train(embeddings)

        index.add(embeddings)

        # ── persist ───────────────────────────────────────────────────────────
        idx_dir = _index_dir(index_name)
        idx_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(index, str(_index_path(index_name)))
        np.save(str(_ids_path(index_name)), np.array(article_ids, dtype=object))

        meta = {
            "index_name": index_name,
            "n_vectors": n,
            "dim": dim,
            "metric": metric,
            "index_type": index_type,
            "use_ivf": use_ivf,
            "build_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        _meta_path(index_name).write_text(json.dumps(meta, indent=2))

        elapsed = time.time() - t0
        logger.info(
            f"[{index_name}] built {index_type} index: "
            f"{n:,} vectors × dim={dim}, metric={metric}  ({elapsed:.1f}s)"
        )

    # ── read ──────────────────────────────────────────────────────────────────

    def query(
        self,
        index_name: str,
        query_vector: np.ndarray,
        k: int = 100,
    ) -> list[dict]:
        """
        Return the *k* nearest neighbours for a single query vector.

        Parameters
        ----------
        index_name:
            Logical name used in :meth:`build_index`.
        query_vector:
            1-D float array of shape ``(D,)`` or ``(1, D)``.
        k:
            Number of neighbours to return.

        Returns
        -------
        list[dict]
            ``[{"article_id": "...", "score": 0.92}, ...]`` sorted by *score*
            descending.  For ``metric="l2"`` the score is the *negative*
            L2 distance so that higher is always better.

        Hopsworks equivalent
        --------------------
        neighbors = candidate_index.find_neighbors(query_emb, k=k)
        article_ids = [neighbor[0] for neighbor in neighbors]
        # Hopsworks returns [(article_id, score), ...] as a list of 2-tuples.
        """
        index, ids, meta = self._load(index_name)
        qv = self._prepare_query(query_vector, meta["metric"])

        if meta["use_ivf"]:
            index.nprobe = 10  # probe 10 clusters — accuracy/speed tradeoff

        scores, positions = index.search(qv, k)
        scores = scores[0]
        positions = positions[0]

        results = []
        for pos, score in zip(positions, scores):
            if pos == -1:  # FAISS padding for IVF when fewer than k results
                break
            raw_score = float(-score) if meta["metric"] == "l2" else float(score)
            results.append({"article_id": str(ids[pos]), "score": raw_score})

        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    def batch_query(
        self,
        index_name: str,
        query_vectors: np.ndarray,
        k: int = 100,
    ) -> list[list[dict]]:
        """
        Return *k* nearest neighbours for a batch of query vectors in a single
        FAISS call (one matrix search — much faster than looping over queries).

        Parameters
        ----------
        index_name:
            Logical name used in :meth:`build_index`.
        query_vectors:
            2-D float array of shape ``(Q, D)`` — one row per query.
        k:
            Number of neighbours per query.

        Returns
        -------
        list[list[dict]]
            One inner list per query, each containing up to *k* dicts
            ``{"article_id": "...", "score": float}``, sorted descending.

        Hopsworks equivalent
        --------------------
        # Hopsworks has no batch find_neighbors; callers loop:
        for emb in query_embeddings:
            neighbors = candidate_index.find_neighbors(emb, k=k)
        """
        index, ids, meta = self._load(index_name)
        qvs = self._prepare_query(query_vectors, meta["metric"])

        if meta["use_ivf"]:
            index.nprobe = 10

        all_scores, all_positions = index.search(qvs, k)

        output: list[list[dict]] = []
        for row_scores, row_positions in zip(all_scores, all_positions):
            results = []
            for pos, score in zip(row_positions, row_scores):
                if pos == -1:
                    break
                raw_score = float(-score) if meta["metric"] == "l2" else float(score)
                results.append({"article_id": str(ids[pos]), "score": raw_score})
            results.sort(key=lambda x: x["score"], reverse=True)
            output.append(results)

        return output

    # ── management ────────────────────────────────────────────────────────────

    def list_indexes(self) -> list[str]:
        """
        Return the names of all indexes that have been built and saved to disk.

        Hopsworks equivalent
        --------------------
        # No direct equivalent — Hopsworks lists all feature groups with embedding
        # indexes via the Feature Store UI or hsfs client.
        """
        return [
            p.name
            for p in self._root.iterdir()
            if p.is_dir() and _index_path(p.name).exists()
        ]

    def get_metadata(self, index_name: str) -> dict:
        """
        Return the metadata dict saved at build time.

        Keys: index_name, n_vectors, dim, metric, index_type, use_ivf,
              build_timestamp.

        Hopsworks equivalent
        --------------------
        candidate_embeddings_fg.feature_store_name   # partial metadata only
        """
        mp = _meta_path(index_name)
        if not mp.exists():
            raise FileNotFoundError(
                f"No index named '{index_name}' found in {self._root}.\n"
                "Run build_index() first (make create-embeddings)."
            )
        return json.loads(mp.read_text())

    def delete_index(self, index_name: str) -> None:
        """
        Remove all files for *index_name* from disk.

        Hopsworks equivalent
        --------------------
        candidate_embeddings_fg.delete()
        feature_view.delete()
        """
        import shutil  # noqa: PLC0415

        idx_dir = _index_dir(index_name)
        if not idx_dir.exists():
            logger.warning(f"[{index_name}] index directory not found — nothing to delete")
            return

        shutil.rmtree(idx_dir)
        logger.info(f"[{index_name}] index deleted from {idx_dir}")

    # ── internals ─────────────────────────────────────────────────────────────

    def _load(self, index_name: str):
        """Load and return (faiss_index, ids_array, metadata_dict)."""
        import faiss  # noqa: PLC0415

        ip = _index_path(index_name)
        if not ip.exists():
            raise FileNotFoundError(
                f"FAISS index '{index_name}' not found at {ip}.\n"
                "Run build_index() first (make create-embeddings)."
            )
        index = faiss.read_index(str(ip))
        ids = np.load(str(_ids_path(index_name)), allow_pickle=True)
        meta = json.loads(_meta_path(index_name).read_text())
        return index, ids, meta

    @staticmethod
    def _prepare_query(vec: np.ndarray, metric: str) -> np.ndarray:
        """Ensure the query is float32 (Q, D) and normalised for cosine metric."""
        vec = np.asarray(vec, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec[None, :]  # (1, D)
        if metric == "cosine":
            norms = np.linalg.norm(vec, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            vec = vec / norms
        return vec


# ── module-level singleton ────────────────────────────────────────────────────

vector_store = VectorStore()
