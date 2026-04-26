"""
MIGRATION GUIDE: Hopsworks → Open-Source Local Stack
=====================================================

This file documents every Hopsworks API call that was replaced when building
the local stack alongside the original recsys/ package.

Each section shows the original Hopsworks call (BEFORE) and the open-source
replacement (AFTER), with the files where each lives.

No code in this file is executable — it is documentation only.

Replacement map
---------------
  Hopsworks Feature Store (offline)  →  Parquet files on disk
                                         recsys_local/feature_store/offline.py

  Hopsworks Feature Store (online)   →  Redis hashes
                                         recsys_local/feature_store/online.py

  Hopsworks Model Registry           →  MLflow (sqlite:///mlruns.db)
                                         recsys_local/model_registry/registry.py

  Hopsworks Embedding Index / ANN    →  FAISS on disk
                                         recsys_local/vector_store/faiss_store.py

  Hopsworks KServe deployments       →  FastAPI (single process)
                                         recsys_local/serving/server.py
"""


# ═══════════════════════════════════════════════════════════════════════════════
# 1. CONNECTING TO THE FEATURE STORE
# ═══════════════════════════════════════════════════════════════════════════════
"""
BEFORE (Hopsworks) — recsys/hopsworks_integration/feature_store.py
-------------------------------------------------------------------
    import hopsworks

    def get_feature_store():
        if settings.HOPSWORKS_API_KEY:
            project = hopsworks.login(
                api_key_value=settings.HOPSWORKS_API_KEY.get_secret_value()
            )
        else:
            project = hopsworks.login()          # uses cached key
        return project, project.get_feature_store()

    # Called from every notebook and script:
    project, fs = hopsworks_integration.get_feature_store()

AFTER (open-source) — recsys_local/feature_store/offline.py + online.py
-------------------------------------------------------------------------
    from recsys_local.feature_store.offline import OfflineFeatureStore
    from recsys_local.feature_store.online import OnlineFeatureStore

    offline = OfflineFeatureStore()          # reads/writes Parquet on disk
    online  = OnlineFeatureStore()           # reads/writes Redis hashes
    # No API key, no network call, no login.

CHANGE: hopsworks.login() authenticated to a cloud project and returned a
        handle to a remote feature store.  OfflineFeatureStore and
        OnlineFeatureStore are plain Python classes — instantiating them
        opens no network connection beyond the local Redis ping.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CREATE FEATURE GROUP AND INSERT DATA
# ═══════════════════════════════════════════════════════════════════════════════
"""
BEFORE (Hopsworks) — recsys/hopsworks_integration/feature_store.py
-------------------------------------------------------------------
    # Offline + online in one call (Hopsworks handles both internally):
    customers_fg = fs.get_or_create_feature_group(
        name="customers",
        description="Customers data including age and postal code",
        version=1,
        primary_key=["customer_id"],
        online_enabled=True,           # also writes to RonDB
    )
    customers_fg.insert(df, wait=True) # blocks until Spark job finishes

AFTER (open-source) — scripts/run_feature_pipeline.py
------------------------------------------------------
    from recsys_local.feature_store.offline import OfflineFeatureStore
    from recsys_local.feature_store.online  import OnlineFeatureStore

    offline = OfflineFeatureStore()
    online  = OnlineFeatureStore()

    # Offline write (Parquet):
    customers_fg = offline.get_or_create_feature_group(
        name="customers",
        version=1,
        primary_key=["customer_id"],
        description="Customers data including age and postal code",
        online_enabled=True,
    )
    customers_fg.insert(customers_df)

    # Online write (Redis hashes, one hash per customer_id):
    online.insert_from_df(
        customers_df,
        group_name="customers",
        primary_key="customer_id",
    )

CHANGE: Hopsworks combines offline (Hudi/Hive) and online (RonDB) writes in a
        single .insert() call backed by a Spark job.  The local stack uses two
        explicit calls: a Parquet write for the offline store and a Redis
        pipeline write for the online store — both synchronous and instant.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# 3. READ FEATURE GROUP FOR TRAINING
# ═══════════════════════════════════════════════════════════════════════════════
"""
BEFORE (Hopsworks) — recsys/features/ranking.py
------------------------------------------------
    # Hopsworks returns a Spark DataFrame; .read() pulls it into memory.
    trans_df = trans_fg.select(
        ["article_id", "customer_id"]
    ).read(dataframe_type="polars")

    articles_df = articles_fg.select_except(
        ["article_description", "embeddings", "image_url"]
    ).read(dataframe_type="polars")

    customers_df = customers_fg.select(
        ["customer_id", "age"]
    ).read(dataframe_type="polars")

AFTER (open-source) — recsys_local/feature_store/offline.py
------------------------------------------------------------
    # Identical call signature; reads from Parquet instead of Hudi/Hive.
    trans_fg     = offline.get_feature_group("transactions", version=1)
    articles_fg  = offline.get_feature_group("articles",     version=1)
    customers_fg = offline.get_feature_group("customers",    version=1)

    trans_df     = trans_fg.read(columns=["customer_id", "article_id"])
    articles_df  = articles_fg.read()          # all columns
    customers_df = customers_fg.read(columns=["customer_id", "age"])

    # Column projection and polars output also supported:
    # fg.read(as_polars=True, columns=["col_a", "col_b"])

CHANGE: The API surface is intentionally identical so training scripts can be
        ported with minimal edits.  Internally, Hopsworks executes a Hive/Spark
        query; the local store calls pd.read_parquet() on the cached file.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# 4. ONLINE FEATURE LOOKUP AT INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════
"""
BEFORE (Hopsworks) — recsys/inference/ranking_transformer.py
-------------------------------------------------------------
    # Single entity:
    customer_features = self.customer_fv.get_feature_vector(
        {"customer_id": customer_id},
        return_type="pandas",
    )
    age = customer_features.age.values[0]

    # Per-article in a loop (one network round-trip per article):
    articles_data = [
        self.articles_fv.get_feature_vector({"article_id": item_id})
        for item_id in item_id_list
    ]

AFTER (open-source) — recsys_local/serving/server.py + online.py
-----------------------------------------------------------------
    from recsys_local.feature_store.online import OnlineFeatureStore

    online = OnlineFeatureStore()

    # Single entity (one Redis HGETALL):
    feats = online.get_feature_vector(
        "customers", {"customer_id": customer_id}
    )
    age = float(feats["age"])

    # Batch — all articles in a single Redis pipeline round-trip:
    art_feats = online.get_feature_vectors(
        "articles",
        [{"article_id": aid} for aid in item_id_list],
    )

CHANGE: Hopsworks routes single-entity lookups to RonDB over gRPC; the local
        stack uses Redis HGETALL (single) and a pipelined HGETALL batch (batch).
        The batch call replaces an O(N) loop with a single network round-trip.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# 5. SAVE MODEL TO REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════
"""
BEFORE (Hopsworks) — recsys/hopsworks_integration/two_tower_serving.py
                    + recsys/hopsworks_integration/ranking_serving.py
-----------------------------------------------------------------------
    # PyTorch / TensorFlow model:
    mr_query_model = mr.tensorflow.create_model(
        name="query_model",
        description="Model that generates query embeddings",
        input_example=query_example,
        feature_view=feature_view,
    )
    mr_query_model.save(local_model_path)   # uploads to Hopsworks Model Registry

    # Sklearn / Python model (CatBoost):
    ranking_model = mr.python.create_model(
        name="ranking_model",
        metrics={"fscore": 0.91},
        input_example=X_train.sample().to_dict("records"),
        feature_view=feature_view,
    )
    ranking_model.save(str(model_dir))

AFTER (open-source) — recsys_local/model_registry/registry.py
--------------------------------------------------------------
    from recsys_local.model_registry import ModelRegistry

    registry = ModelRegistry()   # connects to sqlite:///mlruns.db

    # PyTorch model (TwoTowerModel):
    run_id = registry.save_torch_model(
        model=model.cpu(),
        name=settings.QUERY_MODEL_NAME,        # "query_model"
        metrics={"train_loss": best_loss},
        params={"embedding_dim": 16, "num_epochs": 10, ...},
        tags={"model_type": "two_tower"},
    )

    # Sklearn-compatible model (CatBoost):
    run_id = registry.save_sklearn_model(
        model=catboost_model,
        name=settings.RANKING_MODEL_NAME,      # "ranking_model"
        metrics={"val_auc": 0.83, "best_iteration": 299},
        params={"iterations": "300", "depth": "6"},
    )

CHANGE: Hopsworks uploads model files to its own artifact store and links them
        to a Feature View for lineage.  MLflow serialises models to the local
        mlruns/ directory (cloudpickle for PyTorch, pickle for sklearn) and
        registers them by name + version in a SQLite database.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# 6. LOAD MODEL FOR INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════
"""
BEFORE (Hopsworks) — recsys/hopsworks_integration/two_tower_serving.py
-----------------------------------------------------------------------
    # Latest version of a model:
    models = mr.get_models(name="candidate_model")
    latest_model = max(models, key=lambda m: m.version)
    model_path = latest_model.download()           # downloads to a temp dir
    candidate_model = tf.saved_model.load(model_path)

    # Specific version:
    query_model = mr.get_model(name="query_model", version=1).download()

    # Best model by metric:
    best = mr.get_best_model(
        name="ranking_model", metric="fscore", direction="max"
    )
    model_dir = best.download()

AFTER (open-source) — recsys_local/model_registry/registry.py
--------------------------------------------------------------
    from recsys_local.model_registry import ModelRegistry

    registry = ModelRegistry()

    # PyTorch — loads directly into memory (no temp dir):
    query_model = registry.load_torch_model(
        name=settings.QUERY_MODEL_NAME,    # "query_model"
        version="latest",                  # or an integer version
    )
    query_model.eval()

    # Sklearn/CatBoost:
    ranking_model = registry.load_sklearn_model(
        name=settings.RANKING_MODEL_NAME,  # "ranking_model"
        version="latest",
    )

CHANGE: Hopsworks downloads model files from the remote registry to a temp dir,
        then the caller loads them with the appropriate framework API.  MLflow's
        load_model() resolves the artifact URI and deserialises in one call —
        the caller receives a ready-to-use Python object.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# 7. BUILD VECTOR INDEX (CANDIDATE EMBEDDINGS)
# ═══════════════════════════════════════════════════════════════════════════════
"""
BEFORE (Hopsworks) — recsys/hopsworks_integration/feature_store.py
                    + notebook 4_ip_computing_item_embeddings.ipynb
-------------------------------------------------------------------
    from hsfs import embedding

    # Declare a vector column on the Feature Group:
    embedding_index = embedding.EmbeddingIndex()
    embedding_index.add_embedding(
        "embeddings",                         # column name
        settings.TWO_TOWER_MODEL_EMBEDDING_SIZE,  # 16
    )

    candidate_embeddings_fg = fs.get_or_create_feature_group(
        name="candidate_embeddings",
        embedding_index=embedding_index,       # builds ANN index on insert
        primary_key=["article_id"],
        version=1,
        online_enabled=True,
    )
    candidate_embeddings_fg.insert(embeddings_df, wait=True)

    # Expose as a Feature View for find_neighbors():
    feature_view = fs.get_or_create_feature_view(
        name="candidate_embeddings",
        version=1,
        query=candidate_embeddings_fg.select(["article_id"]),
    )

AFTER (open-source) — recsys_local/vector_store/faiss_store.py
--------------------------------------------------------------
    from recsys_local.vector_store import VectorStore
    import numpy as np

    vstore = VectorStore()   # rooted at settings.VECTOR_STORE_ROOT

    # embeddings: np.ndarray shape (N, 16), dtype float32
    # article_ids: list[str], length N
    vstore.build_index(
        index_name=settings.ITEM_INDEX_NAME,   # "candidate_embeddings"
        embeddings=embeddings,
        article_ids=article_ids,
        metric="cosine",
        use_ivf=(len(article_ids) > 50_000),   # IVFFlat for large sets
    )
    # Writes: index.faiss, ids.npy, metadata.json to
    #         data/feature_store/vectors/candidate_embeddings/

CHANGE: Hopsworks builds an approximate-nearest-neighbour index (Lucene-based)
        inside its online store automatically on insert.  The local stack uses
        FAISS (IndexFlatIP for small sets, IndexIVFFlat for >50 K vectors) saved
        as binary files on disk with a side-car ids.npy for the ID mapping.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# 8. ANN QUERY AT INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════
"""
BEFORE (Hopsworks) — recsys/inference/ranking_transformer.py
                    + recsys/ui/recommenders.py
-------------------------------------------------------------
    # In ranking_transformer.py (query vector already computed):
    neighbors = self.candidate_index.find_neighbors(
        inputs["query_emb"],
        k=100,
    )
    item_id_list = [neighbor[0] for neighbor in neighbors]
    # Returns list of (article_id, score) 2-tuples.

    # In recommenders.py (description embedding from SentenceTransformer):
    results = articles_fv.find_neighbors(description_embedding, k=25)

AFTER (open-source) — recsys_local/vector_store/faiss_store.py
--------------------------------------------------------------
    from recsys_local.vector_store import VectorStore
    import numpy as np

    vstore = VectorStore()

    # Single query (returns list[dict]):
    results = vstore.query(
        index_name=settings.ITEM_INDEX_NAME,
        query_vector=query_emb,   # np.ndarray shape (16,), float32
        k=100,
    )
    # results = [{"article_id": "725663001", "score": 0.9657}, ...]
    # Sorted by score descending; score = cosine similarity in [0, 1].

    # Batch query — multiple user embeddings in one FAISS call:
    batch_results = vstore.batch_query(
        index_name=settings.ITEM_INDEX_NAME,
        query_vectors=query_embs,  # np.ndarray shape (Q, 16)
        k=100,
    )
    # batch_results[i] is the result list for query_embs[i].

CHANGE: Hopsworks exposes ANN search through a Feature View method that routes
        to the online store's built-in Lucene index over gRPC.  The local stack
        calls FAISS's index.search() directly in-process — no network hop,
        sub-millisecond latency for 100 K vectors on CPU.
"""
