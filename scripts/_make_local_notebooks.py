"""Build all 7 _local notebooks by transforming the originals."""
import sys, json, copy, shutil, glob
sys.stdout.reconfigure(encoding='utf-8')

NB_DIR = 'notebooks'


def load(name):
    path = glob.glob(f'{NB_DIR}/{name}')[0]
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save(nb, name):
    path = f'{NB_DIR}/{name}'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f'  wrote {path}')


def code_cell(src, cell_id=None):
    lines = src.strip('\n').split('\n')
    return {
        'cell_type': 'code', 'execution_count': None,
        'id': cell_id or 'lc-' + str(abs(hash(src)))[:8],
        'metadata': {}, 'outputs': [],
        'source': [l + '\n' if i < len(lines)-1 else l for i, l in enumerate(lines)],
    }


def get_source(cell):
    return ''.join(cell.get('source', []))


def set_source(cell, src):
    lines = src.strip('\n').split('\n')
    c = copy.deepcopy(cell)
    c['source'] = [l + '\n' if i < len(lines)-1 else l for i, l in enumerate(lines)]
    c['outputs'] = []
    c['execution_count'] = None
    return c


def clone(nb):
    return copy.deepcopy(nb)


# ── NB1: copy as-is ──────────────────────────────────────────────────────────
print('NB1')
shutil.copy(f'{NB_DIR}/1_fp_computing_features.ipynb',
            f'{NB_DIR}/1_fp_computing_features_local.ipynb')
print('  copied 1_fp_computing_features_local.ipynb')


# ── NB2: retrieval training → local PyTorch two-tower ────────────────────────
print('NB2')
nb2 = load('2_tp_training_retrieval_model.ipynb')
out2 = clone(nb2)
out2['cells'] = []
out2['cells'].append(code_cell(
    'import os\nos.environ["USE_TF"]="0"\nos.environ["USE_TORCH"]="1"', 'nb2-env'))

SKIP2 = {'ItemTowerFactory', 'TwoTowerFactory'}

for cell in nb2['cells']:
    src = get_source(cell)
    ctype = cell['cell_type']
    if ctype == 'markdown':
        out2['cells'].append(copy.deepcopy(cell))
        continue
    if any(k in src for k in SKIP2):
        continue
    if 'notebook_start_time' in src or 'is_google_colab' in src or 'root_dir' in src:
        out2['cells'].append(set_source(cell, src))
        continue
    if 'from recsys import' in src or ('%load_ext' in src and 'warnings' in src):
        out2['cells'].append(set_source(cell, (
            '%load_ext autoreload\n%autoreload 2\n'
            'import sys, warnings\nfrom pathlib import Path\nfrom pprint import pprint\n'
            'warnings.filterwarnings("ignore")\n'
            'import numpy as np, pandas as pd, torch\nfrom loguru import logger\n'
            'ROOT = Path().absolute().parent\n'
            'if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))\n'
            'if str(ROOT/"scripts") not in sys.path: sys.path.insert(0, str(ROOT/"scripts"))\n'
            'import train_two_tower as _tt\n'
            'from recsys_local.config import settings\n'
            'from recsys_local.feature_store.offline import OfflineFeatureStore\n'
            'from recsys_local.model_registry import ModelRegistry'
        )))
        continue
    if 'pprint(dict(settings))' in src:
        out2['cells'].append(set_source(cell, 'pprint(dict(settings))'))
        continue
    if 'get_feature_store' in src:
        out2['cells'].append(set_source(cell, (
            'from recsys_local.feature_store.offline import OfflineFeatureStore\n'
            'from recsys_local.model_registry import ModelRegistry\n'
            'offline  = OfflineFeatureStore()\nregistry = ModelRegistry()\n'
            'logger.info("Local feature store and model registry ready.")'
        )))
        continue
    if 'create_retrieval_feature_view' in src:
        out2['cells'].append(set_source(cell, (
            'feature_view = offline.get_feature_view("retrieval", version=1)\n'
            'logger.info(f"Feature view \'{feature_view.name}\' v{feature_view.version} ready.")'
        )))
        continue
    if 'get_batch_data' in src:
        out2['cells'].append(set_source(cell, 'feature_view.get_batch_data().head()'))
        continue
    if 'TwoTowerDataset' in src:
        out2['cells'].append(set_source(cell, (
            'fv_dir = feature_view.path\n'
            'train_df = pd.read_parquet(fv_dir / "train_X.parquet")\n'
            'val_df   = pd.read_parquet(fv_dir / "val_X.parquet")\n'
            'articles_fg = offline.get_feature_group("articles", version=1)\n'
            'art_df = articles_fg.read(columns=["article_id","embeddings"])\n'
            'art_ids = art_df["article_id"].astype(str).tolist()\n'
            'emb_matrix = np.stack(art_df["embeddings"].tolist()).astype(np.float32)\n'
            'art_id_to_idx = {a: i for i, a in enumerate(art_ids)}\n'
            'age_mean = float(train_df["age"].mean())\n'
            'age_std  = float(train_df["age"].std()) + 1e-8\n'
            'train_ds = _tt.InteractionDataset(train_df, emb_matrix, art_id_to_idx, age_mean, age_std, seed=42)\n'
            'val_ds   = _tt.InteractionDataset(val_df,   emb_matrix, art_id_to_idx, age_mean, age_std, seed=99)\n'
            'logger.info(f"Train: {len(train_ds):,}  Val: {len(val_ds):,}")'
        )))
        continue
    if 'Training samples' in src:
        out2['cells'].append(set_source(cell, (
            'from torch.utils.data import DataLoader\n'
            'logger.info(f"Training samples:   {len(train_ds):,}")\n'
            'logger.info(f"Validation samples: {len(val_ds):,}")\n'
            'logger.info(f"Number of articles: {len(art_ids):,}")'
        )))
        continue
    if 'properties["train_df"]' in src:
        out2['cells'].append(set_source(cell, 'train_df.head()'))
        continue
    if 'QueryTowerFactory' in src:
        out2['cells'].append(set_source(cell, (
            'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
            'model = _tt.TwoTowerModel(\n'
            '    user_dim=_tt.USER_DIM, item_dim=_tt.ITEM_DIM,\n'
            '    embedding_dim=settings.TWO_TOWER_MODEL_EMBEDDING_SIZE,\n'
            ').to(device)\n'
            'logger.info(f"TwoTowerModel ready: device={device}, '
            'params={sum(p.numel() for p in model.parameters()):,}")'
        )))
        continue
    if 'TwoTowerTrainer' in src or ('trainer.train' in src and 'val_ds' in src):
        out2['cells'].append(set_source(cell, (
            'train_loader = DataLoader(train_ds, batch_size=settings.TWO_TOWER_MODEL_BATCH_SIZE,\n'
            '                          shuffle=True, num_workers=0)\n'
            'val_loader   = DataLoader(val_ds,   batch_size=settings.TWO_TOWER_MODEL_BATCH_SIZE,\n'
            '                          shuffle=False, num_workers=0)\n'
            'best_loss = _tt.train(model, train_loader, val_loader, device)\n'
            'logger.info(f"Training complete — best_train_loss={best_loss:.4f}")'
        )))
        continue
    if 'matplotlib' in src or 'history.history' in src:
        out2['cells'].append(set_source(cell, '# Loss printed per epoch above. (Plot omitted)'))
        continue
    if 'get_model_registry' in src:
        continue
    if ('HopsworksQueryModel' in src or 'query_model.register' in src or
            'HopsworksCandidateModel' in src or 'item_model.register' in src):
        out2['cells'].append(set_source(cell, (
            'run_id = registry.save_torch_model(\n'
            '    model=model.cpu(), name=settings.QUERY_MODEL_NAME,\n'
            '    metrics={"train_loss": float(best_loss)},\n'
            '    params={"embedding_dim": settings.TWO_TOWER_MODEL_EMBEDDING_SIZE,\n'
            '            "user_dim": _tt.USER_DIM, "item_dim": _tt.ITEM_DIM,\n'
            '            "num_epochs": settings.TWO_TOWER_NUM_EPOCHS},\n'
            ')\n'
            'logger.info(f"Model saved to MLflow — run_id={run_id}")'
        )))
        continue
    if 'Inspecting' in src and 'Hopsworks' in src:
        out2['cells'].append(set_source(cell, (
            'from mlflow.tracking import MlflowClient\n'
            'for v in MlflowClient().search_model_versions(f"name=\'{settings.QUERY_MODEL_NAME}\'"):\n'
            '    print(f"  v{v.version}  status={v.status}")'
        )))
        continue
    if 'notebook_end_time' in src:
        out2['cells'].append(set_source(cell, src))
        continue
    out2['cells'].append(set_source(cell, src))
save(out2, '2_fp_feature_pipeline_local.ipynb')


# ── NB3: ranking training ─────────────────────────────────────────────────────
print('NB3')
nb3 = load('3_tp_training_ranking_model.ipynb')
out3 = clone(nb3)
out3['cells'] = []
for cell in nb3['cells']:
    src = get_source(cell)
    ctype = cell['cell_type']
    if ctype == 'markdown':
        out3['cells'].append(copy.deepcopy(cell))
        continue
    if 'notebook_start_time' in src or 'is_google_colab' in src or 'root_dir' in src:
        out3['cells'].append(set_source(cell, src))
        continue
    if 'from recsys import' in src or ('%load_ext' in src and 'warnings' in src):
        out3['cells'].append(set_source(cell, (
            '%load_ext autoreload\n%autoreload 2\n'
            'import sys, warnings, math\nfrom pathlib import Path\nfrom pprint import pprint\n'
            'warnings.filterwarnings("ignore")\n'
            'import numpy as np, pandas as pd\nfrom loguru import logger\n'
            'from sklearn.metrics import classification_report, roc_auc_score\n'
            'ROOT = Path().absolute().parent\n'
            'if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))\n'
            'if str(ROOT/"scripts") not in sys.path: sys.path.insert(0, str(ROOT/"scripts"))\n'
            'import train_ranking as _tr\n'
            'from recsys_local.config import settings\n'
            'from recsys_local.feature_store.offline import OfflineFeatureStore\n'
            'from recsys_local.model_registry import ModelRegistry'
        )))
        continue
    if 'pprint(dict(settings))' in src:
        out3['cells'].append(set_source(cell, 'pprint(dict(settings))'))
        continue
    if 'get_feature_store' in src:
        out3['cells'].append(set_source(cell, (
            'offline  = OfflineFeatureStore()\n'
            'registry = ModelRegistry()\n'
            'logger.info("Local stores ready.")'
        )))
        continue
    if 'create_ranking_feature_views' in src:
        out3['cells'].append(set_source(cell, (
            'feature_view_ranking = offline.get_feature_view("ranking", version=1)\n'
            'logger.info(f"Ranking feature view ready: {feature_view_ranking.path}")'
        )))
        continue
    if 'train_test_split' in src and 'feature_view' in src:
        out3['cells'].append(set_source(cell, (
            'X_train, y_train = feature_view_ranking.get_training_data()\n'
            'fv_dir = feature_view_ranking.path\n'
            'X_test = pd.read_parquet(fv_dir / "test_X.parquet")\n'
            'y_test = pd.read_parquet(fv_dir / "test_y.parquet")\n'
            '# Add month_sin/cos (Hopsworks on-demand UDF → computed from transactions)\n'
            'trans_fg = offline.get_feature_group("transactions", version=1)\n'
            'trans_df = trans_fg.read(columns=["customer_id","month"])\n'
            'C = 2.0*math.pi/12.0\n'
            'trans_df["month_sin"] = np.sin(trans_df["month"]*C)\n'
            'trans_df["month_cos"] = np.cos(trans_df["month"]*C)\n'
            'ctx = trans_df.groupby("customer_id")[["month_sin","month_cos"]].mean().reset_index()\n'
            'def _add_month(df):\n'
            '    m = df.reset_index(drop=True).merge(ctx, on="customer_id", how="left")\n'
            '    m["month_sin"] = m["month_sin"].fillna(0.0)\n'
            '    m["month_cos"] = m["month_cos"].fillna(1.0)\n'
            '    return m[_tr.FEATURE_COLS]\n'
            'X_train = _add_month(X_train); X_test = _add_month(X_test)\n'
            'y_train = y_train["label"].astype(int); y_test = y_test["label"].astype(int)\n'
            'X_train.head(3)'
        )))
        continue
    if 'y_train.head' in src:
        out3['cells'].append(set_source(cell, 'y_train.head(3).to_frame()'))
        continue
    if 'RankingModelFactory' in src:
        out3['cells'].append(set_source(cell, (
            'from catboost import CatBoostClassifier, Pool\n'
            'model = CatBoostClassifier(**_tr.CATBOOST_PARAMS)'
        )))
        continue
    if 'trainer.fit' in src:
        out3['cells'].append(set_source(cell, (
            'pool_train = Pool(X_train, y_train, cat_features=_tr.CAT_FEATURE_INDICES)\n'
            'pool_eval  = Pool(X_test,  y_test,  cat_features=_tr.CAT_FEATURE_INDICES)\n'
            'model.fit(pool_train, eval_set=pool_eval, use_best_model=True)'
        )))
        continue
    if 'trainer.evaluate' in src:
        out3['cells'].append(set_source(cell, (
            'preds  = model.predict(pool_eval)\n'
            'probas = model.predict_proba(X_test)[:,1]\n'
            'val_auc = roc_auc_score(y_test, probas)\n'
            'logger.info(f"Validation AUC: {val_auc:.4f}")\n'
            'logger.info(classification_report(y_test, preds))\n'
            'metrics = {"val_auc": val_auc, "best_iteration": int(model.best_iteration_)}'
        )))
        continue
    if 'get_feature_importance' in src:
        out3['cells'].append(set_source(cell, (
            'dict(sorted(zip(_tr.FEATURE_COLS, model.get_feature_importance()),\n'
            '           key=lambda kv: kv[1], reverse=True))'
        )))
        continue
    if 'get_model_registry' in src:
        continue
    if 'HopsworksRankingModel' in src or 'ranking_module.register' in src:
        out3['cells'].append(set_source(cell, (
            'run_id = registry.save_sklearn_model(\n'
            '    model=model, name=settings.RANKING_MODEL_NAME, metrics=metrics,\n'
            '    params={k: str(v) for k, v in _tr.CATBOOST_PARAMS.items()},\n'
            ')\n'
            'logger.info(f"Ranking model saved — run_id={run_id}")'
        )))
        continue
    if 'Inspecting' in src and 'Hopsworks' in src:
        out3['cells'].append(set_source(cell, (
            'from mlflow.tracking import MlflowClient\n'
            'for v in MlflowClient().search_model_versions(f"name=\'{settings.RANKING_MODEL_NAME}\'"):\n'
            '    r = MlflowClient().get_run(v.run_id)\n'
            '    print(f"  v{v.version}  val_auc={r.data.metrics.get(\'val_auc\',\'?\')}")'
        )))
        continue
    if 'notebook_end_time' in src:
        out3['cells'].append(set_source(cell, src))
        continue
    out3['cells'].append(set_source(cell, src))
save(out3, '3_tp_training_pipeline_local.ipynb')


# ── NB4: item embeddings → FAISS ─────────────────────────────────────────────
print('NB4')
nb4 = load('4_ip_computing_item_embeddings.ipynb')
out4 = clone(nb4)
out4['cells'] = []
for cell in nb4['cells']:
    src = get_source(cell)
    ctype = cell['cell_type']
    if ctype == 'markdown':
        out4['cells'].append(copy.deepcopy(cell))
        continue
    if 'notebook_start_time' in src or 'is_google_colab' in src or 'root_dir' in src:
        out4['cells'].append(set_source(cell, src))
        continue
    if (('from recsys import' in src) or
            ('%load_ext' in src) or
            ('import warnings' in src and 'torch' not in src and 'hopsworks' not in src and 'httpx' not in src)):
        out4['cells'].append(set_source(cell, (
            '%load_ext autoreload\n%autoreload 2\n'
            'import sys, warnings\nfrom pathlib import Path\nfrom pprint import pprint\n'
            'warnings.filterwarnings("ignore")\n'
            'import numpy as np, pandas as pd, torch\nfrom loguru import logger\n'
            'ROOT = Path().absolute().parent\n'
            'if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))\n'
            'if str(ROOT/"scripts") not in sys.path: sys.path.insert(0, str(ROOT/"scripts"))\n'
            'import train_two_tower as _tt\n'
            'from recsys_local.config import settings\n'
            'from recsys_local.feature_store.offline import OfflineFeatureStore\n'
            'from recsys_local.model_registry import ModelRegistry\n'
            'from recsys_local.vector_store import VectorStore'
        )))
        continue
    if 'pprint(dict(settings))' in src:
        out4['cells'].append(set_source(cell, 'pprint(dict(settings))'))
        continue
    if 'get_feature_store' in src:
        out4['cells'].append(set_source(cell, (
            'offline  = OfflineFeatureStore()\n'
            'registry = ModelRegistry()\n'
            'vstore   = VectorStore()\n'
            'logger.info("Local stores ready.")'
        )))
        continue
    if 'HopsworksCandidateModel.download' in src:
        out4['cells'].append(set_source(cell, (
            'model = registry.load_torch_model(settings.QUERY_MODEL_NAME)\n'
            'model.eval()\n'
            'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
            'model = model.to(device)\n'
            'logger.info(f"Loaded \'{settings.QUERY_MODEL_NAME}\': '
            'item_dim={model.item_dim}, emb_dim={model.embedding_dim}, device={device}")'
        )))
        continue
    if 'fs.get_feature_view' in src or 'train_validation_test_split' in src:
        out4['cells'].append(set_source(cell, (
            'fv = offline.get_feature_view("retrieval", version=1)\n'
            'train_df, _ = fv.get_training_data()\n'
            'train_df.head(3)'
        )))
        continue
    if 'embeddings.preprocess' in src:
        out4['cells'].append(set_source(cell, (
            'art_fg = offline.get_feature_group("articles", version=1)\n'
            'art_df = art_fg.read(columns=["article_id","embeddings"])\n'
            'art_df["article_id"] = art_df["article_id"].astype(str)\n'
            'item_df = art_df[["article_id","embeddings"]].drop_duplicates("article_id")\n'
            'item_df.head(3)'
        )))
        continue
    if 'embeddings.embed' in src:
        out4['cells'].append(set_source(cell, (
            'emb_matrix  = np.stack(item_df["embeddings"].tolist()).astype(np.float32)\n'
            'article_ids = item_df["article_id"].tolist()\n'
            'chunks = []\n'
            'BATCH = 1024\n'
            'with torch.no_grad():\n'
            '    for i in range(0, len(emb_matrix), BATCH):\n'
            '        b = torch.from_numpy(emb_matrix[i:i+BATCH]).to(device)\n'
            '        chunks.append(model.get_item_embedding(b).cpu().numpy())\n'
            'candidate_embs = np.concatenate(chunks, axis=0).astype(np.float32)\n'
            'embeddings_df  = pd.DataFrame({"article_id": article_ids, "embeddings": list(candidate_embs)})\n'
            'logger.info(f"Candidate embeddings: shape={candidate_embs.shape}")\n'
            'embeddings_df.head()'
        )))
        continue
    if 'create_candidate_embeddings_feature_group' in src:
        out4['cells'].append(set_source(cell, (
            'vstore.build_index(\n'
            '    index_name=settings.ITEM_INDEX_NAME, embeddings=candidate_embs,\n'
            '    article_ids=article_ids, metric="cosine",\n'
            '    use_ivf=(len(article_ids) > 50_000),\n'
            ')\n'
            'logger.info(f"FAISS index built: {len(article_ids):,} vectors")'
        )))
        continue
    if 'create_candidate_embeddings_feature_view' in src:
        out4['cells'].append(set_source(cell, (
            'results = vstore.query(settings.ITEM_INDEX_NAME, candidate_embs[0], k=5)\n'
            'assert results[0]["article_id"] == article_ids[0], "Sanity check failed"\n'
            'logger.info(f"Sanity check passed: top-1={results[0][\'article_id\']} '
            'score={results[0][\'score\']:.6f}")'
        )))
        continue
    if 'Inspecting' in src and 'Hopsworks' in src:
        out4['cells'].append(set_source(cell, (
            'meta = vstore.get_metadata(settings.ITEM_INDEX_NAME)\n'
            'for k, v in meta.items(): print(f"  {k}: {v}")'
        )))
        continue
    if 'notebook_end_time' in src:
        out4['cells'].append(set_source(cell, src))
        continue
    out4['cells'].append(set_source(cell, src))
save(out4, '4_tp_retrieval_model_local.ipynb')


# ── NB5: deployments → inference via httpx ───────────────────────────────────
print('NB5')
nb5 = load('5_ip_creating_deployments.ipynb')
out5 = clone(nb5)
out5['cells'] = []
for cell in nb5['cells']:
    src = get_source(cell)
    ctype = cell['cell_type']
    if ctype == 'markdown':
        out5['cells'].append(copy.deepcopy(cell))
        continue
    if 'notebook_start_time' in src or 'is_google_colab' in src or 'root_dir' in src:
        out5['cells'].append(set_source(cell, src))
        continue
    if ('%load_ext' in src or 'from recsys import' in src or
            ('import warnings' in src and 'hopsworks' not in src and 'httpx' not in src)):
        out5['cells'].append(set_source(cell, (
            '%load_ext autoreload\n%autoreload 2\n'
            'import warnings; warnings.filterwarnings("ignore")\n'
            'import httpx\nfrom loguru import logger\n'
            'API_URL = "http://localhost:8000"\n'
            'logger.info(f"API_URL = {API_URL}")'
        )))
        continue
    if 'get_feature_store' in src:
        out5['cells'].append(set_source(cell, (
            'health = httpx.get(f"{API_URL}/health", timeout=10).json()\n'
            'logger.info(f"Server health: {health}")\n'
            'assert health["status"] == "ok", f"Server not healthy: {health}"\n'
            'logger.info("Server is ready.")'
        )))
        continue
    if '.download()' in src or 'HopsworksRankingModel.deploy' in src:
        out5['cells'].append(set_source(cell, (
            'logger.info("Ranking model served by local FastAPI server — no deployment step needed.")\n'
            'logger.info(f"  POST {API_URL}/predict")'
        )))
        continue
    if 'ranking_deployment.start' in src:
        continue
    if 'get_top_recommendations' in src:
        out5['cells'].append(set_source(cell, (
            'def get_top_recommendations(response, k=3):\n'
            '    return [r["article_id"] for r in response["recommendations"][:k]]'
        )))
        continue
    if 'test_ranking_input' in src and '[' in src:
        out5['cells'].append(set_source(cell, (
            'import subprocess\n'
            'r = subprocess.run(\n'
            '    ["docker","exec","redis-recsys","redis-cli","--scan","--pattern","customers:*"],\n'
            '    capture_output=True, text=True)\n'
            'sample_cid = (r.stdout.strip().split("\\n")[0].split("customers:",1)[1]\n'
            '              if r.returncode == 0\n'
            '              else "931d860121b8d71c6384eacad83ea16fe9b5df47a48981e8dc77f6c01d393dce")\n'
            'logger.info(f"Using customer_id: {sample_cid[:32]}...")'
        )))
        continue
    if 'HopsworksQueryModel.deploy' in src:
        out5['cells'].append(set_source(cell, (
            'logger.info("Query tower and ranking model both served by local FastAPI.")'
        )))
        continue
    if 'query_model_deployment.start' in src:
        continue
    if '"transaction_date"' in src or ('"customer_id"' in src and 'data = [' in src):
        out5['cells'].append(set_source(cell, (
            'data = {"customer_id": sample_cid, "n_recommendations": 5, "ranker": "catboost"}'
        )))
        continue
    if ('query_model_deployment.predict' in src or
            ('ranked_candidates' in src and 'predict' in src)):
        out5['cells'].append(set_source(cell, (
            'response = httpx.post(f"{API_URL}/predict", json=data, timeout=60).json()\n'
            'recommendations = get_top_recommendations(response, k=3)\n'
            'logger.info(f"Top-3 recommendations: {recommendations}")\n'
            'response'
        )))
        continue
    if '.stop()' in src:
        out5['cells'].append(set_source(cell, (
            'logger.info("Local server keeps running. Stop with: pkill -f uvicorn")'
        )))
        continue
    if 'notebook_end_time' in src:
        out5['cells'].append(set_source(cell, src))
        continue
    out5['cells'].append(set_source(cell, src))
save(out5, '5_ip_inference_local.ipynb')


# ── NB6: scheduling jobs ──────────────────────────────────────────────────────
print('NB6')
nb6 = load('6_scheduling_materialization_jobs.ipynb')
out6 = clone(nb6)
out6['cells'] = []
for cell in nb6['cells']:
    src = get_source(cell)
    ctype = cell['cell_type']
    if ctype == 'markdown':
        out6['cells'].append(copy.deepcopy(cell))
        continue
    if 'from recsys import' in src or ('import sys' in src and 'hopsworks' in src):
        out6['cells'].append(set_source(cell, (
            'import sys, subprocess, time\nfrom pathlib import Path\n'
            'from datetime import datetime, timezone\n'
            'ROOT = Path().absolute().parent\n'
            'if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))\n'
            'from loguru import logger\n'
            'from recsys_local.feature_store.offline import OfflineFeatureStore\n'
            'from recsys_local.feature_store.online  import OnlineFeatureStore'
        )))
        continue
    if 'get_feature_store' in src or 'get_jobs_api' in src:
        out6['cells'].append(set_source(cell, (
            'offline = OfflineFeatureStore()\n'
            'online  = OnlineFeatureStore()\n'
            'logger.info("Local feature stores ready.")'
        )))
        continue
    if 'jobs_api.get_job' in src:
        out6['cells'].append(set_source(cell, (
            'PIPELINE_SCRIPT = ROOT / "scripts" / "run_feature_pipeline.py"\n'
            'logger.info(f"Feature pipeline script: {PIPELINE_SCRIPT}")'
        )))
        continue
    if '.run()' in src:
        out6['cells'].append(set_source(cell, (
            'logger.info("Running feature pipeline (materialisation job equivalent)...")\n'
            't0 = time.time()\n'
            'result = subprocess.run(\n'
            '    [sys.executable, str(PIPELINE_SCRIPT)],\n'
            '    capture_output=True, text=True, cwd=str(ROOT))\n'
            'logger.info(f"Exit code: {result.returncode}  ({time.time()-t0:.1f}s)")\n'
            'if result.returncode != 0:\n'
            '    logger.error(result.stderr[-500:])'
        )))
        continue
    if '.schedule(' in src:
        out6['cells'].append(set_source(cell, (
            '# Local scheduling options:\n'
            '# 1. GitHub Actions (.github/workflows/ml_pipelines_local.yaml):\n'
            '#      schedule:\n'
            '#        - cron: "0 0 * * 0"  # weekly Sunday midnight\n'
            '#\n'
            '# 2. System cron:\n'
            '#      0 0 * * 0 cd /path/to/project && python scripts/run_feature_pipeline.py\n'
            'next_run = datetime.now(tz=timezone.utc).replace(hour=0, minute=0, second=0)\n'
            'logger.info(f"Next hypothetical midnight run: {next_run.isoformat()}")'
        )))
        continue
    if 'next_execution_date_time' in src:
        continue
    out6['cells'].append(set_source(cell, src))
save(out6, '6_ip_creating_deployments_local.ipynb')


# ── NB7: LLM ranking ─────────────────────────────────────────────────────────
print('NB7')
nb7 = load('7_ip_creating_deployments_llm_ranking.ipynb')
out7 = clone(nb7)
out7['cells'] = []
for cell in nb7['cells']:
    src = get_source(cell)
    ctype = cell['cell_type']
    if ctype == 'markdown':
        out7['cells'].append(copy.deepcopy(cell))
        continue
    if 'notebook_start_time' in src or 'is_google_colab' in src or 'root_dir' in src:
        out7['cells'].append(set_source(cell, src))
        continue
    if ('%load_ext' in src or 'from recsys import' in src or
            ('import warnings' in src and 'torch' not in src and
             'hopsworks' not in src and 'httpx' not in src)):
        out7['cells'].append(set_source(cell, (
            '%load_ext autoreload\n%autoreload 2\n'
            'import os, sys, warnings, subprocess\nfrom pathlib import Path\n'
            'warnings.filterwarnings("ignore")\n'
            'import httpx\nfrom loguru import logger\n'
            'ROOT = Path().absolute().parent\n'
            'if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))\n'
            'from recsys_local.config import settings\n'
            'from recsys_local.serving.llm_ranker import LLMRanker\n'
            'from recsys_local.feature_store.online import OnlineFeatureStore\n'
            'API_URL = "http://localhost:8000"'
        )))
        continue
    if 'get_feature_store' in src:
        out7['cells'].append(set_source(cell, (
            'health = httpx.get(f"{API_URL}/health", timeout=10).json()\n'
            'logger.info(f"Server health: {health}")\n'
            'if not settings.OPENAI_API_KEY:\n'
            '    logger.warning("OPENAI_API_KEY not set — LLM ranking will be skipped.")\n'
            'else:\n'
            '    logger.info(f"OpenAI model: {settings.OPENAI_MODEL_ID}")'
        )))
        continue
    if ('HopsworksLLMRankingModel' in src and 'register' in src) or 'ranking_model.register' in src:
        out7['cells'].append(set_source(cell, (
            '# Local: LLMRanker is a stateless class — no registration needed.\n'
            'from recsys_local.serving.llm_ranker import LLMRanker, FashionItem, OutfitSuggestion\n'
            'logger.info("LLMRanker ready (no registration required).")'
        )))
        continue
    if 'HopsworksLLMRankingModel.deploy' in src or 'llm_ranking_serving' in src:
        out7['cells'].append(set_source(cell, (
            'if settings.OPENAI_API_KEY:\n'
            '    llm_ranker = LLMRanker(\n'
            '        model=settings.OPENAI_MODEL_ID, mode="pointwise",\n'
            '        api_key=settings.OPENAI_API_KEY.get_secret_value())\n'
            '    logger.info(f"LLMRanker initialised: mode=pointwise")\n'
            'else:\n'
            '    llm_ranker = None\n'
            '    logger.warning("LLMRanker skipped — OPENAI_API_KEY not set.")'
        )))
        continue
    if '.start()' in src:
        continue
    if 'get_top_recommendations' in src:
        out7['cells'].append(set_source(cell, (
            'def get_top_recommendations(response, k=3):\n'
            '    return [r["article_id"] for r in response["recommendations"][:k]]'
        )))
        continue
    if 'test_ranking_input' in src and '[' in src:
        out7['cells'].append(set_source(cell, (
            'r = subprocess.run(\n'
            '    ["docker","exec","redis-recsys","redis-cli","--scan","--pattern","customers:*"],\n'
            '    capture_output=True, text=True)\n'
            'sample_cid = (r.stdout.strip().split("\\n")[0].split("customers:",1)[1]\n'
            '              if r.returncode == 0\n'
            '              else "931d860121b8d71c6384eacad83ea16fe9b5df47a48981e8dc77f6c01d393dce")\n'
            'logger.info(f"Sample customer: {sample_cid[:32]}...")'
        )))
        continue
    if 'HopsworksQueryModel.deploy' in src:
        out7['cells'].append(set_source(cell, (
            'logger.info("Query tower served by local FastAPI server.")'
        )))
        continue
    if 'query_model_deployment.start' in src:
        continue
    if '"transaction_date"' in src or ('"customer_id"' in src and 'data = [' in src):
        out7['cells'].append(set_source(cell, (
            'data = {"customer_id": sample_cid, "n_recommendations": 10, "ranker": "catboost"}'
        )))
        continue
    if ('query_model_deployment.predict' in src or
            ('ranked_candidates' in src and 'predict' in src)):
        out7['cells'].append(set_source(cell, (
            'response = httpx.post(f"{API_URL}/predict", json=data, timeout=60).json()\n'
            'catboost_recs = get_top_recommendations(response, k=3)\n'
            'logger.info(f"CatBoost top-3: {catboost_recs}")\n'
            'if llm_ranker is not None:\n'
            '    online = OnlineFeatureStore()\n'
            '    try:\n'
            '        cust_feats = online.get_feature_vector("customers", {"customer_id": sample_cid})\n'
            '    except KeyError:\n'
            '        cust_feats = {"age": 30.0, "club_member_status": "ACTIVE"}\n'
            '    llm_results = llm_ranker.rank(cust_feats, response["recommendations"], n=5)\n'
            '    logger.info(f"LLM top-3: {[r[\'article_id\'] for r in llm_results[:3]]}")\n'
            '    llm_results\n'
            'else:\n'
            '    logger.info("LLM ranking skipped.")\n'
            '    response'
        )))
        continue
    if '.stop()' in src:
        out7['cells'].append(set_source(cell, (
            'logger.info("Local server keeps running. Stop with: pkill -f uvicorn")'
        )))
        continue
    if 'notebook_end_time' in src:
        out7['cells'].append(set_source(cell, src))
        continue
    out7['cells'].append(set_source(cell, src))
save(out7, '7_ip_llm_ranking_local.ipynb')

print('\nAll 7 _local notebooks created.')
