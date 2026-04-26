from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class CustomerDatasetSize(Enum):
    LARGE = "LARGE"
    MEDIUM = "MEDIUM"
    SMALL = "SMALL"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    RECSYS_LOCAL_DIR: Path = Path(__file__).parent

    # ── OpenAI ────────────────────────────────────────────────────────────────
    OPENAI_MODEL_ID: str = "gpt-4o-mini"
    OPENAI_API_KEY: SecretStr | None = None

    # ── Kaggle ────────────────────────────────────────────────────────────────
    KAGGLE_USERNAME: str | None = None
    KAGGLE_KEY: SecretStr | None = None

    # ── Online feature store (Redis) ──────────────────────────────────────────
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379

    # ── Model registry (MLflow) ───────────────────────────────────────────────
    MLFLOW_TRACKING_URI: str = "sqlite:///mlruns.db"

    # ── Offline feature store (Parquet on disk) ───────────────────────────────
    OFFLINE_STORE_ROOT: Path = Path("data/feature_store/offline")

    # ── Vector store (FAISS on disk) ──────────────────────────────────────────
    VECTOR_STORE_ROOT: Path = Path("data/feature_store/vectors")

    # ── FastAPI serving ───────────────────────────────────────────────────────
    SERVER_HOST: str = "0.0.0.0"
    SERVER_PORT: int = 8000

    # ── MLflow registered model names ─────────────────────────────────────────
    QUERY_MODEL_NAME: str = "query_model"
    RANKING_MODEL_NAME: str = "ranking_model"
    ITEM_INDEX_NAME: str = "candidate_embeddings"

    # ── Feature engineering ───────────────────────────────────────────────────
    CUSTOMER_DATA_SIZE: CustomerDatasetSize = CustomerDatasetSize.SMALL
    FEATURES_EMBEDDING_MODEL_ID: str = "all-MiniLM-L6-v2"

    # ── Two-Tower model training ──────────────────────────────────────────────
    TWO_TOWER_MODEL_EMBEDDING_SIZE: int = 16
    TWO_TOWER_MODEL_BATCH_SIZE: int = 2048
    TWO_TOWER_NUM_EPOCHS: int = 10
    TWO_TOWER_WEIGHT_DECAY: float = 0.001
    TWO_TOWER_LEARNING_RATE: float = 0.01
    TWO_TOWER_DATASET_VALIDATON_SPLIT_SIZE: float = 0.1
    TWO_TOWER_DATASET_TEST_SPLIT_SIZE: float = 0.1

    # ── Ranking model training ────────────────────────────────────────────────
    RANKING_DATASET_VALIDATON_SPLIT_SIZE: float = 0.1
    RANKING_LEARNING_RATE: float = 0.2
    RANKING_ITERATIONS: int = 100
    RANKING_SCALE_POS_WEIGHT: int = 10
    RANKING_EARLY_STOPPING_ROUNDS: int = 5

    # ── Inference ─────────────────────────────────────────────────────────────
    RANKING_MODEL_TYPE: Literal["ranking", "llmranking"] = "ranking"


settings = Settings()
