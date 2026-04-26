"""
MLflow-backed model registry — local replacement for the Hopsworks Model Registry.

In the original stack, models are saved and loaded via the Hopsworks hsml client:

    # Save (TensorFlow)
    mr.tensorflow.create_model(name="query_model").save(path)

    # Save (Python / CatBoost)
    mr.python.create_model(name="ranking_model", metrics=metrics).save(dir)

    # Load
    mr.get_model(name="query_model", version=1).download()
    mr.get_best_model(name="ranking_model", metric="fscore", direction="max")

Here we use MLflow's model registry (backed by a local SQLite file by default):

    registry = ModelRegistry()
    registry.save_torch_model(model, "query_model", metrics={"loss": 0.12})
    query_model = registry.load_torch_model("query_model")

    registry.save_sklearn_model(catboost_model, "ranking_model", metrics={"fscore": 0.91})
    ranker = registry.load_sklearn_model("ranking_model")

Storage layout (default)
------------------------
  mlruns/               ← MLflow artifact store (auto-created)
  mlruns.db             ← SQLite tracking store (settings.MLFLOW_TRACKING_URI)
"""

from __future__ import annotations

from typing import Any

import mlflow
import mlflow.pytorch
import mlflow.sklearn
from loguru import logger
from mlflow import MlflowClient

from recsys_local.config import settings


class ModelRegistry:
    """
    Thin wrapper around MLflow that mirrors the Hopsworks Model Registry API.

    All public methods document their Hopsworks equivalent in the docstring so
    that the training and inference scripts remain easy to compare.
    """

    def __init__(self, tracking_uri: str | None = None) -> None:
        """
        Connect to the MLflow tracking server and print status.

        Parameters
        ----------
        tracking_uri:
            MLflow tracking URI.  Defaults to settings.MLFLOW_TRACKING_URI
            (e.g. "sqlite:///mlruns.db" for a local SQLite file, or
            "http://localhost:5000" when the MLflow server container is running).

        Hopsworks equivalent
        --------------------
        project = hopsworks.login()
        mr = project.get_model_registry()
        """
        self._tracking_uri = tracking_uri or str(settings.MLFLOW_TRACKING_URI)
        mlflow.set_tracking_uri(self._tracking_uri)
        self._client = MlflowClient(tracking_uri=self._tracking_uri)
        logger.info(f"ModelRegistry connected to MLflow at {self._tracking_uri}")

    # ── write ─────────────────────────────────────────────────────────────────

    def save_torch_model(
        self,
        model: Any,
        name: str,
        metrics: dict[str, float] | None = None,
        params: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
    ) -> str:
        """
        Log a PyTorch model and register it in the MLflow model registry.

        Parameters
        ----------
        model:
            A ``torch.nn.Module`` instance.
        name:
            Registered model name, e.g. ``"query_model"``.
        metrics:
            Optional scalar metrics to log (e.g. ``{"loss": 0.12}``).
        params:
            Optional hyperparameters to log (e.g. ``{"lr": 0.01}``).
        tags:
            Optional string tags attached to the run.

        Returns
        -------
        str
            MLflow run_id of the logged run.

        Hopsworks equivalent
        --------------------
        mr_model = mr.tensorflow.create_model(
            name="query_model",
            description="...",
            input_example=query_example,
            feature_view=feature_view,
        )
        mr_model.save(local_model_path)
        """
        return self._log_model(
            log_fn=lambda artifact_path: mlflow.pytorch.log_model(
                model,
                artifact_path=artifact_path,
                registered_model_name=name,
                pip_requirements=["torch"],
            ),
            name=name,
            metrics=metrics,
            params=params,
            tags=tags,
        )

    def save_sklearn_model(
        self,
        model: Any,
        name: str,
        metrics: dict[str, float] | None = None,
        params: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
    ) -> str:
        """
        Log an sklearn-compatible model (including CatBoost) and register it.

        CatBoost implements the sklearn interface so ``mlflow.sklearn.log_model``
        serialises it correctly using pickle / cloudpickle.

        Parameters
        ----------
        model:
            Any sklearn-compatible estimator, e.g. ``CatBoostClassifier``.
        name:
            Registered model name, e.g. ``"ranking_model"``.
        metrics:
            Scalar evaluation metrics (e.g. ``{"fscore": 0.91, "precision": 0.88}``).
            Replaces the ``metrics`` argument passed to ``mr.python.create_model``.
        params:
            Optional hyperparameters.
        tags:
            Optional string tags.

        Returns
        -------
        str
            MLflow run_id.

        Hopsworks equivalent
        --------------------
        ranking_model = mr.python.create_model(
            name="ranking_model",
            metrics=metrics,
            input_example=X_train.sample().to_dict("records"),
            feature_view=feature_view,
        )
        ranking_model.save(str(model_dir))
        """
        return self._log_model(
            log_fn=lambda artifact_path: mlflow.sklearn.log_model(
                model,
                artifact_path=artifact_path,
                registered_model_name=name,
                pip_requirements=["scikit-learn", "catboost"],
            ),
            name=name,
            metrics=metrics,
            params=params,
            tags=tags,
        )

    # ── read ──────────────────────────────────────────────────────────────────

    def load_torch_model(self, name: str, version: str | int = "latest") -> Any:
        """
        Load a registered PyTorch model from the MLflow model registry.

        Parameters
        ----------
        name:
            Registered model name, e.g. ``"query_model"``.
        version:
            Model version number or ``"latest"`` (default) to load the
            highest-numbered registered version.

        Returns
        -------
        torch.nn.Module

        Hopsworks equivalent
        --------------------
        model = mr.get_model(name="query_model", version=1).download()
        loaded = tf.saved_model.load(model_path)
        """
        uri = self._model_uri(name, version)
        logger.info(f"Loading torch model '{name}' from {uri}")
        return mlflow.pytorch.load_model(uri)

    def load_sklearn_model(self, name: str, version: str | int = "latest") -> Any:
        """
        Load a registered sklearn-compatible model (including CatBoost).

        Parameters
        ----------
        name:
            Registered model name, e.g. ``"ranking_model"``.
        version:
            Model version number or ``"latest"`` to load the highest version.

        Returns
        -------
        sklearn estimator (or CatBoostClassifier, etc.)

        Hopsworks equivalent
        --------------------
        best = mr.get_best_model(name="ranking_model", metric="fscore", direction="max")
        path = best.download()
        model = joblib.load(path + "/ranking_model.pkl")
        """
        uri = self._model_uri(name, version)
        logger.info(f"Loading sklearn model '{name}' from {uri}")
        return mlflow.sklearn.load_model(uri)

    # ── metadata ──────────────────────────────────────────────────────────────

    def get_model_version(
        self, name: str, version: str | int = "latest"
    ) -> dict[str, Any]:
        """
        Return metadata for a specific registered model version.

        Parameters
        ----------
        name:
            Registered model name.
        version:
            Version number or ``"latest"``.

        Returns
        -------
        dict with keys: name, version, run_id, tags, status, creation_timestamp

        Hopsworks equivalent
        --------------------
        model = mr.get_model(name=name, version=version)
        # model.version, model.run_id, model.tags, model.training_metrics
        """
        if version == "latest":
            mv = self._get_latest_version(name)
        else:
            mv = self._client.get_model_version(name, str(version))

        return {
            "name": mv.name,
            "version": mv.version,
            "run_id": mv.run_id,
            "tags": dict(mv.tags),
            "status": mv.status,
            "creation_timestamp": mv.creation_timestamp,
        }

    def list_models(self) -> list[str]:
        """
        Return the names of all registered models.

        Returns
        -------
        list[str]

        Hopsworks equivalent
        --------------------
        mr.get_models()  # returns list of model objects
        """
        return [rm.name for rm in self._client.search_registered_models()]

    # ── internals ─────────────────────────────────────────────────────────────

    def _log_model(
        self,
        log_fn,
        name: str,
        metrics: dict | None,
        params: dict | None,
        tags: dict | None,
    ) -> str:
        """Start a run under an experiment named after *name*, log everything, return run_id."""
        mlflow.set_experiment(name)
        with mlflow.start_run() as run:
            if params:
                mlflow.log_params(params)
            if metrics:
                mlflow.log_metrics(metrics)
            if tags:
                mlflow.set_tags(tags)
            log_fn(artifact_path="model")
            run_id = run.info.run_id

        logger.info(
            f"Model '{name}' saved — run_id={run_id}, "
            f"tracking_uri={self._tracking_uri}"
        )
        return run_id

    def _get_latest_version(self, name: str):
        """Return the ModelVersion object with the highest version number."""
        versions = self._client.search_model_versions(f"name='{name}'")
        if not versions:
            raise ValueError(
                f"No versions found for registered model '{name}'.\n"
                f"  Run save_torch_model() or save_sklearn_model() first."
            )
        return max(versions, key=lambda v: int(v.version))

    def _model_uri(self, name: str, version: str | int) -> str:
        """Build a models:/ URI, resolving 'latest' to the highest version number."""
        if str(version) == "latest":
            resolved = self._get_latest_version(name).version
            return f"models:/{name}/{resolved}"
        return f"models:/{name}/{version}"


# ── module-level singleton ────────────────────────────────────────────────────
# Wrapped in try/except so that importing this module never fails when the
# MLflow tracking store is misconfigured.  Code that needs the singleton should
# check for None.

try:
    model_registry: ModelRegistry | None = ModelRegistry()
except Exception as exc:
    model_registry = None
    logger.warning(
        f"model_registry singleton is None — MLflow initialisation failed: {exc}"
    )
