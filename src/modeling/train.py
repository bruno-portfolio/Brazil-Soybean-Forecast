from __future__ import annotations

import json
import logging
import pickle
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.common.io import PROJECT_ROOT
from src.evaluation.metrics import compute_all_metrics
from src.modeling.split import create_temporal_split, get_feature_columns

CONFIG_PATH = PROJECT_ROOT / "configs" / "model.yaml"
MODELS_PATH = PROJECT_ROOT / "models"
RESULTS_PATH = PROJECT_ROOT / "results"


@dataclass
class ModelConfig:
    """Configuracao do modelo."""

    algorithm: str
    params: dict[str, Any]
    early_stopping_rounds: int
    early_stopping_enabled: bool


@dataclass
class TrainingResult:
    """Resultado do treinamento."""

    model_path: str
    feature_names: list[str]
    train_metrics: dict[str, float]
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    best_iteration: int
    feature_importance: dict[str, float]
    training_time_seconds: float
    config: dict[str, Any]


def load_config() -> ModelConfig:
    """Carrega configuracao do model.yaml."""
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    model_cfg = config["model"]
    algorithm = model_cfg["algorithm"]

    params = model_cfg.get(algorithm, {}).copy()

    return ModelConfig(
        algorithm=algorithm,
        params=params,
        early_stopping_rounds=model_cfg["early_stopping"]["rounds"],
        early_stopping_enabled=model_cfg["early_stopping"]["enabled"],
    )


def prepare_data(
    split_data: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "produtividade_kg_ha",
) -> tuple[np.ndarray, np.ndarray]:
    """Prepara dados para treinamento. LightGBM lida com NaN nativamente."""
    df_clean = split_data.dropna(subset=[target_col])

    X = df_clean[feature_cols].values
    y = df_clean[target_col].values

    return X, y


def train_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    config: ModelConfig,
) -> tuple[lgb.Booster, int]:
    """Treina modelo LightGBM."""
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    val_data = lgb.Dataset(X_val, label=y_val, feature_name=feature_names, reference=train_data)

    params = config.params.copy()

    num_boost_round = params.pop("n_estimators", 500)

    callbacks = []
    if config.early_stopping_enabled:
        callbacks.append(
            lgb.early_stopping(
                stopping_rounds=config.early_stopping_rounds,
                verbose=False,
            )
        )
    callbacks.append(lgb.log_evaluation(period=0))

    model = lgb.train(
        params=params,
        train_set=train_data,
        num_boost_round=num_boost_round,
        valid_sets=[train_data, val_data],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )

    return model, model.best_iteration


def get_feature_importance(model: lgb.Booster, feature_names: list[str]) -> dict[str, float]:
    """Extrai importancia das features."""
    importance = model.feature_importance(importance_type="gain")
    importance_dict = dict(zip(feature_names, importance))

    return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))


def save_model(
    model: lgb.Booster,
    result: TrainingResult,
    version: str = "v1",
) -> str:
    """Salva modelo e metadados."""
    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_PATH / f"model_{version}.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    metadata = {
        "version": version,
        "algorithm": result.config.get("algorithm", "lightgbm"),
        "training_date": datetime.now().isoformat(),
        "feature_names": result.feature_names,
        "best_iteration": result.best_iteration,
        "train_metrics": result.train_metrics,
        "val_metrics": result.val_metrics,
        "test_metrics": result.test_metrics,
        "feature_importance": result.feature_importance,
        "training_time_seconds": result.training_time_seconds,
        "config": result.config,
    }

    metadata_path = MODELS_PATH / f"model_{version}_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
        f.write("\n")

    return model_path.relative_to(PROJECT_ROOT).as_posix()


def train_and_evaluate(version: str = "v1") -> TrainingResult:
    """Pipeline completo de treinamento e avaliacao."""
    import time

    start_time = time.time()

    logger.info("=" * 60)
    logger.info("TREINAMENTO DO MODELO PRINCIPAL")
    logger.info("=" * 60)

    config = load_config()
    logger.info(f"\nAlgoritmo: {config.algorithm}")
    logger.info(
        f"Early stopping: {config.early_stopping_enabled} ({config.early_stopping_rounds} rounds)"
    )

    logger.info("\nCarregando dados e criando split temporal...")
    split = create_temporal_split()

    feature_cols = get_feature_columns(split.train)

    # Remover features 100% NaN (fontes de dados ausentes)
    all_nan_cols = [c for c in feature_cols if split.train[c].isna().all()]
    if all_nan_cols:
        logger.warning(f"\nRemovendo {len(all_nan_cols)} features 100% NaN: {all_nan_cols}")
        feature_cols = [c for c in feature_cols if c not in all_nan_cols]

    logger.info(f"\nFeatures ({len(feature_cols)}):")
    for col in feature_cols:
        logger.info(f"  - {col}")

    logger.info("\nPreparando dados...")
    X_train, y_train = prepare_data(split.train, feature_cols)
    X_val, y_val = prepare_data(split.validation, feature_cols)
    X_test, y_test = prepare_data(split.test, feature_cols)

    logger.info(f"  Treino: {len(X_train):,} amostras")
    logger.info(f"  Validacao: {len(X_val):,} amostras")
    logger.info(f"  Teste: {len(X_test):,} amostras")

    logger.info("\nTreinando modelo...")
    model, best_iteration = train_lightgbm(X_train, y_train, X_val, y_val, feature_cols, config)
    logger.info(f"  Melhor iteracao: {best_iteration}")

    logger.info("\nFazendo predicoes...")
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    logger.info("\nCalculando metricas...")
    train_metrics = compute_all_metrics(y_train, y_train_pred)
    val_metrics = compute_all_metrics(y_val, y_val_pred)
    test_metrics = compute_all_metrics(y_test, y_test_pred)

    feature_importance = get_feature_importance(model, feature_cols)

    training_time = time.time() - start_time

    result = TrainingResult(
        model_path="",
        feature_names=feature_cols,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        best_iteration=best_iteration,
        feature_importance=feature_importance,
        training_time_seconds=training_time,
        config=asdict(config),
    )

    logger.info("\nSalvando modelo...")
    model_path = save_model(model, result, version)
    result.model_path = model_path
    logger.info(f"  Modelo salvo em: {model_path}")

    logger.info("\n" + "=" * 60)
    logger.info("RESULTADOS DO TREINAMENTO")
    logger.info("=" * 60)

    logger.info("\n{:<15} {:>12} {:>12} {:>12}".format("Metrica", "Treino", "Validacao", "Teste"))
    logger.info("-" * 51)
    logger.info(
        "{:<15} {:>12.2f} {:>12.2f} {:>12.2f}".format(
            "MAE (kg/ha)",
            train_metrics["mae_kg_ha"],
            val_metrics["mae_kg_ha"],
            test_metrics["mae_kg_ha"],
        )
    )
    logger.info(
        "{:<15} {:>12.2f} {:>12.2f} {:>12.2f}".format(
            "MAE (sc/ha)",
            train_metrics["mae_sacas_ha"],
            val_metrics["mae_sacas_ha"],
            test_metrics["mae_sacas_ha"],
        )
    )
    logger.info(
        "{:<15} {:>12.2f} {:>12.2f} {:>12.2f}".format(
            "RMSE (kg/ha)",
            train_metrics["rmse_kg_ha"],
            val_metrics["rmse_kg_ha"],
            test_metrics["rmse_kg_ha"],
        )
    )
    logger.info(
        "{:<15} {:>12.2f} {:>12.2f} {:>12.2f}".format(
            "MAPE (%)",
            train_metrics["mape_percent"],
            val_metrics["mape_percent"],
            test_metrics["mape_percent"],
        )
    )

    logger.info("\n" + "=" * 60)
    logger.info("IMPORTANCIA DAS FEATURES (TOP 10)")
    logger.info("=" * 60)
    logger.info("\n{:<25} {:>15}".format("Feature", "Importancia"))
    logger.info("-" * 40)
    for i, (feat, imp) in enumerate(feature_importance.items()):
        if i >= 10:
            break
        logger.info(f"{feat:<25} {imp:>15.2f}")

    logger.info(f"\nTempo de treinamento: {training_time:.1f}s")

    return result


def main(version: str = "v2") -> None:
    """Pipeline principal de treinamento."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    result = train_and_evaluate(version=version)

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_PATH / f"training_result_{version}.json"
    with open(result_path, "w") as f:
        json.dump(asdict(result), f, indent=2, default=str)
        f.write("\n")

    # Manter compatibilidade: training_result.json aponta para versao mais recente
    compat_path = RESULTS_PATH / "training_result.json"
    with open(compat_path, "w") as f:
        json.dump(asdict(result), f, indent=2, default=str)
        f.write("\n")

    logger.info(f"\nResultado salvo em: {result_path}")


if __name__ == "__main__":
    import sys

    version = sys.argv[1] if len(sys.argv) > 1 else "v2"
    main(version=version)
