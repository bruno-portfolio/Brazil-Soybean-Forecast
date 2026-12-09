"""Os pickles versionados em models/ precisam carregar com as dependencias declaradas.

Eles foram serializados com numpy 2.x (referenciam numpy._core); um pin que
volte a numpy<2 quebra a inferencia e o dashboard sem nenhum outro teste falhar.
"""

import pickle

import numpy as np
import pytest

from src.common.io import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"


def _load(name: str):
    with open(MODELS_DIR / name, "rb") as f:
        return pickle.load(f)


@pytest.mark.parametrize("name", ["model_sul.pkl", "model_cerrado.pkl", "model_v2.pkl"])
def test_booster_versionado_carrega(name):
    booster = _load(name)
    assert len(booster.feature_name()) == 111
    assert booster.num_trees() > 0


@pytest.mark.parametrize("name", ["conformal_sul.pkl", "conformal_cerrado.pkl"])
def test_calibrador_versionado_gera_intervalo(name):
    lower, upper = _load(name).predict_interval(np.array([3000.0]), alpha=0.20)
    assert 0.0 <= lower[0] < 3000.0 < upper[0]
