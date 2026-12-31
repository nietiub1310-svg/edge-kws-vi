import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("keras")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import confusion_matrix, wake_errors  # noqa: E402
from features import N_FRAMES, N_MELS  # noqa: E402
from models import MODELS, multiplications  # noqa: E402


@pytest.mark.parametrize("name", MODELS)
def test_model_gives_one_probability_per_label(name):
    out = MODELS[name](3).predict(np.random.default_rng(0).normal(size=(5, N_FRAMES, N_MELS)), verbose=0)
    assert out.shape == (5, 3)
    assert out.sum(axis=1) == pytest.approx(1, abs=1e-5)


def test_confusion_matrix_rows_are_truth_and_columns_are_guesses():
    counts = confusion_matrix(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
    assert counts.tolist() == [[1, 1], [0, 2]]


def test_higher_threshold_trades_false_alarms_for_misses():
    y = np.array([1, 1, 1, 1, 0, 0])
    p = np.array([0.95, 0.9, 0.6, 0.2, 0.7, 0.1])
    prob = np.stack([1 - p, p], axis=1)
    assert wake_errors(y, prob, 1, 0.5) == (0.25, 0.5)
    assert wake_errors(y, prob, 1, 0.8) == (0.5, 0.0)


def test_multiplications_match_hand_count():
    import keras
    from keras import layers
    model = keras.Sequential([
        keras.Input((10, 10, 8)),
        layers.DepthwiseConv2D(3, padding="same"),  # 10*10 * 8 * 9 = 7200
        layers.Conv2D(16, 1),                       # 10*10 * 16 * 8 = 12800
        layers.GlobalAveragePooling2D(),
        layers.Dense(4),                            # 16 * 4 = 64
    ])
    assert multiplications(model) == 7200 + 12800 + 64
