"""Models that map a log-mel picture (frames x mels) to one probability per label."""
import keras
from keras import layers

from features import N_FRAMES, N_MELS


def cnn(n_labels: int) -> keras.Model:
    """The simplest useful CNN: find small patterns, shrink, find bigger patterns, decide."""
    return keras.Sequential([
        keras.Input((N_FRAMES, N_MELS)),
        layers.Normalization(axis=None, name="normalize"),  # mean 0, spread 1 (from training data)
        layers.Reshape((N_FRAMES, N_MELS, 1)),
        layers.Conv2D(16, 3, padding="same", activation="relu", name="small_patterns"),
        layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, padding="same", activation="relu", name="bigger_patterns"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(n_labels, activation="softmax", name="decide"),
    ], name="cnn")


MODELS = {"cnn": cnn}
