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


def ds_cnn(n_labels: int, channels: int = 48, blocks: int = 4) -> keras.Model:
    """Depthwise separable CNN, the usual choice for microcontrollers.

    Each block splits a normal convolution in two cheap steps: look for a pattern in every
    channel on its own (depthwise 3x3), then mix the channels (pointwise 1x1).
    """
    def norm_relu():
        return [layers.BatchNormalization(momentum=0.9), layers.ReLU()]

    stack = [
        keras.Input((N_FRAMES, N_MELS)),
        layers.Normalization(axis=None, name="normalize"),
        layers.Reshape((N_FRAMES, N_MELS, 1)),
        layers.Conv2D(channels, (10, 4), strides=2, padding="same", use_bias=False), *norm_relu(),
    ]
    for block in range(blocks):
        strides = 2 if block == 0 else 1  # shrink the picture early: 4x fewer multiplications after it
        stack += [layers.DepthwiseConv2D(3, strides=strides, padding="same", use_bias=False), *norm_relu(),
                  layers.Conv2D(channels, 1, use_bias=False), *norm_relu()]
    stack += [layers.GlobalAveragePooling2D(), layers.Dropout(0.2),
              layers.Dense(n_labels, activation="softmax", name="decide")]
    return keras.Sequential(stack, name="ds_cnn")


MODELS = {"cnn": cnn, "ds_cnn": ds_cnn}


def multiplications(model: keras.Model) -> int:
    """Multiplications for one prediction, a rough guide to how long a chip needs."""
    total = 0
    for layer in model.layers:
        if isinstance(layer, layers.DepthwiseConv2D):
            _, height, width, channels = layer.output.shape
            total += height * width * channels * layer.kernel_size[0] * layer.kernel_size[1]
        elif isinstance(layer, layers.Conv2D):
            _, height, width, channels = layer.output.shape
            inputs = layer.input.shape[-1]
            total += height * width * channels * inputs * layer.kernel_size[0] * layer.kernel_size[1]
        elif isinstance(layer, layers.Dense):
            total += layer.input.shape[-1] * layer.units
    return total
