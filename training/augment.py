"""Make varied copies of a training clip: shift in time, cheap-microphone filter, noise, volume.

Use on the TRAINING split only. Validation and test clips must stay untouched,
otherwise the measured accuracy no longer describes real recordings.
"""
import numpy as np

from features import SAMPLE_RATE_HZ

MAX_SHIFT_MS = 100          # recorder centres the word, so this never cuts it off much
SNR_DB = (5.0, 25.0)        # voice louder than noise by this much; lower = harder
GAIN_DB = (-12.0, 6.0)      # far away ... close to the microphone
LOW_CUT_HZ = (50.0, 300.0)  # small microphones lose the lowest
HIGH_CUT_HZ = (4500.0, 7800.0)  # ... and the highest frequencies


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def shift(x: np.ndarray, samples: int) -> np.ndarray:
    """Positive = later. The gap is filled with silence."""
    out = np.zeros_like(x)
    if samples >= 0:
        out[samples:] = x[:len(x) - samples]
    else:
        out[:samples] = x[-samples:]
    return out


def band_limit(x: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
    """Smoothly remove what is below low_hz and above high_hz."""
    freqs = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE_HZ)
    keep = 1 / np.sqrt(1 + (low_hz / np.maximum(freqs, 1e-3)) ** 4)
    keep = keep / np.sqrt(1 + (freqs / high_hz) ** 8)
    return np.fft.irfft(np.fft.rfft(x) * keep, n=len(x))


def add_noise(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix in noise so that the voice is snr_db louder than the noise."""
    if len(noise) != len(x):
        raise ValueError(f"noise has {len(noise)} samples, clip has {len(x)}")
    signal, level = _rms(x), _rms(noise)
    if signal == 0 or level == 0:
        return x.copy()
    return x + noise * (signal / level / 10 ** (snr_db / 20))


def gain(x: np.ndarray, db: float) -> np.ndarray:
    return x * 10 ** (db / 20)


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


def augment(audio: np.ndarray, noises: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """int16 clip -> one random int16 variant. Same rng seed gives the same result."""
    if audio.dtype != np.int16:
        raise TypeError(f"expected int16 audio, got {audio.dtype}")
    limit = MAX_SHIFT_MS * SAMPLE_RATE_HZ // 1000
    x = shift(audio.astype(np.float64), int(rng.integers(-limit, limit + 1)))
    if rng.random() < 0.5:
        x = band_limit(x, rng.uniform(*LOW_CUT_HZ), rng.uniform(*HIGH_CUT_HZ))
    if noises and rng.random() < 0.8:
        noise = noises[rng.integers(len(noises))].astype(np.float64)
        x = add_noise(x, np.roll(noise, rng.integers(len(noise))), rng.uniform(*SNR_DB))
    return to_int16(gain(x, rng.uniform(*GAIN_DB)))
