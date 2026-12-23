"""Log-mel features, the exact reference for firmware/kws_node/main/log_mel.c.

audio (16000 samples) -> 49 frames x 40 mel bins

Per frame: 480 samples (30 ms) -> Hann window -> FFT -> power -> mel filters -> log
Constants must match firmware/kws_node/main/app_config.h (tests/test_features.py checks).
tests/test_c_log_mel.py compares the output of both versions.
"""
import numpy as np

SAMPLE_RATE_HZ = 16000
WINDOW_SAMPLES = 480  # 30 ms
HOP_SAMPLES = 320     # 20 ms
N_MELS = 40
N_FRAMES = 49

N_FFT = 512           # next power of two above 480; the rest is zero-padded
F_MIN_HZ = 20.0
F_MAX_HZ = 8000.0     # half the sample rate
LOG_EPS = 1e-6        # avoids log(0) in silence


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_edges_hz() -> np.ndarray:
    """N_MELS + 2 points, evenly spaced in mel. Filter m spans edges m .. m+2, peak at m+1."""
    return mel_to_hz(np.linspace(hz_to_mel(F_MIN_HZ), hz_to_mel(F_MAX_HZ), N_MELS + 2))


def mel_filterbank() -> np.ndarray:
    """Triangular filters, shape (N_MELS, N_FFT // 2 + 1)."""
    freqs = np.arange(N_FFT // 2 + 1) * SAMPLE_RATE_HZ / N_FFT
    edges = mel_edges_hz()
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0.0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))


_HANN = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WINDOW_SAMPLES) / WINDOW_SAMPLES)
_MEL = mel_filterbank()


def log_mel(audio: np.ndarray) -> np.ndarray:
    """int16 audio -> float32 array (frames, N_MELS). One second gives N_FRAMES frames."""
    if audio.dtype != np.int16:
        raise TypeError(f"expected int16 audio, got {audio.dtype}")
    if len(audio) < WINDOW_SAMPLES:
        raise ValueError(f"need at least {WINDOW_SAMPLES} samples, got {len(audio)}")
    x = audio.astype(np.float64) / 32768.0
    starts = np.arange(0, len(x) - WINDOW_SAMPLES + 1, HOP_SAMPLES)
    frames = x[starts[:, None] + np.arange(WINDOW_SAMPLES)]
    power = np.abs(np.fft.rfft(frames * _HANN, n=N_FFT)) ** 2
    return np.log(power @ _MEL.T + LOG_EPS).astype(np.float32)
