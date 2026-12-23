import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
import features as f  # noqa: E402


def tone(hz: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(f.SAMPLE_RATE_HZ) / f.SAMPLE_RATE_HZ
    return (amp * 32767 * np.sin(2 * np.pi * hz * t)).astype(np.int16)


@pytest.mark.parametrize("name", ["SAMPLE_RATE_HZ", "WINDOW_SAMPLES", "HOP_SAMPLES", "N_FFT", "N_MELS", "N_FRAMES"])
def test_constants_match_firmware(name):
    header = (ROOT / "firmware/kws_node/main/app_config.h").read_text(encoding="utf-8")
    assert int(re.search(rf"#define {name} (\d+)", header).group(1)) == getattr(f, name)


def test_one_second_gives_expected_shape():
    assert f.log_mel(tone(440)).shape == (f.N_FRAMES, f.N_MELS)


def test_every_mel_filter_is_used():
    assert (f.mel_filterbank().sum(axis=1) > 0).all()


@pytest.mark.parametrize("hz", [300, 1000, 3000, 6000])
def test_tone_lights_up_the_right_bin(hz):
    peak = f.log_mel(tone(hz)).mean(axis=0).argmax()
    edges = f.mel_edges_hz()
    assert edges[peak] < hz < edges[peak + 2]


def test_silence_is_finite():
    assert np.allclose(f.log_mel(np.zeros(16000, np.int16)), np.log(f.LOG_EPS))


def test_rejects_float_audio():
    with pytest.raises(TypeError):
        f.log_mel(np.zeros(16000))
