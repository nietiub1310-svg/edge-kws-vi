import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import augment as aug  # noqa: E402

T = np.arange(16000) / 16000


def tone(hz, amp=8000):
    return amp * np.sin(2 * np.pi * hz * T)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def test_shift_moves_and_never_wraps_around():
    x = np.arange(1.0, 11.0)
    assert aug.shift(x, 3).tolist() == [0, 0, 0, 1, 2, 3, 4, 5, 6, 7]
    assert aug.shift(x, -3).tolist() == [4, 5, 6, 7, 8, 9, 10, 0, 0, 0]
    assert aug.shift(x, 0).tolist() == x.tolist()


@pytest.mark.parametrize("snr", [0, 5, 20])
def test_noise_level_matches_requested_snr(snr):
    x, noise = tone(440), np.random.default_rng(0).normal(0, 50, 16000)
    added = aug.add_noise(x, noise, snr) - x
    assert 20 * np.log10(rms(x) / rms(added)) == pytest.approx(snr, abs=0.01)


def test_band_limit_keeps_voice_and_removes_edges():
    kept = {hz: rms(aug.band_limit(tone(hz), 300, 4500)) / rms(tone(hz)) for hz in (50, 1000, 7500)}
    assert kept[1000] > 0.95 and kept[50] < 0.1 and kept[7500] < 0.2


def test_loud_audio_saturates_instead_of_wrapping():
    assert aug.to_int16(np.array([40000.0, -40000.0])).tolist() == [32767, -32768]


def test_augment_is_reproducible_varied_and_leaves_input_alone():
    clip, noise = aug.to_int16(tone(440)), aug.to_int16(np.random.default_rng(0).normal(0, 500, 16000))
    before = clip.copy()
    a, b, c = (aug.augment(clip, [noise], np.random.default_rng(s)) for s in (1, 1, 2))
    assert a.dtype == np.int16 and a.shape == clip.shape
    assert (a == b).all() and (a != c).any() and (clip == before).all()


def test_augment_handles_silence_and_no_noise_files():
    silent = np.zeros(16000, np.int16)
    for seed in range(20):
        assert not aug.augment(silent, [], np.random.default_rng(seed)).any()
