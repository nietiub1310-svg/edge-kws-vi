import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset as ds  # noqa: E402


def write_wav(path, audio, rate=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(audio, dtype="<i2").tobytes())


@pytest.fixture
def root(tmp_path):
    for i in range(200):
        for label in ("yes", "no"):
            write_wav(tmp_path / label / f"sp{i:03d}_nohash_0.wav", [i] * 100)
    return tmp_path


def test_no_speaker_is_in_two_splits_and_no_clip_is_lost(root):
    clips = ds.find_clips(root)
    splits = ds.split_clips(clips)
    speakers = [{c.speaker for c in splits[s]} for s in ds.SPLITS]
    assert all(speakers)
    assert sum(map(len, speakers)) == len(set.union(*speakers)) == 200
    assert sorted(sum(splits.values(), []), key=lambda c: c.path) == clips


def test_adding_data_does_not_move_existing_speakers(root):
    before = {c.path: s for s, cs in ds.split_clips(ds.find_clips(root)).items() for c in cs}
    write_wav(root / "yes" / "new_0001.wav", [0])
    after = {c.path: s for s, cs in ds.split_clips(ds.find_clips(root)).items() for c in cs}
    assert before.items() <= after.items() and len(after) == len(before) + 1


def test_split_sizes_are_close_to_80_10_10():
    names = [ds.split_of(f"speaker{i}") for i in range(5000)]
    for split, share in (("train", 0.8), ("val", 0.1), ("test", 0.1)):
        assert names.count(split) / 5000 == pytest.approx(share, abs=0.02)


@pytest.mark.parametrize("length", [100, 16000, 20000])
def test_clip_is_always_one_second(tmp_path, length):
    write_wav(tmp_path / "a.wav", np.full(length, 7))
    audio = ds.read_wav(tmp_path / "a.wav")
    assert audio.shape == (16000,) and audio.dtype == np.int16
    assert (audio == 7).sum() == min(length, 16000)


def test_wrong_sample_rate_is_rejected(tmp_path):
    write_wav(tmp_path / "a.wav", [0], rate=44100)
    with pytest.raises(ValueError, match="16 kHz"):
        ds.read_wav(tmp_path / "a.wav")


def test_features_and_labels_line_up(root):
    clips = ds.find_clips(root)[:3] + ds.find_clips(root)[-3:]
    x, y = ds.load_features(clips, ["no", "yes"])
    assert x.shape == (6, 49, 40) and x.dtype == np.float32
    assert y.tolist() == [0, 0, 0, 1, 1, 1]


def test_empty_folder_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        ds.find_clips(tmp_path)
