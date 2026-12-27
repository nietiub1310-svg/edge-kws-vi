"""Load labelled clips and split them into train/val/test by speaker.

Layout: <root>/<label>/<speaker>_*.wav, used by both tools/record.py and Speech Commands.
All clips of one speaker land in the same split, so val and test only hold unheard voices.
"""
import hashlib
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from features import SAMPLE_RATE_HZ, log_mel

CLIP_SAMPLES = SAMPLE_RATE_HZ  # 1 second
SPLITS = ("train", "val", "test")
VAL_PERCENT = 10
TEST_PERCENT = 10


@dataclass(frozen=True)
class Clip:
    path: Path
    label: str
    speaker: str


def split_of(speaker: str) -> str:
    """Same speaker always gives the same split, also after more data is added."""
    bucket = int(hashlib.sha256(speaker.encode()).hexdigest(), 16) % 100
    if bucket < TEST_PERCENT:
        return "test"
    if bucket < TEST_PERCENT + VAL_PERCENT:
        return "val"
    return "train"


def find_clips(root: Path) -> list[Clip]:
    clips = [Clip(p, p.parent.name, p.stem.split("_")[0]) for p in sorted(root.glob("*/*.wav"))]
    if not clips:
        raise FileNotFoundError(f"no <label>/<speaker>_*.wav files in {root}")
    return clips


def split_clips(clips: list[Clip]) -> dict[str, list[Clip]]:
    splits = {name: [] for name in SPLITS}
    for clip in clips:
        splits[split_of(clip.speaker)].append(clip)
    return splits


def read_wav(path: Path) -> np.ndarray:
    """int16 mono audio, cut or padded with silence to exactly one second."""
    with wave.open(str(path), "rb") as w:
        found = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        if found != (SAMPLE_RATE_HZ, 1, 2):
            raise ValueError(f"{path}: need 16 kHz mono 16-bit, got (rate, channels, bytes) = {found}")
        audio = np.frombuffer(w.readframes(CLIP_SAMPLES), dtype="<i2").astype(np.int16)
    return np.pad(audio, (0, CLIP_SAMPLES - len(audio)))


def load_features(clips: list[Clip], labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """x: float32 (clips, frames, mels); y: position of each clip's label in `labels`."""
    x = np.stack([log_mel(read_wav(c.path)) for c in clips])
    y = np.array([labels.index(c.label) for c in clips], dtype=np.int64)
    return x, y
