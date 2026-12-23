"""Compile the firmware's log_mel.c on the PC and compare it with training/features.py."""
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
import features as f  # noqa: E402

MAX_ERROR = 0.01  # in log units, i.e. about 1 % of energy


def compiler() -> list[str]:
    for name in ("gcc", "clang", "cc"):
        if shutil.which(name):
            return [name]
    if importlib.util.find_spec("ziglang"):  # pip package that bundles a C compiler
        return [sys.executable, "-m", "ziglang", "cc"]
    pytest.fail("no C compiler: run  pip install -r training/requirements.txt")


@pytest.fixture(scope="module")
def c_log_mel(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c_features")
    exe = tmp / "log_mel_cli.exe"
    firmware = ROOT / "firmware/kws_node/main"
    subprocess.run([*compiler(), "-O2", "-Wall", "-I", str(firmware), str(firmware / "log_mel.c"),
                    str(Path(__file__).with_name("log_mel_cli.c")), "-o", str(exe), "-lm"], check=True)

    def run(audio: np.ndarray) -> np.ndarray:
        audio.astype("<i2").tofile(tmp / "in.raw")
        subprocess.run([str(exe), str(tmp / "in.raw"), str(tmp / "out.raw")], check=True)
        return np.fromfile(tmp / "out.raw", dtype="<f4").reshape(-1, f.N_MELS)

    return run


def signals():
    t = np.arange(f.SAMPLE_RATE_HZ) / f.SAMPLE_RATE_HZ
    rng = np.random.default_rng(0)
    sweep = np.sin(2 * np.pi * (100 * t + 3500 * t**2))  # 100 Hz -> 7100 Hz
    return {
        "silence": np.zeros(len(t)),
        "tone_300hz": 0.3 * np.sin(2 * np.pi * 300 * t),
        "loud_sweep": 0.99 * sweep,
        "quiet_noise": rng.normal(0, 0.001, len(t)),
        "loud_noise": rng.normal(0, 0.3, len(t)),
        "sweep_in_noise": 0.2 * sweep + rng.normal(0, 0.02, len(t)),
    }


@pytest.mark.parametrize("name", list(signals()))
def test_c_matches_python(c_log_mel, name):
    audio = (np.clip(signals()[name], -1, 1) * 32767).astype(np.int16)
    expected, actual = f.log_mel(audio), c_log_mel(audio)
    assert actual.shape == expected.shape == (f.N_FRAMES, f.N_MELS)
    error = np.abs(actual - expected).max()
    print(f"{name}: sai số lớn nhất {error:.6f}")
    assert error < MAX_ERROR
