"""Draw the waveform and log-mel image of a clip.

  python training/show_features.py                 # built-in demo sound, no recording needed
  python training/show_features.py path/to/clip.wav
"""
import argparse
import wave
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import HOP_SAMPLES, N_MELS, SAMPLE_RATE_HZ, WINDOW_SAMPLES, hz_to_mel, log_mel, mel_edges_hz


def demo_sound() -> np.ndarray:
    """1 s: low tone 300 Hz, then high tone 3000 Hz, then hiss (noise)."""
    t = np.arange(SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ
    x = np.where(t < 1 / 3, np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 3000 * t))
    noise = np.random.default_rng(0).normal(0, 0.4, len(t))
    x = np.where(t < 2 / 3, x, noise)
    return (np.clip(x * 0.3, -1, 1) * 32767).astype(np.int16)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (SAMPLE_RATE_HZ, 2, 1):
            raise SystemExit(f"{path}: need 16 kHz, 16-bit, mono")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.int16)


def main() -> None:
    ap = argparse.ArgumentParser(description="Draw log-mel features")
    ap.add_argument("wav", nargs="?", type=Path)
    ap.add_argument("--out", type=Path, default=Path("features.png"))
    args = ap.parse_args()

    audio = read_wav(args.wav) if args.wav else demo_sound()
    mel = log_mel(audio)
    seconds = len(audio) / SAMPLE_RATE_HZ
    print(f"{len(audio)} mẫu âm thanh -> {mel.shape[0]} khung x {mel.shape[1]} số = {mel.size} số")

    ink, muted = "#222222", "#666666"
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=[1, 2], layout="constrained")
    a.plot(np.arange(len(audio)) / SAMPLE_RATE_HZ, audio, color="#2a78d6", linewidth=0.5)
    a.set_title("Sóng âm: chip nhận được", loc="left", color=ink)
    a.set_ylabel("Biên độ", color=muted)

    # frame i covers [i*hop, i*hop + window]; draw it at its hop position
    offset = (WINDOW_SAMPLES - HOP_SAMPLES) / 2 / SAMPLE_RATE_HZ
    end = offset + mel.shape[0] * HOP_SAMPLES / SAMPLE_RATE_HZ
    im = b.imshow(mel.T, origin="lower", aspect="auto", cmap="Blues", extent=(offset, end, -0.5, N_MELS - 0.5))
    centers = hz_to_mel(mel_edges_hz()[1:-1])
    ticks = [100, 300, 1000, 3000, 7000]
    b.set_yticks(np.interp(hz_to_mel(ticks), centers, np.arange(N_MELS)), [str(t) for t in ticks])
    b.set_title("Log-mel: model nhìn thấy", loc="left", color=ink)
    b.set_ylabel("Tần số (Hz)", color=muted)
    b.set_xlabel("Thời gian (giây)", color=muted)
    b.set_xlim(0, seconds)
    fig.colorbar(im, ax=b, label="Năng lượng (log), đậm = to")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=muted)
    fig.savefig(args.out, dpi=130)
    print(f"Đã lưu ảnh: {args.out.resolve()}")


if __name__ == "__main__":
    main()
