"""Show and save what each augmentation does to one clip.

  python training/show_augment.py                 # built-in demo sound, no recording needed
  python training/show_augment.py path/to/clip.wav

Writes augment_demo/: one WAV per version (listen to them) and augment.png.
"""
import argparse
import wave
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import augment as aug
from features import SAMPLE_RATE_HZ, log_mel
from show_features import read_wav


def demo_voice() -> np.ndarray:
    """Two buzzy 'syllables' with silence around them, roughly shaped like a short phrase."""
    t = np.arange(SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ
    x = np.zeros(len(t))
    for start, end, pitch, formant in ((0.25, 0.42, 150, 700), (0.48, 0.75, 130, 1800)):
        envelope = np.where((t > start) & (t < end), np.sin(np.pi * (t - start) / (end - start)), 0)
        for h in range(1, 40):
            hz = h * pitch
            x += envelope * np.sin(2 * np.pi * hz * t) * (0.05 + np.exp(-(((hz - formant) / 500) ** 2)))
    x += np.random.default_rng(1).normal(0, 0.002, len(t))
    return aug.to_int16(x / np.abs(x).max() * 12000)


def main() -> None:
    ap = argparse.ArgumentParser(description="Demonstrate data augmentation")
    ap.add_argument("wav", nargs="?", type=Path)
    ap.add_argument("--out", type=Path, default=Path("augment_demo"))
    args = ap.parse_args()

    clip = read_wav(args.wav) if args.wav else demo_voice()
    x = clip.astype(np.float64)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1000, len(x))
    versions = [
        ("1_goc", "1. Gốc", x),
        ("2_dich", "2. Dịch muộn 100 ms", aug.shift(x, SAMPLE_RATE_HZ // 10)),
        ("3_mic_re", "3. Mic rẻ (mất trầm, mất cao)", aug.band_limit(x, 300, 4500)),
        ("4_on", "4. Thêm tiếng ồn", aug.add_noise(x, noise, 8)),
        ("5_nho", "5. Nói từ xa (nhỏ hơn 12 dB)", aug.gain(x, -12)),
        ("6_ngau_nhien", "6. Trộn ngẫu nhiên", aug.augment(clip, [aug.to_int16(noise)], rng)),
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
    mels = [log_mel(aug.to_int16(v)) for _, _, v in versions]
    low, high = min(m.min() for m in mels), max(m.max() for m in mels)  # same colours in every panel
    for ax, mel, (name, title, version) in zip(axes.flat, mels, versions):
        im = ax.imshow(mel.T, origin="lower", aspect="auto", cmap="Blues", vmin=low, vmax=high,
                       extent=(0, len(x) / SAMPLE_RATE_HZ, 0, mel.shape[1]))
        ax.set_title(title, loc="left", fontsize=11, color="#222222")
        ax.tick_params(colors="#666666")
        with wave.open(str(args.out / f"{name}.wav"), "wb") as w:
            w.setparams((1, 2, SAMPLE_RATE_HZ, 0, "NONE", ""))
            w.writeframes(aug.to_int16(version).astype("<i2").tobytes())
    fig.supxlabel("Thời gian (giây)", fontsize=10, color="#666666")
    fig.supylabel("Nhóm tần số (dưới = trầm, trên = cao)", fontsize=10, color="#666666")
    fig.colorbar(im, ax=axes, label="Năng lượng (log), đậm = to")
    fig.savefig(args.out / "augment.png", dpi=130)
    print(f"Đã lưu {len(versions)} file WAV và augment.png vào {args.out.resolve()}")


if __name__ == "__main__":
    main()
