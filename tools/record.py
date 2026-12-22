"""Record 1-second training clips (16 kHz, 16-bit, mono) with the PC microphone.

Examples:
  python tools/record.py --label hey_nova --speaker nie --count 20
  python tools/record.py --label unknown  --speaker nie --count 20
  python tools/record.py --label noise    --speaker nie --seconds 60

Clips are saved to data/raw/<label>/<speaker>_<number>.wav and are git-ignored.
Running the command again continues the numbering, nothing is overwritten.
"""
import argparse
import re
import sys
import wave
from pathlib import Path

import numpy as np

RATE = 16000
CLIP = RATE          # 1 s, must match N_FRAMES in firmware/kws_node/main/app_config.h
TAKE_SECONDS = 2.0   # we record 2 s and keep the 1 s that contains the voice
MIN_PEAK = 1000      # below this the voice is too quiet
CLIP_PEAK = 32700    # at this level the microphone is saturated

ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"

# Words the model must NOT react to: near-sounding ones first, then daily speech.
UNKNOWN_PROMPTS = [
    "hay", "hay là", "hay nói", "nô nức", "Noel", "Hà Nội", "hey", "nova", "hê lô", "Nô-ê",
    "hay lắm", "nói vậy", "no quá", "hai năm", "ê này", "bật đèn", "tắt quạt", "mở cửa",
    "xin chào", "cảm ơn", "mấy giờ rồi", "đi ăn cơm", "không sao", "được rồi", "hôm nay",
    "ngày mai", "alo", "mẹ ơi", "anh ơi", "một hai ba",
]


def crop_loudest(audio: np.ndarray, size: int = CLIP) -> np.ndarray:
    """Return the `size` samples holding the most energy, with the voice centred."""
    if len(audio) <= size:
        return np.pad(audio, (0, size - len(audio)))
    x = audio.astype(np.float64)
    x -= x.mean()
    total = np.concatenate(([0.0], np.cumsum(x * x)))
    energy = total[size:] - total[:-size]
    best = int(energy.argmax())
    # Many positions contain the whole word; take the middle of that plateau.
    good = energy >= 0.98 * energy[best]
    lo = hi = best
    while lo > 0 and good[lo - 1]:
        lo -= 1
    while hi < len(good) - 1 and good[hi + 1]:
        hi += 1
    start = (lo + hi) // 2
    return audio[start:start + size]


def check(clip: np.ndarray) -> str | None:
    """Return a problem description, or None if the clip is usable."""
    peak = int(np.abs(clip.astype(np.int32)).max())
    if peak < MIN_PEAK:
        return f"quá nhỏ (đỉnh {peak}), nói to hơn hoặc lại gần mic"
    if peak >= CLIP_PEAK:
        return "bị vỡ tiếng, nói nhỏ hơn hoặc ra xa mic"
    return None


def next_index(folder: Path, speaker: str) -> int:
    used = [int(m.group(1)) for p in folder.glob(f"{speaker}_*.wav")
            if (m := re.fullmatch(rf"{re.escape(speaker)}_(\d+)", p.stem))]
    return max(used, default=0) + 1


def save_wav(path: Path, clip: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(clip.astype("<i2").tobytes())


def record(sd, seconds: float) -> np.ndarray:
    audio = sd.rec(int(seconds * RATE), samplerate=RATE, channels=1, dtype="int16")
    sd.wait()
    return audio[:, 0]


def record_words(sd, folder: Path, args) -> int:
    saved = 0
    index = next_index(folder, args.speaker)
    while saved < args.count:
        word = "Hey Nova" if args.label == "hey_nova" else UNKNOWN_PROMPTS[(index - 1) % len(UNKNOWN_PROMPTS)]
        if input(f'\n[{saved + 1}/{args.count}] Nhấn Enter rồi nói: "{word}"  (q = thoát) ').strip().lower() == "q":
            break
        print("  ● đang thu...", flush=True)
        clip = crop_loudest(record(sd, TAKE_SECONDS))
        problem = check(clip)
        if problem:
            print(f"  ✗ {problem}. Thu lại.")
            continue
        sd.play(clip, RATE)
        sd.wait()
        if input("  Enter = giữ, r = thu lại: ").strip().lower() == "r":
            continue
        path = folder / f"{args.speaker}_{index:04d}.wav"
        save_wav(path, clip)
        print(f"  ✓ {path.name}")
        saved += 1
        index += 1
    return saved


def record_noise(sd, folder: Path, args) -> int:
    input(f"\nNhấn Enter để thu {args.seconds} giây tiếng ồn nền (đừng nói Hey Nova) ")
    print("  ● đang thu...", flush=True)
    audio = record(sd, args.seconds)
    index = next_index(folder, args.speaker)
    clips = len(audio) // CLIP
    for i in range(clips):
        save_wav(folder / f"{args.speaker}_{index + i:04d}.wav", audio[i * CLIP:(i + 1) * CLIP])
    return clips


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Record KWS training clips")
    ap.add_argument("--label", required=True, choices=["hey_nova", "unknown", "noise"])
    ap.add_argument("--speaker", required=True, help="short id without spaces or accents, e.g. nie, sp01")
    ap.add_argument("--count", type=int, default=20, help="clips to record (hey_nova, unknown)")
    ap.add_argument("--seconds", type=int, default=60, help="length to record (noise)")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9]+", args.speaker):
        ap.error("--speaker chỉ dùng chữ thường không dấu và số, ví dụ: nie, sp01")

    import sounddevice as sd

    folder = ROOT / args.label
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Mic: {sd.query_devices(kind='input')['name']}")
    saved = record_noise(sd, folder, args) if args.label == "noise" else record_words(sd, folder, args)
    total = len(list(folder.glob("*.wav")))
    print(f"\nĐã lưu {saved} mẫu. Nhãn {args.label} hiện có {total} mẫu trong {folder}")


if __name__ == "__main__":
    main()
