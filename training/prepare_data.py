"""Download the practice dataset (once), split it by speaker and show the result.

  python training/prepare_data.py

Mini Speech Commands: 8 English words x 1000 one-second clips from many speakers.
It is only for practising the pipeline before "Hey Nova" recordings exist.
"""
import random
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from dataset import SPLITS, find_clips, load_features, split_clips

URL = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
PUBLIC = Path(__file__).resolve().parents[1] / "data" / "public"
MINI = PUBLIC / "mini_speech_commands"
EXPECTED_CLIPS = 8000


def show_progress(blocks: int, block_size: int, total: int) -> None:
    done = min(blocks * block_size, total)
    print(f"\rĐang tải: {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)


def download() -> None:
    if len(list(MINI.glob("*/*.wav"))) == EXPECTED_CLIPS:
        print(f"Đã có dữ liệu trong {MINI}")
        return
    PUBLIC.mkdir(parents=True, exist_ok=True)
    archive = PUBLIC / "mini_speech_commands.zip"
    urllib.request.urlretrieve(URL, archive, show_progress)
    print("\nĐang giải nén...")
    with zipfile.ZipFile(archive) as z:
        z.extractall(PUBLIC, [n for n in z.namelist() if n.startswith(MINI.name + "/")])
    archive.unlink()


def heard_before(train, test) -> float:
    """Percent of test clips whose speaker is also in train."""
    known = {c.speaker for c in train}
    return 100 * sum(c.speaker in known for c in test) / len(test)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    download()
    clips = find_clips(MINI)
    labels = sorted({c.label for c in clips})
    splits = split_clips(clips)

    print(f"\n{'nhãn':<8}" + "".join(f"{s:>8}" for s in SPLITS))
    for label in labels:
        print(f"{label:<8}" + "".join(f"{sum(c.label == label for c in splits[s]):>8}" for s in SPLITS))
    print(f"{'tổng':<8}" + "".join(f"{len(splits[s]):>8}" for s in SPLITS))
    print(f"{'người':<8}" + "".join(f"{len({c.speaker for c in splits[s]}):>8}" for s in SPLITS))

    shuffled = random.Random(0).sample(clips, len(clips))
    n_test = len(splits["test"])
    print("\nMẫu test có giọng đã xuất hiện trong train:")
    print(f"  chia ngẫu nhiên từng file: {heard_before(shuffled[n_test:], shuffled[:n_test]):.0f}%")
    print(f"  chia theo người nói:       {heard_before(splits['train'], splits['test']):.0f}%")

    start = time.perf_counter()
    x, y = load_features(splits["val"], labels)
    print(f"\nThử nạp tập val: x {x.shape}, y {y.shape}, mất {time.perf_counter() - start:.1f} giây")


if __name__ == "__main__":
    main()
