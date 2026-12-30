"""Score a trained model: confusion matrix, then miss / false alarm rates for one wake word.

  python training/evaluate.py                 # val split, use this while choosing a model
  python training/evaluate.py --split test    # only once, for the final number
  python training/evaluate.py --wake stop --threshold 0.8

Writes models/<name>_confusion_<split>.png.
"""
import argparse
import sys
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import find_clips, load_features, split_clips
from prepare_data import MINI
from train import OUT


def confusion_matrix(y: np.ndarray, guess: np.ndarray, n: int) -> np.ndarray:
    """Row = true label, column = model's answer, value = number of clips."""
    counts = np.zeros((n, n), dtype=int)
    np.add.at(counts, (y, guess), 1)
    return counts


def wake_errors(y: np.ndarray, prob: np.ndarray, wake: int, threshold: float) -> tuple[float, float]:
    """The device fires when P(wake word) >= threshold.

    Returns (miss rate over wake-word clips, false alarm rate over all other clips), 0..1.
    """
    fired, is_wake = prob[:, wake] >= threshold, y == wake
    return float(np.mean(~fired[is_wake])), float(np.mean(fired[~is_wake]))


def plot_confusion(counts: np.ndarray, labels: list[str], path: Path) -> None:
    percent = 100 * counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
    for row, col in np.ndindex(counts.shape):
        if counts[row, col]:
            ax.text(col, row, counts[row, col], ha="center", va="center",
                    color="white" if percent[row, col] > 55 else "#191919")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Model đoán", color="#666666")
    ax.set_ylabel("Từ thật sự được nói", color="#666666")
    ax.set_title("Số mẫu; đường chéo là đoán đúng", loc="left", fontsize=12, color="#191919")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Score a trained keyword model")
    ap.add_argument("--model", default="cnn")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--wake", default="stop", help="word that plays the role of the wake word")
    ap.add_argument("--threshold", type=float, help="show only this threshold instead of a range")
    args = ap.parse_args()

    path = OUT / f"{args.model}.keras"
    if not path.exists():
        sys.exit(f"Chưa có {path}, hãy chạy trước: python training/train.py --model {args.model}")
    labels = (OUT / f"{args.model}_labels.txt").read_text(encoding="utf-8").split()
    if args.wake not in labels:
        ap.error(f"--wake phải là một trong: {', '.join(labels)}")

    x, y = load_features(split_clips(find_clips(MINI))[args.split], labels)
    prob = keras.models.load_model(path).predict(x, verbose=0)
    counts = confusion_matrix(y, prob.argmax(axis=1), len(labels))
    image = OUT / f"{args.model}_confusion_{args.split}.png"
    plot_confusion(counts, labels, image)

    print(f"Tập {args.split}: đúng {np.trace(counts)}/{len(y)} mẫu = {100 * np.trace(counts) / len(y):.1f}%\n")
    print("Đúng theo từng từ:")
    for i, label in enumerate(labels):
        wrong = counts[i].copy()
        wrong[i] = 0
        worst = f"hay nhầm thành '{labels[wrong.argmax()]}' ({wrong.max()} lần)" if wrong.any() else ""
        print(f"  {label:<6} {100 * counts[i, i] / counts[i].sum():5.1f}%  {worst}")

    print(f"\nNếu '{args.wake}' là wake word:")
    print(f"  {'ngưỡng':<8}{'bỏ sót':>9}{'báo nhầm':>11}")
    for threshold in [args.threshold] if args.threshold is not None else [0.3, 0.5, 0.7, 0.9, 0.97]:
        miss, false_alarm = wake_errors(y, prob, labels.index(args.wake), threshold)
        print(f"  {threshold:<8}{100 * miss:>8.1f}%{100 * false_alarm:>10.1f}%")
    print(f"\nĐã lưu confusion matrix vào {image}")


if __name__ == "__main__":
    main()
