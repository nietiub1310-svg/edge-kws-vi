"""Train a model on the practice dataset and draw how it learned.

  python training/train.py
  python training/train.py --model ds_cnn --epochs 40

Writes models/<name>.keras (the version with the best val loss), <name>_labels.txt and
<name>_history.png. The test split is not used here; see evaluate.py.
"""
import argparse
import sys
import time
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import find_clips, load_features, split_clips
from models import MODELS, multiplications
from prepare_data import MINI

OUT = Path(__file__).resolve().parents[1] / "models"
SEED = 0


def plot_history(history: dict, path: Path) -> None:
    epochs = range(1, len(history["accuracy"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for key, name, color in (("accuracy", "train", "#257de0"), ("val_accuracy", "val", "#f47230")):
        ax.plot(epochs, [100 * v for v in history[key]], color=color, linewidth=2, label=name)
    ax.set_title("Độ chính xác sau mỗi epoch (%)", loc="left", fontsize=12, color="#191919")
    ax.set_xlabel("Epoch (số lần học hết tập train)", color="#666666")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.tick_params(colors="#666666")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Train a keyword model")
    ap.add_argument("--model", choices=MODELS, default="cnn")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    try:
        clips = find_clips(MINI)
    except FileNotFoundError:
        sys.exit("Chưa có dữ liệu, hãy chạy trước: python training/prepare_data.py")

    keras.utils.set_random_seed(SEED)
    labels = sorted({c.label for c in clips})
    splits = split_clips(clips)
    print("Đang tính log-mel...")
    x_train, y_train = load_features(splits["train"], labels)
    x_val, y_val = load_features(splits["val"], labels)

    model = MODELS[args.model](len(labels))
    model.get_layer("normalize").adapt(x_train)
    model.compile(keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print(f"Model {args.model}: {model.count_params():,} tham số, "
          f"{multiplications(model) / 1e6:.2f} triệu phép nhân mỗi lần đoán")
    print(f"{len(x_train)} mẫu train, {len(x_val)} mẫu val")

    OUT.mkdir(exist_ok=True)
    path = OUT / f"{args.model}.keras"
    start = time.perf_counter()
    history = model.fit(
        x_train, y_train, validation_data=(x_val, y_val), epochs=args.epochs, batch_size=64, verbose=2,
        callbacks=[
            keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5),  # 5 epochs without progress
        ],
    ).history
    (OUT / f"{args.model}_labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    plot_history(history, OUT / f"{args.model}_history.png")

    best = min(range(len(history["val_loss"])), key=history["val_loss"].__getitem__)
    print(f"\nTrain xong sau {time.perf_counter() - start:.0f} giây")
    print(f"Bản tốt nhất là epoch {best + 1}: train {100 * history['accuracy'][best]:.1f}%, "
          f"val {100 * history['val_accuracy'][best]:.1f}%")
    print(f"Đã lưu model và biểu đồ vào {OUT}")


if __name__ == "__main__":
    main()
