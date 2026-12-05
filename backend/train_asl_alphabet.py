import argparse
import csv
import os
import random
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ResNet_model import load_resnet_model
from asl_alphabet_model import MODEL_PATH, build_preprocess, image_to_pil

#This is the Resnet model fine tuned on the ASL Alphabet dataset: https://www.kaggle.com/datasets/grassknoted/asl-alphabet

DATASET_DIR = Path(__file__).resolve().parent / "data" / "asl-alphabet"
CLASS_FOLDERS = {chr(code) for code in range(ord("A"), ord("Z") + 1)}
CLASS_FOLDERS.update({"del", "nothing", "space"})
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def find_class_root(root):
    root = Path(root)
    candidates = [
        root,
        root / "asl_alphabet_train",
        root / "asl_alphabet_train" / "asl_alphabet_train"
    ]

    for candidate in candidates:
        if not candidate.is_dir():
            continue
        folders = {path.name for path in candidate.iterdir() if path.is_dir()}
        if CLASS_FOLDERS.issubset(folders):
            return candidate

    raise FileNotFoundError(
        f"Could not find all 29 class folders under {root}."
    )


def find_test_root(root):
    root = Path(root)
    candidates = [
        root / "asl_alphabet_test" / "asl_alphabet_test",
        root / "asl_alphabet_test",
        root
    ]

    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*_test.*")):
            return candidate
    return None


def normalize_class_name(name):
    special_names = {
        "del": "DELETE",
        "nothing": "NOTHING",
        "space": "SPACE"
    }
    return special_names.get(name.lower(), name.upper())


class ASLImageDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image = image_to_pil(image)
        return self.transform(image), label


def collect_training_samples(class_root):
    class_folders = sorted(
        path for path in class_root.iterdir()
        if path.is_dir() and path.name in CLASS_FOLDERS
    )
    class_names = [normalize_class_name(path.name) for path in class_folders]
    samples = []

    for label, class_folder in enumerate(class_folders):
        images = sorted(
            path for path in class_folder.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not images:
            raise ValueError(f"No images found in {class_folder}.")
        samples.extend((str(path), label) for path in images)

    counts = [sum(label == index for _, label in samples) for index in range(len(class_names))]
    if len(class_names) != 29:
        raise ValueError(f"Expected 29 classes, found {len(class_names)}.")
    if len(set(counts)) != 1:
        raise ValueError(f"Expected balanced classes, found sample counts {counts}.")

    return samples, class_names


def split_samples(samples, class_names, validation_fraction, seed):
    grouped = [[] for _ in class_names]
    for sample in samples:
        grouped[sample[1]].append(sample)

    rng = random.Random(seed)
    train_samples = []
    validation_samples = []
    for group in grouped:
        rng.shuffle(group)
        validation_count = max(1, round(len(group) * validation_fraction))
        validation_samples.extend(group[:validation_count])
        train_samples.extend(group[validation_count:])

    rng.shuffle(train_samples)
    rng.shuffle(validation_samples)
    return train_samples, validation_samples


def collect_test_samples(test_root, class_names):
    if test_root is None:
        return []

    labels = {name.lower(): index for index, name in enumerate(class_names)}
    samples = []
    # Sort the test images to ensure consistent ordering across runs
    for image_path in sorted(test_root.glob("*_test.*")):
        class_name = image_path.stem.removesuffix("_test").lower()
        if class_name in labels:
            samples.append((str(image_path), labels[class_name]))
    return samples


def evaluate(model, loader, device, class_count):
    model.eval()
    loss_function = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0
    correct_by_class = torch.zeros(class_count, dtype=torch.long)
    count_by_class = torch.zeros(class_count, dtype=torch.long)
    confusion_matrix = torch.zeros(
        (class_count, class_count),
        dtype=torch.long
    )

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda"
            ):
                logits = model(images)
                loss = loss_function(logits, labels)

            predictions = logits.argmax(dim=1)
            total_loss += loss.item() * labels.size(0)
            total_correct += (predictions == labels).sum().item()
            total += labels.size(0)
            for label, prediction in zip(labels.cpu(), predictions.cpu()):
                count_by_class[label] += 1
                correct_by_class[label] += int(label == prediction)
            confusion_matrix += torch.bincount(
                labels.cpu() * class_count + predictions.cpu(),
                minlength=class_count * class_count
            ).reshape(class_count, class_count)

    return {
        "loss": total_loss / total,
        "accuracy": total_correct / total,
        "correct_by_class": correct_by_class,
        "count_by_class": count_by_class,
        "confusion_matrix": confusion_matrix
    }


def classification_metrics(confusion_matrix):
    matrix = confusion_matrix.cpu().numpy().astype(np.float64)
    true_positives = np.diag(matrix)
    actual_counts = matrix.sum(axis=1)
    predicted_counts = matrix.sum(axis=0)
    precision = np.divide(
        true_positives,
        predicted_counts,
        out=np.zeros_like(true_positives),
        where=predicted_counts != 0
    )
    recall = np.divide(
        true_positives,
        actual_counts,
        out=np.zeros_like(true_positives),
        where=actual_counts != 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": actual_counts,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean())
    }


def save_training_metrics(history, output_path):
    csv_path = output_path.with_name(f"{output_path.stem}_training_metrics.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(
            metrics_file,
            fieldnames=(
                "epoch",
                "train_loss",
                "train_accuracy",
                "validation_loss",
                "validation_accuracy"
            )
        )
        writer.writeheader()
        writer.writerows(history)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    epochs = [metrics["epoch"] for metrics in history]
    axes[0].plot(epochs, [metrics["train_loss"] for metrics in history],
                 marker="o", label="Training")
    axes[0].plot(epochs, [metrics["validation_loss"] for metrics in history],
                 marker="o", label="Validation")
    axes[0].set(title="Loss by epoch", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [metrics["train_accuracy"] for metrics in history],
                 marker="o", label="Training")
    axes[1].plot(
        epochs,
        [metrics["validation_accuracy"] for metrics in history],
        marker="o",
        label="Validation"
    )
    axes[1].set(
        title="Accuracy by epoch",
        xlabel="Epoch",
        ylabel="Accuracy",
        ylim=(0, 1)
    )
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    figure.tight_layout()
    plot_path = output_path.with_name(
        f"{output_path.stem}_training_curves.png"
    )
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)
    return csv_path, plot_path


def save_test_metrics(metrics, class_names, output_path, name):
    matrix = metrics["confusion_matrix"].cpu().numpy()
    figure, axis = plt.subplots(figsize=(10, 9))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Image count")
    axis.set(
        title=f"{name} confusion matrix",
        xlabel="Predicted class",
        ylabel="True class"
    )
    axis.set_xticks(range(len(class_names)), class_names, rotation=90)
    axis.set_yticks(range(len(class_names)), class_names)
    figure.tight_layout()
    confusion_path = output_path.with_name(
        f"{output_path.stem}_{name.lower().replace(' ', '_')}_confusion_matrix.png"
    )
    figure.savefig(confusion_path, dpi=150)
    plt.close(figure)

    scores = classification_metrics(metrics["confusion_matrix"])
    positions = np.arange(len(class_names))
    width = 0.25
    figure, axis = plt.subplots(figsize=(14, 6))
    for offset, metric_name in enumerate(("precision", "recall", "f1")):
        axis.bar(
            positions + (offset - 1) * width,
            scores[metric_name],
            width,
            label=metric_name.capitalize()
        )
    axis.set(
        title=f"{name} per-class metrics",
        xlabel="Class",
        ylabel="Score",
        ylim=(0, 1.05)
    )
    axis.set_xticks(positions, class_names, rotation=45, ha="right")
    axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    scores_path = output_path.with_name(
        f"{output_path.stem}_{name.lower().replace(' ', '_')}_class_metrics.png"
    )
    figure.savefig(scores_path, dpi=150)
    plt.close(figure)
    print(f"Saved {name} confusion matrix: {confusion_path}")
    print(f"Saved {name} class metrics: {scores_path}")
    return scores


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    class_root = find_class_root(args.data_dir)
    samples, class_names = collect_training_samples(class_root)
    train_samples, validation_samples = split_samples(
        samples,
        class_names,
        args.validation_fraction,
        args.seed
    )

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=10,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1),
            fill=0
        ),
        *build_preprocess(MEAN, STD).transforms
    ])
    validation_transform = build_preprocess(MEAN, STD)

    train_loader = DataLoader(
        ASLImageDataset(train_samples, train_transform),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0
    )
    validation_loader = DataLoader(
        ASLImageDataset(validation_samples, validation_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0
    )

    model, _, device, _ = load_resnet_model()
    model.fc = nn.Linear(model.fc.in_features, len(class_names)).to(device)
    #backbone parameters have a lower learning rate than the head parameters
    optimizer = torch.optim.AdamW([
        {"params": model.layer1.parameters(), "lr": args.backbone_lr},
        {"params": model.layer2.parameters(), "lr": args.backbone_lr},
        {"params": model.layer3.parameters(), "lr": args.backbone_lr},
        {"params": model.layer4.parameters(), "lr": args.backbone_lr},
        {"params": model.fc.parameters(), "lr": args.head_lr}
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )
    loss_function = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda"
    )
    best_accuracy = -1.0
    history = []
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"Dataset: {len(samples)} images, {len(class_names)} classes; "
        f"{len(train_samples)} train, {len(validation_samples)} validation"
    )
    print(f"Classes: {class_names}")
    print(f"Device: {device}; checkpoint: {output_path}")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda"
            ):
                logits = model(images)
                loss = loss_function(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            predictions = logits.argmax(dim=1)
            total_loss += loss.item() * labels.size(0)
            total_correct += (predictions == labels).sum().item()
            total += labels.size(0)

        validation_metrics = evaluate(
            model,
            validation_loader,
            device,
            len(class_names)
        )
        scheduler.step()
        train_loss = total_loss / total
        train_accuracy = total_correct / total
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"]
        })
        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"train_loss={train_loss:.4f}, "
            f"train_acc={train_accuracy:.4%}, "
            f"val_loss={validation_metrics['loss']:.4f}, "
            f"val_acc={validation_metrics['accuracy']:.4%}"
        )

        if validation_metrics["accuracy"] > best_accuracy:
            best_accuracy = validation_metrics["accuracy"]
            checkpoint = {
                "architecture": "resnet18",
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "class_names": class_names,
                "input_size": 224,
                "mean": MEAN,
                "std": STD,
                "validation_accuracy": best_accuracy,
                "dataset": "ASL Alphabet"
            }
            with tempfile.NamedTemporaryFile(
                dir=output_path.parent,
                suffix=".tmp",
                delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
            try:
                torch.save(checkpoint, temporary_path)
                os.replace(temporary_path, output_path)
            finally:
                temporary_path.unlink(missing_ok=True)

    print(f"Best validation accuracy: {best_accuracy:.4%}")
    print(f"Saved checkpoint: {output_path}")
    history_csv, history_plot = save_training_metrics(history, output_path)
    print(f"Saved training metrics: {history_csv}")
    print(f"Saved training curves: {history_plot}")

    test_root = find_test_root(args.data_dir)
    test_samples = collect_test_samples(test_root, class_names)
    if test_samples:
        test_loader = DataLoader(
            ASLImageDataset(test_samples, validation_transform),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available()
        )
        checkpoint = torch.load(output_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_metrics = evaluate(model, test_loader, device, len(class_names))
        print(
            f"Separate Kaggle test set: "
            f"{int(test_metrics['accuracy'] * len(test_samples))}/"
            f"{len(test_samples)} correct ({test_metrics['accuracy']:.4%}), "
            f"loss={test_metrics['loss']:.4f}"
        )
        test_scores = save_test_metrics(
            test_metrics, class_names, output_path, "test"
        )
        print(
            "Test macro averages: "
            f"precision={test_scores['macro_precision']:.4%}, "
            f"recall={test_scores['macro_recall']:.4%}, "
            f"F1={test_scores['macro_f1']:.4%}"
        )

    # validate the model on a mirrored version of the test set to check for robustness to horizontal flips
      
        mirrored_test_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=1.0),
            *validation_transform.transforms
        ])
        mirrored_test_loader = DataLoader(
            ASLImageDataset(test_samples, mirrored_test_transform),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=torch.cuda.is_available()
        )
        mirrored_metrics = evaluate(
            model, mirrored_test_loader, device, len(class_names)
        )
        print(
            f"Mirrored test set: "
            f"{int(mirrored_metrics['accuracy'] * len(test_samples))}/"
            f"{len(test_samples)} correct "
            f"({mirrored_metrics['accuracy']:.4%}), "
            f"loss={mirrored_metrics['loss']:.4f}"
        )
        mirrored_scores = save_test_metrics(
            mirrored_metrics, class_names, output_path, "mirrored_test"
        )
        print(
            "Mirrored test macro averages: "
            f"precision={mirrored_scores['macro_precision']:.4%}, "
            f"recall={mirrored_scores['macro_recall']:.4%}, "
            f"F1={mirrored_scores['macro_f1']:.4%}"
        )
        for index, class_name in enumerate(class_names):
            count = test_metrics["count_by_class"][index].item()
            if count:
                correct = test_metrics["correct_by_class"][index].item()
                print(f"  {class_name}: {correct}/{count}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output", type=Path, default=Path(MODEL_PATH))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.workers < 0:
        parser.error("--workers cannot be negative.")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1.")
    return args


if __name__ == "__main__":
    train(parse_args())
