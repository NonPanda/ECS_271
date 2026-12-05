import argparse
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ResNet_model import load_resnet_model
from asl_alphabet_model import MODEL_PATH, build_preprocess, image_to_pil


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

    return {
        "loss": total_loss / total,
        "accuracy": total_correct / total,
        "correct_by_class": correct_by_class,
        "count_by_class": count_by_class
    }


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
        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"train_loss={total_loss / total:.4f}, "
            f"train_acc={total_correct / total:.4%}, "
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
            f"{len(test_samples)} correct ({test_metrics['accuracy']:.4%})"
        )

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
            f"{len(test_samples)} correct ({mirrored_metrics['accuracy']:.4%})"
        )
        for index, class_name in enumerate(class_names):
            count = test_metrics["count_by_class"][index].item()
            if count:
                correct = test_metrics["correct_by_class"][index].item()
                print(f"  {class_name}: {correct}/{count}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune an ASL image classifier on the ASL Alphabet dataset."
    )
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
