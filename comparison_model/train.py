"""Train quick CNN and linear-SVM baselines on the existing hospital manifests."""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from medifed.config import (
    CLASS_NAMES,
    HOSPITAL_RAW_DIRS,
    NUM_CLASSES,
    PROCESSED_DIR,
    SEED,
)
from medifed.data import make_loader, read_manifest
from medifed.inference import list_variants, load_variant
from medifed.model import get_device, set_seed

BASELINE_DIR = Path(__file__).resolve().parent
IMAGE_SIZE = 64
SVM_IMAGE_SIZE = 32


class ManifestImageDataset(Dataset):
    """Load pooled hospital-manifest images as small grayscale tensors."""

    def __init__(self, rows: list[dict], image_size: int = IMAGE_SIZE) -> None:
        self.rows = rows
        self.transform = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        image_path = HOSPITAL_RAW_DIRS[row["hospital_id"]] / Path(row["relative_path"])
        with Image.open(image_path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, row["class_index"]


class TinyCNN(nn.Module):
    """A small from-scratch image classifier designed for fast baseline runs."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(32, NUM_CLASSES)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def load_manifest_rows() -> tuple[list[dict], list[dict]]:
    """Read the three existing manifests and combine their train/validation rows."""
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for hospital_id in sorted(HOSPITAL_RAW_DIRS):
        manifest_path = PROCESSED_DIR / f"hospital{hospital_id}_manifest.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}. Run scripts/prepare_data.py first."
            )
        for row in read_manifest(manifest_path):
            row["hospital_id"] = hospital_id
            if row["split"] == "train":
                train_rows.append(row)
            elif row["split"] == "val":
                val_rows.append(row)
    if not train_rows or not val_rows:
        raise ValueError("The manifests must contain both training and validation rows.")
    return train_rows, val_rows


def limit_per_class(rows: list[dict], limit: int, seed: int) -> list[dict]:
    """Keep a deterministic, stratified subset to bound training time."""
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["class_index"]].append(row)

    rng = random.Random(seed)
    selected = []
    for class_index in sorted(grouped):
        class_rows = grouped[class_index]
        if len(class_rows) > limit:
            class_rows = rng.sample(class_rows, limit)
        selected.extend(class_rows)
    return selected


def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int]]:
    model.eval()
    truth: list[int] = []
    predictions: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            truth.extend(labels.tolist())
    return truth, predictions


def get_metrics(truth: list[int], predictions: list[int]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth,
        predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(truth, predictions),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "confusion_matrix": confusion_matrix(
            truth, predictions, labels=list(range(NUM_CLASSES))
        ).tolist(),
    }


def extract_svm_features(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Convert images to small flattened grayscale vectors for the linear SVM."""
    dataset = ManifestImageDataset(rows, image_size=SVM_IMAGE_SIZE)
    features = []
    labels = []
    for image, label in DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0):
        features.append(image.flatten(start_dim=1).numpy())
        labels.append(label.numpy())
    return np.concatenate(features), np.concatenate(labels)


def train_cnn(
    train_rows: list[dict],
    val_rows: list[dict],
    epochs: int,
    batch_size: int,
    device: torch.device,
    output_dir: Path,
) -> dict:
    set_seed(SEED)
    train_loader = DataLoader(
        ManifestImageDataset(train_rows),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ManifestImageDataset(val_rows),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    model = TinyCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        samples = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * images.size(0)
            samples += images.size(0)
        print(f"CNN epoch {epoch}/{epochs}: train loss {epoch_loss / samples:.4f}")

    training_seconds = time.perf_counter() - started
    truth, predictions = collect_predictions(model, val_loader, device)
    torch.save(model.cpu().state_dict(), output_dir / "tiny_cnn.pt")
    return {
        "model": "Tiny CNN",
        "training_seconds": training_seconds,
        **get_metrics(truth, predictions),
    }


def train_svm(
    train_rows: list[dict],
    val_rows: list[dict],
    output_dir: Path,
) -> dict:
    train_features, train_labels = extract_svm_features(train_rows)
    val_features, val_labels = extract_svm_features(val_rows)
    model = make_pipeline(
        StandardScaler(),
        LinearSVC(random_state=SEED, C=0.1, max_iter=5000, tol=1e-3, dual="auto"),
    )
    started = time.perf_counter()
    model.fit(train_features, train_labels)
    training_seconds = time.perf_counter() - started
    predictions = model.predict(val_features).tolist()
    joblib.dump(model, output_dir / "linear_svm.joblib")
    return {
        "model": "Linear SVM",
        "training_seconds": training_seconds,
        **get_metrics(val_labels.tolist(), predictions),
    }


def evaluate_app_variant(variant: str, device: torch.device) -> dict:
    """Evaluate an existing app checkpoint on the same validation manifests."""
    available = list_variants()
    if variant not in available:
        raise ValueError(
            f"App variant '{variant}' is unavailable. Available variants: "
            f"{', '.join(available) or 'none'}"
        )

    hospital_ids = sorted(HOSPITAL_RAW_DIRS)
    if variant.startswith(("fedbn_hospital", "local_hospital")):
        hospital_ids = [int(variant.rsplit("hospital", 1)[1])]

    model = load_variant(variant, device=device)
    truth: list[int] = []
    predictions: list[int] = []
    for hospital_id in hospital_ids:
        loader = make_loader(hospital_id, "val", batch_size=16, shuffle=False)
        batch_truth, batch_predictions = collect_predictions(model, loader, device)
        truth.extend(batch_truth)
        predictions.extend(batch_predictions)
    return {
        "model": f"App: {variant}",
        "training_seconds": "",
        **get_metrics(truth, predictions),
    }


def save_results(rows: list[dict], output_dir: Path) -> None:
    summary_path = output_dir / "comparison_metrics.csv"
    fields = [
        "model",
        "training_seconds",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in rows)

    confusion_path = output_dir / "confusion_matrices.csv"
    with confusion_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "true_class", *CLASS_NAMES])
        for row in rows:
            for class_index, values in enumerate(row["confusion_matrix"]):
                writer.writerow([row["model"], CLASS_NAMES[class_index], *values])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-per-class", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--app-variant",
        help="Optionally evaluate an existing app checkpoint (for example fedavg_global).",
    )
    parser.add_argument("--output-dir", type=Path, default=BASELINE_DIR / "output")
    args = parser.parse_args()
    if args.max_per_class < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error("--max-per-class, --epochs, and --batch-size must be positive")

    train_rows, val_rows = load_manifest_rows()
    train_rows = limit_per_class(train_rows, args.max_per_class, SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(
        f"Device: {device}; training images: {len(train_rows)} "
        f"(max {args.max_per_class}/class); validation images: {len(val_rows)}"
    )

    results = [
        train_cnn(train_rows, val_rows, args.epochs, args.batch_size, device, args.output_dir),
        train_svm(train_rows, val_rows, args.output_dir),
    ]
    if args.app_variant:
        results.append(evaluate_app_variant(args.app_variant, device))
    save_results(results, args.output_dir)

    print("\nComparison on the existing validation split:")
    print(f"{'Model':<25} {'Accuracy':>10} {'Macro F1':>10} {'Train sec':>12}")
    for row in results:
        seconds = row["training_seconds"]
        seconds_text = f"{seconds:.1f}" if isinstance(seconds, (int, float)) else "n/a"
        print(
            f"{row['model']:<25} {row['accuracy']:>10.4f} "
            f"{row['macro_f1']:>10.4f} {seconds_text:>12}"
        )
    print(f"\nMetrics saved to: {args.output_dir / 'comparison_metrics.csv'}")


if __name__ == "__main__":
    main()
