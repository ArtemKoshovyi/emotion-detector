from __future__ import annotations

from collections import Counter
from pathlib import Path
import copy
import json
import random

import numpy as np
from PIL import Image, ImageFile

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight

from tqdm import tqdm


ImageFile.LOAD_TRUNCATED_IMAGES = True

# =========================
# Configuration
# =========================
TRAIN_DIR = "kaggle7/train"
TEST_DIR = "kaggle7/test"

MODEL_PATH = "emotion_model_best.pth"
LAST_MODEL_PATH = "emotion_model_last.pth"
REPORT_DIR = "training_reports"

IMAGE_SIZE = 64
BATCH_SIZE = 128
EPOCHS = 45
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.15
RANDOM_SEED = 42
NUM_WORKERS = 2
LABEL_SMOOTHING = 0.05
EARLY_STOPPING_PATIENCE = 8
DROPOUT = 0.35
USE_WEIGHTED_SAMPLER = True
GRAD_CLIP = 1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()


# =========================
# Utils
# =========================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_image_as_grayscale(path: str) -> Image.Image:
    return Image.open(path).convert("L")


class SafeImageFolder(datasets.ImageFolder):
    def __getitem__(self, index):
        path, target = self.samples[index]
        image = load_image_as_grayscale(path)

        if self.transform is not None:
            image = self.transform(image)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return image, target


class AddGaussianNoise(nn.Module):
    def __init__(self, std: float = 0.02):
        super().__init__()
        self.std = std

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return tensor
        noise = torch.randn_like(tensor) * self.std
        return torch.clamp(tensor + noise, 0.0, 1.0)


def build_transforms(image_size: int):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.06, 0.06),
            scale=(0.95, 1.05),
            shear=4,
        ),
        transforms.ToTensor(),
        AddGaussianNoise(std=0.02),
        transforms.Normalize(mean=[0.5], std=[0.5]),
        transforms.RandomErasing(
            p=0.15,
            scale=(0.02, 0.08),
            ratio=(0.5, 1.8),
            value="random"
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    return train_transform, eval_transform


# =========================
# Model
# =========================
class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EmotionCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32, dropout=0.10),   # 64 -> 32
            ConvBlock(32, 64, dropout=0.12),  # 32 -> 16
            ConvBlock(64, 128, dropout=0.15), # 16 -> 8
            ConvBlock(128, 256, dropout=0.18) # 8 -> 4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


# =========================
# Training helpers
# =========================
def get_class_distribution(dataset: datasets.ImageFolder, indices: list[int]) -> Counter:
    labels = [dataset.samples[i][1] for i in indices]
    return Counter(labels)


def print_split_info(dataset: datasets.ImageFolder, indices: list[int], title: str) -> None:
    counts = get_class_distribution(dataset, indices)
    print(f"\n{title}: {len(indices)} images")
    for class_id, count in sorted(counts.items()):
        print(f"  {dataset.classes[class_id]}: {count}")


def build_weighted_sampler(dataset: datasets.ImageFolder, train_indices: list[int]) -> WeightedRandomSampler:
    train_labels = [dataset.samples[i][1] for i in train_indices]
    counts = Counter(train_labels)

    sample_weights = []
    for idx in train_indices:
        label = dataset.samples[idx][1]
        sample_weights.append(1.0 / counts[label])

    sample_weights_tensor = torch.tensor(sample_weights, dtype=torch.double)
    return WeightedRandomSampler(
        weights=sample_weights_tensor,
        num_samples=len(sample_weights_tensor),
        replacement=True
    )


def save_checkpoint(
    path: str,
    model: nn.Module,
    class_names: list[str],
    image_size: int,
    best_score: float
) -> None:
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "image_size": image_size,
        "best_macro_f1": best_score,
    }, path)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module
):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=USE_AMP):
                logits = model(images)
                loss = criterion(logits, labels)

            preds = torch.argmax(logits, dim=1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (preds == labels).sum().item()
            total_samples += batch_size

            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    return avg_loss, avg_acc, macro_f1, all_labels, all_preds


def save_reports(report_dir: Path, class_names: list[str], labels: list[int], preds: list[int]) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)

    report = classification_report(
        labels,
        preds,
        target_names=class_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )

    with open(report_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    cm = confusion_matrix(labels, preds)
    np.save(report_dir / "confusion_matrix.npy", cm)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
):
    model.train()

    running_loss = 0.0
    running_correct = 0
    running_total = 0

    progress = tqdm(loader, leave=False)

    for images, labels in progress:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

        preds = torch.argmax(logits, dim=1)
        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        running_correct += (preds == labels).sum().item()
        running_total += batch_size

        progress.set_postfix(
            loss=f"{running_loss / max(running_total, 1):.4f}",
            acc=f"{running_correct / max(running_total, 1):.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

    train_loss = running_loss / max(running_total, 1)
    train_acc = running_correct / max(running_total, 1)

    return train_loss, train_acc


# =========================
# Main
# =========================
def main() -> None:
    set_seed(RANDOM_SEED)

    train_dir = Path(TRAIN_DIR)
    test_dir = Path(TEST_DIR)
    report_dir = Path(REPORT_DIR)

    if not train_dir.exists():
        raise FileNotFoundError(f"Train folder not found: {train_dir.resolve()}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Test folder not found: {test_dir.resolve()}")

    print(f"Using device: {DEVICE}")

    train_transform, eval_transform = build_transforms(IMAGE_SIZE)

    raw_train_dataset = SafeImageFolder(TRAIN_DIR)
    class_names = [name.lower() for name in raw_train_dataset.classes]
    num_classes = len(class_names)

    print(f"Classes: {class_names}")
    print(f"Total train images: {len(raw_train_dataset)}")

    all_indices = list(range(len(raw_train_dataset)))
    all_labels = [raw_train_dataset.samples[i][1] for i in all_indices]

    train_indices, val_indices = train_test_split(
        all_indices,
        test_size=VAL_SPLIT,
        random_state=RANDOM_SEED,
        stratify=all_labels,
    )

    print_split_info(raw_train_dataset, train_indices, "Train split")
    print_split_info(raw_train_dataset, val_indices, "Validation split")

    train_dataset_full = SafeImageFolder(TRAIN_DIR, transform=train_transform)
    val_dataset_full = SafeImageFolder(TRAIN_DIR, transform=eval_transform)
    test_dataset = SafeImageFolder(TEST_DIR, transform=eval_transform)

    train_dataset = Subset(train_dataset_full, train_indices)
    val_dataset = Subset(val_dataset_full, val_indices)

    train_labels = [raw_train_dataset.samples[i][1] for i in train_indices]

    class_weights_np = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_labels),
        y=train_labels,
    )
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=DEVICE)

    if USE_WEIGHTED_SAMPLER:
        sampler = build_weighted_sampler(raw_train_dataset, train_indices)
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = EmotionCNN(num_classes=num_classes, dropout=DROPOUT).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    best_macro_f1 = -1.0
    best_state = None
    epochs_without_improvement = 0

    print("\nStart training...\n")

    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
        )

        val_loss, val_acc, val_macro_f1, _, _ = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
        )

        scheduler.step()

        print(
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_macro_f1:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        save_checkpoint(
            LAST_MODEL_PATH,
            model,
            class_names,
            IMAGE_SIZE,
            best_macro_f1
        )

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0

            save_checkpoint(
                MODEL_PATH,
                model,
                class_names,
                IMAGE_SIZE,
                best_macro_f1
            )
            print(f"saved best model -> {MODEL_PATH}")
        else:
            epochs_without_improvement += 1
            print(f"no improvement for {epochs_without_improvement} epoch(s)")

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("early stopping triggered")
            break

        print("-" * 80)

    if best_state is None:
        raise RuntimeError("Training finished without saving a best model.")

    print("\nLoading best model...")
    model.load_state_dict(best_state)

    val_loss, val_acc, val_macro_f1, val_labels, val_preds = evaluate(model, val_loader, criterion)
    test_loss, test_acc, test_macro_f1, test_labels, test_preds = evaluate(model, test_loader, criterion)

    print("\nFinal results:")
    print(f"val_loss      = {val_loss:.4f}")
    print(f"val_acc       = {val_acc:.4f}")
    print(f"val_macro_f1  = {val_macro_f1:.4f}")
    print(f"test_loss     = {test_loss:.4f}")
    print(f"test_acc      = {test_acc:.4f}")
    print(f"test_macro_f1 = {test_macro_f1:.4f}")

    print("\nSaving reports...")
    save_reports(report_dir / "val", class_names, val_labels, val_preds)
    save_reports(report_dir / "test", class_names, test_labels, test_preds)
    print(f"Reports saved to: {report_dir.resolve()}")


if __name__ == "__main__":
    main()