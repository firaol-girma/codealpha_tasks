"""Training and validation pipeline for Handwritten Character Recognition."""

import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import config
from src.model import HandwrittenCNN
from src.preprocess import get_dataloaders


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch over ``loader``."""
    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    avg_loss = total_loss / total if total else 0.0
    accuracy = (correct / total) * 100.0 if total else 0.0
    return avg_loss, accuracy


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Execute one training epoch and return ``(avg_loss, accuracy_percent)``."""
    return _run_epoch(model, loader, criterion, device, optimizer=optimizer)


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate the model on the validation set and return ``(avg_loss, accuracy_percent)``."""
    return _run_epoch(model, loader, criterion, device, optimizer=None)


def train(
    dataset_name: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
) -> Path:
    """Train the CNN on the configured dataset and save the best checkpoint.

    Args:
        dataset_name: Dataset identifier ("mnist" or "emnist"). Defaults to ``config.DATASET_NAME``.
        epochs: Number of training epochs. Defaults to ``config.EPOCHS``.
        batch_size: Mini-batch size. Defaults to ``config.BATCH_SIZE``.
        learning_rate: Optimizer learning rate. Defaults to ``config.LEARNING_RATE``.

    Returns:
        Path to the saved best model weights.
    """
    set_seed(config.RANDOM_SEED)
    ds_cfg = config.get_dataset_config(dataset_name)
    num_epochs = epochs if epochs is not None else config.EPOCHS
    lr = learning_rate if learning_rate is not None else config.LEARNING_RATE
    device = config.DEVICE

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = config.MODELS_DIR / ds_cfg["model_filename"]

    train_loader, val_loader, _ = get_dataloaders(
        dataset_name=ds_cfg["name"],
        batch_size=batch_size,
    )

    model = HandwrittenCNN(num_classes=ds_cfg["num_classes"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(
        f"Training on dataset='{ds_cfg['name']}' | classes={ds_cfg['num_classes']} "
        f"| device={device} | epochs={num_epochs}"
    )

    best_val_acc = -1.0
    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        saved_marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
            saved_marker = " [saved best]"

        print(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:6.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}%{saved_marker}"
        )

    print(f"Training complete. Best Val Acc: {best_val_acc:.2f}% -> {save_path}")
    return save_path


if __name__ == "__main__":
    train()
