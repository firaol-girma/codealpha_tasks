"""Centralized configuration for Handwritten Character Recognition."""

from pathlib import Path
from typing import Any
import torch

# Project paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# Active dataset choice: "mnist" (digits 0-9) or "emnist" (letters A-Z)
DATASET_NAME: str = "mnist"

# Dataset-specific metadata so switching between MNIST and EMNIST is seamless
DATASET_CONFIGS: dict[str, dict[str, Any]] = {
    "mnist": {
        "num_classes": 10,
        "class_names": [str(i) for i in range(10)],
        "mean": (0.1307,),
        "std": (0.3081,),
        "model_filename": "cnn_mnist.pth",
        "emnist_split": None,
        "label_offset": 0,
        "fix_orientation": False,
    },
    "emnist": {
        "num_classes": 26,
        "class_names": [chr(ord("A") + i) for i in range(26)],
        "mean": (0.1722,),
        "std": (0.3309,),
        "model_filename": "cnn_emnist.pth",
        "emnist_split": "letters",
        # torchvision EMNIST letters uses 1-indexed labels (1..26); shift to 0..25
        "label_offset": 1,
        # torchvision EMNIST images are stored transposed relative to upright MNIST
        "fix_orientation": True,
    },
}

# Training hyperparameters
BATCH_SIZE: int = 64
EPOCHS: int = 10
LEARNING_RATE: float = 1e-3
VAL_SPLIT: float = 0.1
DROPOUT_RATE: float = 0.5
RANDOM_SEED: int = 42
NUM_WORKERS: int = 0

# Compute device
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dataset_config(dataset_name: str | None = None) -> dict[str, Any]:
    """Return configuration dictionary for the requested or active dataset.

    Args:
        dataset_name: Either "mnist" or "emnist". Uses ``DATASET_NAME`` if None.

    Returns:
        Dictionary containing class count, class labels, normalization stats,
        model checkpoint filename, and dataset-specific preprocessing flags.

    Raises:
        ValueError: If ``dataset_name`` is not supported.
    """
    name = (dataset_name or DATASET_NAME).lower()
    if name not in DATASET_CONFIGS:
        supported = ", ".join(sorted(DATASET_CONFIGS))
        raise ValueError(f"Unsupported dataset '{name}'. Choose from: {supported}.")
    return {"name": name, **DATASET_CONFIGS[name]}


_ACTIVE_CONFIG = get_dataset_config()
NUM_CLASSES: int = _ACTIVE_CONFIG["num_classes"]
CLASS_NAMES: list[str] = _ACTIVE_CONFIG["class_names"]
MODEL_PATH: Path = MODELS_DIR / _ACTIVE_CONFIG["model_filename"]
