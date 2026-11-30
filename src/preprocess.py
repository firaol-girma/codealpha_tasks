"""Data loading, preprocessing, and DataLoader creation for MNIST and EMNIST."""

from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src import config


class TransposeTensorTransform:
    """Transpose spatial dimensions of a (C, H, W) tensor to correct EMNIST orientation."""

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        """Swap height and width dimensions of the input tensor."""
        return tensor.transpose(-2, -1)


class OffsetTargetTransform:
    """Shift integer class labels by a fixed offset (e.g., 1..26 -> 0..25 for EMNIST)."""

    def __init__(self, offset: int) -> None:
        self.offset = offset

    def __call__(self, target: int) -> int:
        """Return zero-indexed target label."""
        return int(target) - self.offset


def get_transform(
    dataset_name: str | None = None,
    for_inference: bool = False,
) -> transforms.Compose:
    """Build the image preprocessing pipeline for training, evaluation, or inference.

    Args:
        dataset_name: Dataset identifier ("mnist" or "emnist"). Defaults to ``config.DATASET_NAME``.
        for_inference: When True, enforces grayscale conversion and resizing to 28x28
            for arbitrary external images without applying EMNIST dataset transposition.

    Returns:
        Composed torchvision transform yielding normalized ``(1, 28, 28)`` tensors.
    """
    ds_cfg = config.get_dataset_config(dataset_name)
    steps: list[object] = []

    if for_inference:
        steps.extend([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
        ])

    steps.append(transforms.ToTensor())

    if ds_cfg["fix_orientation"] and not for_inference:
        steps.append(TransposeTensorTransform())

    steps.append(transforms.Normalize(ds_cfg["mean"], ds_cfg["std"]))
    return transforms.Compose(steps)


def _load_torchvision_dataset(
    dataset_name: str,
    train: bool,
    transform: transforms.Compose,
) -> datasets.VisionDataset:
    """Download (if needed) and instantiate the configured torchvision dataset."""
    ds_cfg = config.get_dataset_config(dataset_name)
    target_transform = (
        OffsetTargetTransform(ds_cfg["label_offset"])
        if ds_cfg["label_offset"]
        else None
    )

    if ds_cfg["name"] == "mnist":
        return datasets.MNIST(
            root=config.DATA_DIR,
            train=train,
            download=True,
            transform=transform,
            target_transform=target_transform,
        )

    return datasets.EMNIST(
        root=config.DATA_DIR,
        split=ds_cfg["emnist_split"],
        train=train,
        download=True,
        transform=transform,
        target_transform=target_transform,
    )


def get_dataloaders(
    dataset_name: str | None = None,
    batch_size: int | None = None,
    val_split: float | None = None,
    seed: int | None = None,
    num_workers: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders for MNIST or EMNIST.

    Args:
        dataset_name: Dataset identifier ("mnist" or "emnist"). Defaults to ``config.DATASET_NAME``.
        batch_size: Mini-batch size. Defaults to ``config.BATCH_SIZE``.
        val_split: Fraction of training data reserved for validation. Defaults to ``config.VAL_SPLIT``.
        seed: Random seed for reproducible train/validation splitting. Defaults to ``config.RANDOM_SEED``.
        num_workers: Number of DataLoader worker processes. Defaults to ``config.NUM_WORKERS``.

    Returns:
        Tuple of ``(train_loader, val_loader, test_loader)``.
    """
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds_cfg = config.get_dataset_config(dataset_name)
    bs = batch_size if batch_size is not None else config.BATCH_SIZE
    split_ratio = val_split if val_split is not None else config.VAL_SPLIT
    rng_seed = seed if seed is not None else config.RANDOM_SEED
    workers = num_workers if num_workers is not None else config.NUM_WORKERS

    if not 0.0 < split_ratio < 1.0:
        raise ValueError(f"val_split must be between 0 and 1, got {split_ratio}.")

    transform = get_transform(ds_cfg["name"], for_inference=False)
    full_train = _load_torchvision_dataset(ds_cfg["name"], train=True, transform=transform)
    test_dataset = _load_torchvision_dataset(ds_cfg["name"], train=False, transform=transform)

    val_size = int(len(full_train) * split_ratio)
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(rng_seed)
    train_dataset, val_dataset = random_split(full_train, [train_size, val_size], generator=generator)

    pin_memory = config.DEVICE.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def preprocess_single_image(
    image_path: str | Path,
    dataset_name: str | None = None,
) -> torch.Tensor:
    """Load and preprocess a single handwritten character image for inference.

    Note:
        MNIST/EMNIST models expect light strokes on a dark background.

    Args:
        image_path: Path to the image file on disk.
        dataset_name: Dataset profile used for normalization. Defaults to ``config.DATASET_NAME``.

    Returns:
        Preprocessed tensor of shape ``(1, 1, 28, 28)``.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    transform = get_transform(dataset_name=dataset_name, for_inference=True)
    with Image.open(path) as img:
        grayscale = img.convert("L")
        tensor = transform(grayscale)
    return tensor.unsqueeze(0)
