"""Evaluation, visualization, and single-image inference for Handwritten Character Recognition."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader

from src import config
from src.model import HandwrittenCNN
from src.preprocess import get_dataloaders, preprocess_single_image


def load_trained_model(
    model_path: str | Path | None = None,
    dataset_name: str | None = None,
    device: torch.device | None = None,
) -> HandwrittenCNN:
    """Instantiate ``HandwrittenCNN`` and load saved checkpoint weights.

    Args:
        model_path: Path to ``.pth`` weights file. Defaults to the active dataset's checkpoint path.
        dataset_name: Dataset identifier ("mnist" or "emnist"). Defaults to ``config.DATASET_NAME``.
        device: Target compute device. Defaults to ``config.DEVICE``.

    Returns:
        Model loaded in evaluation mode on ``device``.
    """
    ds_cfg = config.get_dataset_config(dataset_name)
    target_device = device or config.DEVICE
    checkpoint_path = Path(model_path) if model_path is not None else config.MODELS_DIR / ds_cfg["model_filename"]

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found at '{checkpoint_path}'. Run 'python -m src.train' first."
        )

    model = HandwrittenCNN(num_classes=ds_cfg["num_classes"]).to(target_device)
    state_dict = torch.load(checkpoint_path, map_location=target_device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def evaluate_test_set(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    max_samples: int = 16,
) -> tuple[float, float, np.ndarray, np.ndarray, list[torch.Tensor], list[int], list[int]]:
    """Evaluate ``model`` across ``test_loader`` and collect predictions for visualization.

    Returns:
        Tuple of ``(avg_loss, accuracy_percent, y_true, y_pred, sample_images, sample_true, sample_pred)``.
    """
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    sample_images: list[torch.Tensor] = []
    sample_true: list[int] = []
    sample_pred: list[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images_dev = images.to(device)
            labels_dev = labels.to(device)
            logits = model(images_dev)
            loss = criterion(logits, labels_dev)
            preds = logits.argmax(dim=1).cpu()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_true.append(labels.numpy())
            all_pred.append(preds.numpy())

            if len(sample_images) < max_samples:
                remaining = max_samples - len(sample_images)
                for idx in range(min(remaining, images.size(0))):
                    sample_images.append(images[idx].cpu())
                    sample_true.append(int(labels[idx].item()))
                    sample_pred.append(int(preds[idx].item()))

    avg_loss = total_loss / total_samples if total_samples else 0.0
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    accuracy = float((y_true == y_pred).mean() * 100.0)
    return avg_loss, accuracy, y_true, y_pred, sample_images, sample_true, sample_pred


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
) -> Path:
    """Compute and save a confusion matrix plot to ``output_path``."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig_size = 8 if len(class_names) <= 10 else 14
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_sample_predictions(
    images: list[torch.Tensor],
    true_labels: list[int],
    pred_labels: list[int],
    class_names: list[str],
    output_path: str | Path,
    dataset_name: str | None = None,
) -> Path:
    """Save a 4x4 grid of test samples annotated with predicted and true labels."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ds_cfg = config.get_dataset_config(dataset_name)
    mean = ds_cfg["mean"][0]
    std = ds_cfg["std"][0]

    count = min(len(images), 16)
    cols = 4
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx >= count:
            continue

        img = images[idx].squeeze(0).numpy() * std + mean
        img = np.clip(img, 0.0, 1.0)
        true_name = class_names[true_labels[idx]]
        pred_name = class_names[pred_labels[idx]]
        color = "green" if pred_labels[idx] == true_labels[idx] else "red"

        ax.imshow(img, cmap="gray")
        ax.set_title(f"Pred: {pred_name} | True: {true_name}", color=color, fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def predict_image(
    image_path: str | Path,
    model: torch.nn.Module | None = None,
    model_path: str | Path | None = None,
    dataset_name: str | None = None,
    device: torch.device | None = None,
) -> tuple[str, float, np.ndarray]:
    """Run single-image inference and return ``(predicted_label, confidence, probabilities)``.

    Args:
        image_path: Path to a handwritten character image file.
        model: Optional pre-loaded model instance. Loaded from disk if None.
        model_path: Optional path to checkpoint when ``model`` is None.
        dataset_name: Dataset identifier ("mnist" or "emnist"). Defaults to ``config.DATASET_NAME``.
        device: Target compute device. Defaults to ``config.DEVICE``.

    Returns:
        Tuple containing the predicted class label string, top confidence score in ``[0, 1]``,
        and the full class probability array.
    """
    ds_cfg = config.get_dataset_config(dataset_name)
    target_device = device or config.DEVICE
    loaded_model = model or load_trained_model(
        model_path=model_path,
        dataset_name=ds_cfg["name"],
        device=target_device,
    )
    loaded_model.eval()

    tensor = preprocess_single_image(image_path, dataset_name=ds_cfg["name"]).to(target_device)
    with torch.no_grad():
        logits = loaded_model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_label = ds_cfg["class_names"][pred_idx]
    confidence = float(probs[pred_idx])
    return pred_label, confidence, probs


def evaluate(
    dataset_name: str | None = None,
    model_path: str | Path | None = None,
) -> tuple[float, float]:
    """Run full test-set evaluation and save confusion matrix and prediction grid plots."""
    ds_cfg = config.get_dataset_config(dataset_name)
    device = config.DEVICE
    model = load_trained_model(model_path=model_path, dataset_name=ds_cfg["name"], device=device)
    _, _, test_loader = get_dataloaders(dataset_name=ds_cfg["name"])

    test_loss, accuracy, y_true, y_pred, sample_images, sample_true, sample_pred = evaluate_test_set(
        model=model,
        test_loader=test_loader,
        device=device,
    )
    cm_path = save_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        class_names=ds_cfg["class_names"],
        output_path=config.OUTPUTS_DIR / "confusion_matrix.png",
    )
    grid_path = save_sample_predictions(
        images=sample_images,
        true_labels=sample_true,
        pred_labels=sample_pred,
        class_names=ds_cfg["class_names"],
        output_path=config.OUTPUTS_DIR / "sample_predictions.png",
        dataset_name=ds_cfg["name"],
    )

    print(f"Dataset: {ds_cfg['name']} | Test Loss: {test_loss:.4f} | Test Accuracy: {accuracy:.2f}%")
    print(f"Saved confusion matrix to: {cm_path}")
    print(f"Saved sample predictions to: {grid_path}")
    return test_loss, accuracy


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CNN or run single-image inference.")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Optional path to a single character image for inference.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional dataset override ('mnist' or 'emnist').",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional path to a trained .pth checkpoint.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.image:
        label, conf, _ = predict_image(
            image_path=args.image,
            model_path=args.model_path,
            dataset_name=args.dataset,
        )
        print(f"Prediction: {label} (confidence: {conf * 100:.2f}%)")
    else:
        evaluate(dataset_name=args.dataset, model_path=args.model_path)
