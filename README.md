# Task 3: Handwritten Character Recognition (PyTorch)

**CodeAlpha Internship — Task 3**

A clean, modular Convolutional Neural Network (CNN) system built with PyTorch for handwritten character recognition on the **MNIST** digit dataset (`0–9`), with centralized configuration support to switch seamlessly to **EMNIST (`letters`)** (`A–Z`).

## Project Overview

This project implements an end-to-end deep learning pipeline for handwritten character classification:
- **Configurable Preprocessing**: Automated dataset downloading, reproducible 90/10 train/validation split, grayscale tensor conversion, normalization, and single-image inference preprocessing (`src/preprocess.py`).
- **Lightweight CNN**: A compact 2-block convolutional network (`HandwrittenCNN`) designed for fast CPU or GPU training on `28x28` grayscale images (`src/model.py`).
- **Training & Checkpointing**: Cross-entropy loss with Adam optimization, per-epoch train/validation tracking, and automatic saving of the best validation checkpoint (`src/train.py`).
- **Evaluation & Visualization**: Full test-set loss/accuracy evaluation, confusion matrix plotting, 4x4 sample prediction grids, and CLI single-image inference (`src/evaluate.py`).

## Project Structure

```text
handwritten-character-recognition/
├── data/                   # Downloaded MNIST / EMNIST datasets (git-ignored)
├── models/                 # Saved .pth checkpoints (git-ignored)
├── outputs/                # Confusion matrix & prediction grids (git-ignored)
├── src/
│   ├── __init__.py
│   ├── config.py           # Hyperparameters, paths, device detection, dataset selector
│   ├── preprocess.py       # Dataset loading, transforms, DataLoaders, single-image prep
│   ├── model.py            # Lightweight 2-block CNN (HandwrittenCNN)
│   ├── train.py            # Training & validation loop, saves best model weights
│   └── evaluate.py         # Test loss/accuracy, confusion matrix, sample grid, inference
├── requirements.txt
├── .gitignore
└── README.md
```

## CNN Architecture

`HandwrittenCNN` processes `1 x 28 x 28` grayscale tensors through two convolutional feature-extraction blocks and a two-layer fully connected classifier:

1. **Conv Block 1**: `Conv2d(1 -> 32, kernel_size=3, padding=1)` -> `ReLU` -> `MaxPool2d(2, 2)` *(output: `32 x 14 x 14`)*
2. **Conv Block 2**: `Conv2d(32 -> 64, kernel_size=3, padding=1)` -> `ReLU` -> `MaxPool2d(2, 2)` *(output: `64 x 7 x 7`)*
3. **Classifier Head**: `Flatten` (`3,136` features) -> `Linear(3136 -> 128)` -> `ReLU` -> `Dropout(0.5)` -> `Linear(128 -> num_classes)`

## Baseline MNIST Results & Observations

Trained on CPU for 10 epochs (`batch_size=64`, `lr=1e-3`, `Adam`, `val_split=0.1`, `seed=42`):
- **Best Validation Accuracy**: **99.18%** (Epoch 9, validation loss `0.0376`; Epoch 10 training accuracy `99.32%`)
- **Test Accuracy**: **99.31%** (`9,931 / 10,000` test samples correctly classified)
- **Test Loss**: **0.0239**
- **Saved Checkpoint**: `models/cnn_mnist.pth`

### Observations from `outputs/`
- **`outputs/confusion_matrix.png`**: Shows strong diagonal dominance across all 10 digit classes (`0–9`), with per-class correct predictions ranging from `888` (`5`) to `1,132` (`1`). The few remaining misclassifications occur between visually similar strokes, most notably `9` predicted as `4` (7 cases) or `5` (4 cases), `6` predicted as `0` (5 cases) or `5` (3 cases), and `4` predicted as `9` (4 cases).
- **`outputs/sample_predictions.png`**: All 16 displayed MNIST test digits (`7, 2, 1, 0, 4, 1, 4, 9, 5, 9, 0, 6, 9, 0, 1, 5`) are classified accurately with clear stroke reconstruction.
- **Single-image inference**: Tested on an exported `28x28` MNIST test digit (`7`), returning `Prediction: 7 (confidence: 100.00%)`.

## Setup Instructions

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell script execution is disabled on your system, activate in Command Prompt with `.venv\Scripts\activate.bat` or run commands directly using `.\.venv\Scripts\python.exe`.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Train the model
Downloads MNIST (or EMNIST if configured), splits train/validation sets, trains for 10 epochs, and saves the best checkpoint to `models/cnn_mnist.pth`:
```bash
python src/train.py
# or as a module:
python -m src.train
```

### Evaluate on the test set
Computes test loss and accuracy and saves `outputs/confusion_matrix.png` and `outputs/sample_predictions.png`:
```bash
python src/evaluate.py
# or as a module:
python -m src.evaluate
```

### Single-image inference
Run inference on an external handwritten character image (light stroke on dark background, automatically converted to `28x28` grayscale):
```bash
python src/evaluate.py --image path/to/character.png
```

## Switching to EMNIST (`letters`)

Open `src/config.py` and change:
```python
DATASET_NAME: str = "emnist"
```
This automatically updates:
- `num_classes` (`10` -> `26`)
- `class_names` (`0–9` -> `A–Z`)
- Checkpoint filename (`models/cnn_mnist.pth` -> `models/cnn_emnist.pth`)
- EMNIST `letters` 1-indexed label offset (`1–26` -> `0–25`) and image orientation correction
