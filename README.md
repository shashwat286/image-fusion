# Image Fusion Framework (IFCNN)

This repository contains a lightweight implementation of the **IFCNN** (Image Fusion Convolutional Neural Network) framework originally described in *"IFCNN: A General Image Fusion Framework Based on Convolutional Neural Network"* (2021).  The code has been modernised with a **Channel‑wise Adaptive Activation (CAA)** that learns a per‑channel blend of ReLU, LeakyReLU, and Mish, and the main model class has been renamed to **`ImageFusion`**.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Key Features](#key-features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Models](#models)
  - [model1 – baseline (2 ConvBlocks)](#model1)
  - [model2 – deeper variant (3 ConvBlocks)](#model2)
- [Running the Demo Scripts / Notebooks](#running-the-demo-scripts)
- [Training / Fine‑tuning](#training-fine‑tuning)

- [License](#license)

---

## Project Structure
```
image-fusion/
├─ model1.py          # ImageFusion (2 ConvBlocks) with CAA
├─ model2.py          # ImageFusion (3 ConvBlocks) with CAA
├─ try01.py           # Simple script that creates three checkpoints (MAX, SUM, MEAN)
├─ IFCNN_Main1.py     # Demo script that uses model1
├─ IFCNN_Main2.py     # Demo script that uses model2
├─ Image-Fusion.ipynb # Jupyter notebook demo for model1
├─ IFCNN_Notebook2.ipynb # Jupyter notebook demo for model2
├─ datasets/          # Example datasets (CMFDataset, IVDataset, MDDataset, MEDataset)
├─ results1/          # Fusion results for model1 demos
├─ results2/          # Fusion results for model2 demos
├─ snapshots/         # Pre‑trained checkpoints for model1 (MAX, SUM, MEAN)
├─ snapshots2/        # Pre‑trained checkpoints for model2 (MAX, SUM, MEAN)
└─ README.md          # **You are here**
```

---

## Key Features
- **Channel‑wise Adaptive Activation** – each convolutional channel learns a mixture of ReLU, LeakyReLU, and Mish via a small learnable gate (`ChannelWiseAdaptiveAct`).
- **Two model variants**:
  - `model1.py` – the original architecture (2 ConvBlocks after the frozen ResNet‑101 backbone).
  - `model2.py` – a deeper variant that inserts an extra `ConvBlock` before the final 1×1 reconstruction layer.
- **Three fusion schemes** (selected via `fuse_scheme`):
  - `0` – **MAX** (max‑out across source tensors).
  - `1` – **SUM** (element‑wise sum).
  - `2` – **MEAN** (average).
- **Easy to use helper** `myImageFusion(fuse_scheme=0)` creates a ready‑to‑run `ImageFusion` model.
- **Pre‑trained checkpoints** for all three schemes are provided in `snapshots/` (model1) and `snapshots2/` (model2).

---

## Installation
```bash
# clone the repository (if you haven't already)
git clone <repo‑url>
cd image-fusion

# create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate   # on macOS/Linux
# Windows: venv\Scripts\activate

# install required packages
pip install torch torchvision tqdm pillow opencv-python
```
> **Note:** The code was developed and tested with **Python 3.10** and **PyTorch 2.2** on macOS.

---

## Quick Start
```python
from model1 import myImageFusion   # baseline version
# or
from model2 import myImageFusion   # deeper version

# Choose a fusion scheme (0=MAX, 1=SUM, 2=MEAN)
model = myImageFusion(fuse_scheme=0)
model.eval()
model.cuda()   # if you have a GPU

# Load a checkpoint (example for model1)
model.load_state_dict(torch.load('snapshots/IFCNN-MAX.pth'))
```
Now you can feed pairs (or sequences) of tensors to `model(*tensors)` and obtain the fused output.

---

## Models
### <a name="model1"></a>**model1 – baseline (2 ConvBlocks)**
- Files: `model1.py`
- Architecture:
  1. Frozen ResNet‑101 `conv1`
  2. `ConvBlock` → `ConvBlock`
  3. Fusion (MAX / SUM / MEAN)
  4. Final 1×1 convolution (`conv4`)
- Uses the channel‑wise adaptive activation inside each block.

### <a name="model2"></a>**model2 – deeper variant (3 ConvBlocks)**
- Files: `model2.py`
- Same as model1 but inserts an extra `ConvBlock` (`conv4`) before the final reconstruction layer (`conv5`).
- Provides a modest increase in capacity while keeping the same fusion logic.

Both models expose the same API via `myImageFusion(fuse_scheme=…)`.

---

## Running the Demo Scripts / Notebooks
```bash
# Model‑1 demo (uses model1)
python IFCNN_Main1.py   # will save fused images to ./results1/

# Model‑2 demo (uses model2)
python IFCNN_Main2.py   # will save fused images to ./results2/
```

You can also open the Jupyter notebooks:
```bash
jupyter notebook Image-Fusion.ipynb   # baseline version
jupyter notebook IFCNN_Notebook2.ipynb # deeper version
```
The notebooks walk through loading the dataset, creating the model, and visualising the fused results.

---

## Training / Fine‑tuning
The repository ships with pre‑trained weights, but you can fine‑tune on your own data:
```python
from model2 import myImageFusion
model = myImageFusion(fuse_scheme=0)
model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
# … standard training loop feeding pairs or sequences of tensors …
```
Because the adaptive activation introduces only ~3 × C extra parameters (C is the number of channels after each block, typically 64), fine‑tuning converges quickly—usually 5‑10 epochs are enough to see an improvement over the original ReLU‑only baseline.

---



---

## License
This project is released under the **MIT License**. See the `LICENSE` file for details.

---

*Happy fusing!*
