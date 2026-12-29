# TriGLFormer

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omarkamelte/TriGlFormer/blob/main/TriGLFormer_Colab.ipynb)

TriGLFormer is a semantic segmentation model for high-resolution aerial images. The decoder combines local features, window-based attention and a Mamba state-space branch. This repository contains the model implementations, dataset loaders, patch preparation tools and experiment configurations for ISPRS Vaihingen and Potsdam.

## Installation

| Component | Reference environment |
| --- | --- |
| Python | **CPython 3.12.13** (the supplied wheels require CPython 3.12) |
| Platform | Linux x86-64 |
| PyTorch | 2.10.0+cu128 |
| CUDA runtime reported by PyTorch | 12.8 |
| C++11 ABI | Enabled |
| GPU observed in a reference run | NVIDIA L4 |
| Extensions | causal-conv1d 1.6.1 and mamba-ssm 2.3.1 |

### 1. Prepare Python and PyTorch

In Colab, select a GPU runtime and check the existing environment first. Run shell commands in a `%%bash` cell or prefix individual commands with `!`. Skip the PyTorch installation if the versions already match. Changing pip does not change the Python interpreter.

```python
import sys
print(sys.version)
assert sys.version_info[:2] == (3, 12), "Select a CPython 3.12 runtime"
```

For a local Linux installation, create a dedicated environment from the repository root:

```bash
conda create -n triglformer python=3.12.13 pip -y
conda activate triglformer
```

If needed, install PyTorch and torchvision from the [official CUDA 12.8 package index](https://download.pytorch.org/whl/cu128). In Colab, restart the session after replacing PyTorch.

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
```

Check compatibility before installing the compiled extensions:

```python
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
assert torch.__version__.split("+")[0] == "2.10.0"
assert torch.version.cuda == "12.8" and torch.cuda.is_available()
assert torch.compiled_with_cxx11_abi()
```

### 2. Install dependencies and the two custom wheels

```bash
python -m pip install -r requirements.txt albumentations==1.3.1 fvcore gdown
```

Download [causal-conv1d 1.6.1](https://drive.google.com/file/d/1jtfqtDP7HqLeIdS8tEd71Gkdx2PA273o/view) and [mamba-ssm 2.3.1](https://drive.google.com/file/d/1y6U55qeSdbQhFsr3H3dMwvoHpv6m--RB/view) manually or use the following commands. Verify both SHA-256 checksums before installing.

```bash
set -e
conv=causal_conv1d-1.6.1-cp312-cp312-linux_x86_64.whl
ssm=mamba_ssm-2.3.1-cp312-cp312-linux_x86_64.whl
gdown 1jtfqtDP7HqLeIdS8tEd71Gkdx2PA273o -O "$conv"
gdown 1y6U55qeSdbQhFsr3H3dMwvoHpv6m--RB -O "$ssm"
echo "22bfc45fae2f4d88ed0a884202271df8aeb12c21e63b5a6dccecfd117c130be4  $conv" | sha256sum -c -
echo "d66a3c4c94a693e02d341cace7a6af0b72177b6afa655a25e3a6505130a68cbf  $ssm" | sha256sum -c -
python -m pip install "./$conv" "./$ssm"
```

## Verify the model

This checks one forward pass with random input and no pretrained weights.

```python
import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from geoseg.models.TriGLFormer import TriGLFormer

print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
assert torch.cuda.is_available()
model = TriGLFormer(num_classes=6, pretrained=False).cuda().eval()
with torch.inference_mode():
    logits = model(torch.randn(1, 3, 512, 512, device="cuda"))
assert logits.shape == (1, 6, 512, 512)
```

## Data preparation

The [official ISPRS benchmark page](https://www.isprs.org/resources/datasets/benchmarks/urbansemlab/Default.aspx) provides the download password and terms of use. Download the imagery and reference labels from the links below.

| Dataset | Official data | Description |
| --- | --- | --- |
| Vaihingen | [Download archive](https://seafile.projekt.uni-hannover.de/f/6a06a837b1f349cfa749/) | [ISPRS Vaihingen](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-vaihingen.aspx) |
| Potsdam | [Download archive](https://seafile.projekt.uni-hannover.de/f/429be50cc79d423ab6c4/) | [ISPRS Potsdam](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx) |

Organize raw tiles by split before generating patches. Keep each image paired with its corresponding ground truth. Use eroded masks for evaluation.

```text
data/<dataset>/
├── train_images/
├── train_masks/
├── test_images/
├── test_masks_eroded/
├── train/{images_1024,masks_1024}/    # generated
└── test/{images_1024,masks_1024}/     # generated
```

The commands below only generate patches. The splitter uses `--mode val` for evaluation preprocessing.

### Vaihingen

```bash
python tools/vaihingen_patch_split.py \
  --img-dir data/vaihingen/train_images --mask-dir data/vaihingen/train_masks \
  --output-img-dir data/vaihingen/train/images_1024 --output-mask-dir data/vaihingen/train/masks_1024 \
  --mode train --split-size 1024 --stride 512

python tools/vaihingen_patch_split.py \
  --img-dir data/vaihingen/test_images --mask-dir data/vaihingen/test_masks_eroded \
  --output-img-dir data/vaihingen/test/images_1024 --output-mask-dir data/vaihingen/test/masks_1024 \
  --mode val --split-size 1024 --stride 1024 --eroded
```

### Potsdam

Use the RGB imagery. The `--rgb-image` option selects files ending in `_RGB.tif`. Without this option the splitter expects `_IRRG.tif`.

```bash
python tools/potsdam_patch_split.py \
  --img-dir data/potsdam/train_images --mask-dir data/potsdam/train_masks \
  --output-img-dir data/potsdam/train/images_1024 --output-mask-dir data/potsdam/train/masks_1024 \
  --mode train --split-size 1024 --stride 512 --rgb-image

python tools/potsdam_patch_split.py \
  --img-dir data/potsdam/test_images --mask-dir data/potsdam/test_masks_eroded \
  --output-img-dir data/potsdam/test/images_1024 --output-mask-dir data/potsdam/test/masks_1024 \
  --mode val --split-size 1024 --stride 1024 --eroded --rgb-image
```

## Experiment configurations

Select the corresponding file under `config/vaihingen/` or `config/potsdam/`.

| Configuration | Model |
| --- | --- |
| `triglformer.py` | TriGLFormer with sum fusion |
| `triglformer_fuse_channel_attn.py` | Channel-attention fusion |
| `triglformer_nolocal.py` | Local branch removed |
| `triglformer_nowindowglobal.py` | Window-based global branch removed |
| `unetformer.py` | UNetFormer baseline |

Use [TriGLFormer_Colab.ipynb](TriGLFormer_Colab.ipynb) to train or evaluate any configuration above. Select a GPU runtime, provide the dataset directory or ZIP and choose a model. For a private checkout, upload the GitHub source ZIP to Colab and set `CODE_ZIP`. Evaluation accepts a matching `.pth` state dictionary and test data alone. Training exports best and final weights, validation history and test metrics. Both saved files contain model parameters only.

## Acknowledgments

This project builds on [GeoSeg](https://github.com/WangLibo1995/GeoSeg), the original implementation of **UNetFormer** by Wang et al. We adapted the UNetFormer model components, dataset processing, losses and evaluation utilities for TriGLFormer. Please cite the original work when using these components:

Wang et al. “UNetFormer: A UNet-like transformer for efficient semantic segmentation of remote sensing urban scene imagery.” *ISPRS Journal of Photogrammetry and Remote Sensing*, 190 (2022), 196–214.

See the [upstream GeoSeg license](https://github.com/WangLibo1995/GeoSeg/blob/main/LICENSE) for the terms governing the original code.
