# TriGLFormer

TriGLFormer is a semantic segmentation model for high-resolution aerial images. The decoder combines local features, window-based attention and a Mamba state-space branch. This repository contains the model implementations, dataset loaders, patch preparation tools and experiment configurations for ISPRS Vaihingen and Potsdam.

## Installation

The reference environment used Linux x86-64, CPython 3.12.13, PyTorch 2.10.0+cu128, CUDA 12.8 (PyTorch runtime) and the C++11 ABI enabled. Use an NVIDIA GPU with a compatible driver. The compiled extensions below target this environment.

Run from the repository root in a fresh Python 3.12 environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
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

Obtain the imagery and labels from the ISPRS benchmark under its terms of use. Organize raw tiles by split before generating patches. Keep each image paired with its corresponding ground truth. Use eroded masks for evaluation.

```text
data/<dataset>/
├── train_images/
├── train_masks/
├── test_images/
├── test_masks_eroded/
├── train/{images_1024,masks_1024}/    # generated
└── test/{images_1024,masks_1024}/     # generated
```

For Vaihingen, run the following commands in Bash. For Potsdam, set `dataset=potsdam` and `flags=(--rgb-image)` before setting `root` and running the two Python commands.

```bash
dataset=vaihingen
flags=()
root="data/$dataset"
python "tools/${dataset}_patch_split.py" --img-dir "$root/train_images" --mask-dir "$root/train_masks" \
  --output-img-dir "$root/train/images_1024" --output-mask-dir "$root/train/masks_1024" \
  --mode train --split-size 1024 --stride 512 "${flags[@]}"
python "tools/${dataset}_patch_split.py" --img-dir "$root/test_images" --mask-dir "$root/test_masks_eroded" \
  --output-img-dir "$root/test/images_1024" --output-mask-dir "$root/test/masks_1024" \
  --mode val --split-size 1024 --stride 1024 --eroded "${flags[@]}"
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

The optional Vaihingen VMamba variant uses `triglformerv.py` and the VMamba-Tiny pretrained weights `Omar/vssm1_tiny_0230s_ckpt_epoch_264.pth`. The configuration files define experiment components. This release does not include standalone training or benchmark evaluation commands.

### Validation and testing

The default validation loader reads the test directory. The reference Vaihingen evaluation includes tile 30 alongside the 17 test tiles. The Potsdam reference test directory contains 14 tiles. When validation scores from these directories determine checkpoint selection, the resulting scores are not independent holdout estimates.

For a separate validation protocol, prepare a disjoint validation directory, set the validation dataset's `data_root` explicitly and exclude those tiles from testing. Record the split and checkpoint selection rule with the results.

## Acknowledgments

This project builds on [GeoSeg](https://github.com/WangLibo1995/GeoSeg), the original implementation of **UNetFormer** by Wang et al. We adapted the UNetFormer model components, dataset processing, losses and evaluation utilities for TriGLFormer. Please cite the original work when using these components:

Wang et al. “UNetFormer: A UNet-like transformer for efficient semantic segmentation of remote sensing urban scene imagery.” *ISPRS Journal of Photogrammetry and Remote Sensing*, 190 (2022), 196–214.

See the [upstream GeoSeg license](https://github.com/WangLibo1995/GeoSeg/blob/main/LICENSE) for the terms governing the original code.
