# TriGLFormer

Minimal training repo for the five experiments reported in the paper:

| Notebook | Model | Dataset | Val split |
|---|---|---|---|
| `exp_encoders/triglformer_Vaihingen_v1.ipynb` | TriGLFormer (sum fusion) | Vaihingen | paper (no clean-val) |
| `exp_encoders/triglformer_Vaihingen_ChannelPgate_Fuse_v8.ipynb` | TriGLFormer + channel-attn gate | Vaihingen | paper (no clean-val) |
| `exp_encoders/triglformer_Potsdam_v1.ipynb` | TriGLFormer (sum fusion) | Potsdam | paper (no clean-val) |
| `exp_encoders/triglformer_Potsdam_ChannelPgate_Fuse_v8.ipynb` | TriGLFormer + channel-attn gate | Potsdam | paper (no clean-val) |
| `exp_encoders/triglformer_vmamba_Vaihingen_v1_cleanval.ipynb` | TriGLFormer-VMamba | Vaihingen | clean-val |

## Layout

```
TriGlFormer/
├── config/{vaihingen,potsdam}/        training configs (loaded via importlib by each notebook)
├── geoseg/
│   ├── datasets/                      Vaihingen + Potsdam dataloaders + augmentations
│   ├── losses/                        UnetFormerLoss = JointLoss(SoftCE, Dice) + aux SoftCE
│   └── models/
│       ├── UNetFormer.py              shared backbone blocks (re-used by every variant)
│       ├── TriGLFormer.py             baseline sum-fusion TriBlock
│       ├── TriGLFormer_Fuse.py        gated-fusion TriBlock (channel-attn / mlp / attn-gate)
│       ├── TriGLFormer_VMamba.py      VMamba-Tiny encoder variant
│       ├── mamba_sys.py               CSMamba VSSBlock used in the third branch
│       └── vmamba.py                  VMamba-Tiny encoder
├── tools/                             metric, registry, patch-split CLIs, sanity check
├── Omar/                              fusion_2.py (channel-attention gate definitions)
└── exp_encoders/                      5 training notebooks + Kaggle download helper
```

## Setup

```bash
pip install -r requirements.txt
# CUDA-only:
pip install causal-conv1d==1.6.1
pip install mamba-ssm==2.3.1
```

A CUDA GPU is required — `mamba_ssm`'s selective-scan kernel is CUDA-only.

## VMamba pretrained checkpoint

The VMamba notebook needs `vssm1_tiny_0230s_ckpt_epoch_264.pth` (~121 MB). The
notebook looks for it under `Omar/`, `/content/drive/MyDrive/`, and a few other
common locations. Drop it at `Omar/vssm1_tiny_0230s_ckpt_epoch_264.pth` before
running. Source: official VMamba release.

## Data

The notebooks download from Kaggle via `exp_encoders/load_data.py`. Upload your
`kaggle.json` when prompted. The auto-split cells produce the paper-faithful
1024 × 1024 patch folders under `data/{vaihingen,potsdam}/`.

## Reproducing the ablation

Run each notebook top-to-bottom in Colab/Kaggle with a T4 (16 GB) or better.
All five share the same training scaffold (registry, history pickle, summary
JSON, INDEX.csv); compare via per-class F1/IoU printed at the end of cell `7`.
