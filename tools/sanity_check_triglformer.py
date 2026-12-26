"""
Sanity-check TriGLFormer end-to-end:
  - VSSBlock (NHWC) standalone forward
  - TriBlock (NCHW) at the actual decoder width (64) used by UNetFormer
  - TriGLFormer full forward at 512x512
  - Parameter count delta vs baseline UNetFormer

Run from the GeoSeg repo root:

    python tools/sanity_check_triglformer.py [--variant {fusion,msc_aspp,fuse,etri_fuse}] [--fusion {sum,lca,lsa,lca_lsa,mlp_gate,channel_attn,attn_gate}]

Prerequisites: mamba_ssm + causal_conv1d + fvcore installed in the env, CUDA
device available. The script falls back to CPU if CUDA is missing, but
mamba_ssm's selective-scan kernel is CUDA-only and forward will fail there.
"""
import argparse
import os
import sys

# Allow running as `python tools/sanity_check_triglformer.py` from the repo
# root: prepend the GeoSeg root to sys.path so `geoseg.*` is importable.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from geoseg.models.UNetFormer import UNetFormer
from geoseg.models.mamba_sys import VSSBlock


def _load_variant(variant):
    """Return (TriGLFormer_cls, TriBlock_cls) for the requested variant."""
    if variant == "fusion":
        from geoseg.models.TriGLFormer_fusion import TriGLFormer, TriBlock
    elif variant == "msc_aspp":
        from geoseg.models.TriGLFormer_Msc_ASPP import TriGLFormer, TriBlock
    elif variant == "fuse":
        from geoseg.models.TriGLFormer_Fuse import TriGLFormer, TriBlock
    elif variant == "etri_fuse":
        from geoseg.models.ETriGLFormer_Fuse import TriGLFormer, TriBlock
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return TriGLFormer, TriBlock


def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def check_vssblock_isolated(dim, h=32, w=32, b=2):
    """VSSBlock alone, NHWC layout."""
    blk = VSSBlock(hidden_dim=dim, drop_path=0., d_state=16).to(device())
    x = torch.randn(b, h, w, dim, device=device())
    y = blk(x)
    assert y.shape == x.shape, f"VSSBlock dim={dim}: {y.shape} vs {x.shape}"
    print(f"[OK] VSSBlock dim={dim}, NHWC in {tuple(x.shape)} -> out {tuple(y.shape)}")


def check_block(TriBlock, dim, fusion, h=32, w=32, b=2):
    """TriBlock at one decoder stage, NCHW layout."""
    kwargs = dict(dim=dim, num_heads=8, window_size=8)
    if fusion is not None:
        kwargs["fusion"] = fusion
    blk = TriBlock(**kwargs).to(device())
    x = torch.randn(b, dim, h, w, device=device())
    y = blk(x)
    label = f"fusion={fusion}" if fusion is not None else "fusion=sum (no fusion arg)"
    assert y.shape == x.shape, f"TriBlock dim={dim} {label}: {y.shape} vs {x.shape}"
    print(f"[OK] TriBlock dim={dim} {label}, NCHW in {tuple(x.shape)} -> out {tuple(y.shape)}")


def check_full_model(TriGLFormer, variant, fusion):
    """End-to-end forward."""
    kwargs = dict(num_classes=6)
    if fusion is not None:
        kwargs["fusion"] = fusion
    model = TriGLFormer(**kwargs).to(device()).eval()
    x = torch.randn(2, 3, 512, 512, device=device())
    with torch.no_grad():
        y = model(x)
    label = f"fusion={fusion}" if fusion is not None else "msc_aspp bottleneck"
    print(f"[OK] TriGLFormer ({variant}) {label} in {tuple(x.shape)} -> out {tuple(y.shape)}")


def count_params(TriGLFormer, variant, fusion):
    """Compare parameter counts: UNetFormer vs TriGLFormer."""
    kwargs = dict(num_classes=6, pretrained=False)
    if fusion is not None:
        kwargs["fusion"] = fusion
    base = UNetFormer(num_classes=6, pretrained=False)
    tri = TriGLFormer(**kwargs)
    n_base = sum(p.numel() for p in base.parameters()) / 1e6
    n_tri = sum(p.numel() for p in tri.parameters()) / 1e6
    delta = n_tri - n_base
    pct = 100 * delta / n_base
    label = f"{variant}/{fusion}" if fusion is not None else variant
    print(f"[INFO] UNetFormer params:           {n_base:.2f} M")
    print(f"[INFO] TriGLFormer ({label}) params: {n_tri:.2f} M")
    print(f"[INFO] Delta: +{delta:.2f} M ({pct:.1f}%)")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        '--variant',
        choices=['fusion', 'msc_aspp', 'fuse', 'etri_fuse'],
        default='fusion',
        help='Model variant to test (default: fusion).',
    )
    p.add_argument(
        '--fusion',
        choices=['sum', 'lca', 'lsa', 'lca_lsa', 'mlp_gate', 'channel_attn', 'attn_gate'],
        default='sum',
        help='Fusion mode for TriBlock. variant=fusion accepts {sum,lca,lsa,lca_lsa}; '
             'variant=fuse and variant=etri_fuse accept '
             '{mlp_gate,channel_attn,attn_gate}. Default: sum.',
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"[INFO] device:  {device()}")
    print(f"[INFO] variant: {args.variant}")
    if args.variant in ("fusion", "fuse", "etri_fuse"):
        print(f"[INFO] fusion:  {args.fusion}")

    TriGLFormer, TriBlock = _load_variant(args.variant)
    fusion_arg = args.fusion if args.variant in ("fusion", "fuse", "etri_fuse") else None

    # The actual UNetFormer decoder runs at decode_channels=64 across all
    # three GLTBs (b2/b3/b4). We additionally probe a couple of larger widths
    # for VSSBlock to confirm hidden_dim flexibility.
    for dim in [64, 128, 256]:
        check_vssblock_isolated(dim)

    check_block(TriBlock, dim=64, fusion=fusion_arg)

    check_full_model(TriGLFormer, args.variant, fusion=fusion_arg)
    count_params(TriGLFormer, args.variant, fusion=fusion_arg)
