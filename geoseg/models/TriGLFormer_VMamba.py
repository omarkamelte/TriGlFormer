"""
TriGLFormer-V: TriGLFormer with a pretrained VMamba state branch.

Differences from TriGLFormer:
- The decoder GLTB state branch is the canonical VMamba VSSBlock
  (geoseg.models.vmamba.VSSBlock) instead of the CM-UNet VSSBlock.
- The state branch operates at the VMamba block's *native* pretrained
  channel width (768 / 384 / 192) rather than at decode_channels (=64).
- Each state branch consumes the raw encoder skip (res4 / res3 / res2)
  directly, bypassing pre_conv and WF. Thin 1x1 projections adapt the
  ResNet18 skip width (512 / 256 / 128) to the VMamba native width
  (1.5x upscale) on the way in, and project back to decode_channels on
  the way out.
- Reversed-stage mapping (semantic alignment): deepest decoder block (b4)
  is initialised from VMamba's deepest stage (layers.3.blocks.0); b3
  from layers.2.blocks.0; b2 from layers.1.blocks.0.
- proj_out is zero-initialised: the state branch contributes 0 at step
  0, so fused = g + l (identical to UNetFormer), and only adds signal
  as training progresses.

Helper modules (Conv, ConvBN, SeparableConvBN, Mlp, WF, AuxHead,
FeatureRefinementHead) are imported from UNetFormer.py to avoid
duplication. GlobalLocalAttentionSplit is reused from TriGLFormer.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath
import timm

from geoseg.models.UNetFormer import (
    Conv,
    ConvBN,
    ConvBNReLU,
    SeparableConvBN,
    Mlp,
    WF,
    FeatureRefinementHead,
    AuxHead,
)
from geoseg.models.TriGLFormer import GlobalLocalAttentionSplit
from geoseg.models.vmamba import VSSBlock as VMambaVSSBlock


# Reversed-stage mapping: decoder block -> (vmamba native dim, source stage)
# Used both for module construction and by the checkpoint loader.
DEFAULT_STAGE_MAPPING = {
    "b4": {"vmamba_dim": 768, "stage": 3},
    "b3": {"vmamba_dim": 384, "stage": 2},
    "b2": {"vmamba_dim": 192, "stage": 1},
}


def _make_vmamba_block(dim):
    """Build a VMamba VSSBlock configured to match the v2 checkpoint shapes
    (ssm_d_state=1, ssm_ratio=1.0, non-gated in_proj via forward_type='v02_noz',
    no conv2d bias, mlp_ratio=4.0, NHWC I/O). ``v02`` uses the mamba
    selective-scan backend supported by this bundled VMamba implementation.
    """
    return VMambaVSSBlock(
        hidden_dim=dim,
        drop_path=0.0,
        channel_first=False,
        ssm_d_state=1,
        ssm_ratio=1.0,
        ssm_dt_rank="auto",
        ssm_conv=3,
        ssm_conv_bias=False,
        ssm_drop_rate=0.0,
        ssm_init="v2",
        forward_type="v02_noz",
        mlp_ratio=4.0,
        mlp_drop_rate=0.0,
        use_checkpoint=False,
        post_norm=False,
    )


class PretrainedMambaBranch(nn.Module):
    """
    State branch for TriBlockV: thin 1x1 projection -> VMamba VSSBlock at
    its native pretrained dim -> thin 1x1 projection back to decode_channels.

    proj_out is zero-initialised so the branch contributes exactly 0 at
    initialisation; training is responsible for growing the contribution.
    """
    def __init__(self, in_channels, out_channels, vmamba_dim):
        super().__init__()
        self.proj_in = nn.Conv2d(in_channels, vmamba_dim, kernel_size=1, bias=False)
        self.vss_block = _make_vmamba_block(vmamba_dim)
        self.proj_out = nn.Conv2d(vmamba_dim, out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_normal_(self.proj_in.weight, a=1)
        nn.init.zeros_(self.proj_out.weight)

    def forward(self, x):
        # x: (B, in_channels, H, W)
        x = self.proj_in(x)                           # (B, vmamba_dim, H, W)
        x = x.permute(0, 2, 3, 1).contiguous()         # (B, H, W, vmamba_dim)
        x = self.vss_block(x)                          # (B, H, W, vmamba_dim)
        x = x.permute(0, 3, 1, 2).contiguous()         # (B, vmamba_dim, H, W)
        x = self.proj_out(x)                           # (B, out_channels, H, W)
        return x


class TriBlockV(nn.Module):
    """
    Tri-branch GLTB whose state branch is a pretrained VMamba VSSBlock
    wrapped by PretrainedMambaBranch. Global (W-MHSA) and local (conv)
    branches operate on the decoder feature `x` at `dim` (=decode_channels);
    the state branch consumes the raw encoder skip directly at its native
    width and is projected back down to `dim` before the 3-way sum.
    """
    def __init__(self, dim=64, num_heads=8, mlp_ratio=4., qkv_bias=False,
                 drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.ReLU6, norm_layer=nn.BatchNorm2d, window_size=8,
                 skip_channels=None, vmamba_dim=None):
        super().__init__()
        assert skip_channels is not None and vmamba_dim is not None, (
            "TriBlockV requires skip_channels and vmamba_dim for its state branch"
        )
        self.window_size = window_size
        self.norm1 = norm_layer(dim)
        self.attn = GlobalLocalAttentionSplit(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, window_size=window_size,
        )
        self.proj = SeparableConvBN(dim, dim, kernel_size=window_size)

        self.state_branch = PretrainedMambaBranch(
            in_channels=skip_channels,
            out_channels=dim,
            vmamba_dim=vmamba_dim,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                       out_features=dim, act_layer=act_layer, drop=drop)
        self.norm2 = norm_layer(dim)

    def forward(self, x, skip):
        # x:    (B, dim, H, W)            — decoder feature for g, l
        # skip: (B, skip_channels, H, W)  — raw encoder skip for s
        H, W = x.shape[-2:]
        normed = self.norm1(x)

        g, l = self.attn(normed)
        s = self.state_branch(skip)

        fused = g + l + s

        fused = F.pad(fused, pad=(0, 1, 0, 1), mode='reflect')
        fused = self.proj(fused)[:, :, :H, :W]

        x = x + self.drop_path(fused)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class TriDecoderV(nn.Module):
    """
    Mirror of TriDecoder. Each TriBlockV receives the raw encoder skip at
    its stage (res4 -> b4, res3 -> b3, res2 -> b2) so its state branch can
    operate at its full pretrained VMamba dim. Global/local branches still
    consume the projected/up-sampled decoder feature.

    Training-time forward returns (x, ah) just like UNetFormer for compat
    with UnetFormerLoss.
    """
    def __init__(self,
                 encoder_channels=(64, 128, 256, 512),
                 decode_channels=64,
                 dropout=0.1,
                 window_size=8,
                 num_classes=6):
        super().__init__()

        self.pre_conv = ConvBN(encoder_channels[-1], decode_channels, kernel_size=1)

        self.b4 = TriBlockV(dim=decode_channels, num_heads=8, window_size=window_size,
                            skip_channels=encoder_channels[-1],
                            vmamba_dim=DEFAULT_STAGE_MAPPING["b4"]["vmamba_dim"])

        self.b3 = TriBlockV(dim=decode_channels, num_heads=8, window_size=window_size,
                            skip_channels=encoder_channels[-2],
                            vmamba_dim=DEFAULT_STAGE_MAPPING["b3"]["vmamba_dim"])
        self.p3 = WF(encoder_channels[-2], decode_channels)

        self.b2 = TriBlockV(dim=decode_channels, num_heads=8, window_size=window_size,
                            skip_channels=encoder_channels[-3],
                            vmamba_dim=DEFAULT_STAGE_MAPPING["b2"]["vmamba_dim"])
        self.p2 = WF(encoder_channels[-3], decode_channels)

        if self.training:
            self.up4 = nn.UpsamplingBilinear2d(scale_factor=4)
            self.up3 = nn.UpsamplingBilinear2d(scale_factor=2)
            self.aux_head = AuxHead(decode_channels, num_classes)

        self.p1 = FeatureRefinementHead(encoder_channels[-4], decode_channels)

        self.segmentation_head = nn.Sequential(
            ConvBNReLU(decode_channels, decode_channels),
            nn.Dropout2d(p=dropout, inplace=True),
            Conv(decode_channels, num_classes, kernel_size=1),
        )
        self.init_weight()

    def forward(self, res1, res2, res3, res4, h, w):
        if self.training:
            x = self.b4(self.pre_conv(res4), skip=res4)
            h4 = self.up4(x)

            x = self.p3(x, res3)
            x = self.b3(x, skip=res3)
            h3 = self.up3(x)

            x = self.p2(x, res2)
            x = self.b2(x, skip=res2)
            h2 = x

            x = self.p1(x, res1)
            x = self.segmentation_head(x)
            x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)

            ah = h4 + h3 + h2
            ah = self.aux_head(ah, h, w)

            return x, ah
        else:
            x = self.b4(self.pre_conv(res4), skip=res4)
            x = self.p3(x, res3)
            x = self.b3(x, skip=res3)
            x = self.p2(x, res2)
            x = self.b2(x, skip=res2)
            x = self.p1(x, res1)
            x = self.segmentation_head(x)
            x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
            return x

    def init_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class TriGLFormerVMamba(nn.Module):
    """
    UNetFormer encoder + TriDecoderV. If vmamba_ckpt is provided, the three
    state-branch VSSBlocks are initialised with the v2cls VMamba-Tiny
    classification weights via the reversed-stage mapping in
    DEFAULT_STAGE_MAPPING.
    """
    def __init__(self,
                 decode_channels=64,
                 dropout=0.1,
                 backbone_name='swsl_resnet18',
                 pretrained=True,
                 window_size=8,
                 num_classes=6,
                 vmamba_ckpt=None,
                 ):
        super().__init__()

        self.backbone = timm.create_model(
            backbone_name, features_only=True, output_stride=32,
            out_indices=(1, 2, 3, 4), pretrained=pretrained,
        )
        encoder_channels = self.backbone.feature_info.channels()

        self.decoder = TriDecoderV(
            encoder_channels=encoder_channels,
            decode_channels=decode_channels,
            dropout=dropout,
            window_size=window_size,
            num_classes=num_classes,
        )

        if vmamba_ckpt is not None:
            from Omar.vmamba_loader import load_vmamba_pretrained
            load_vmamba_pretrained(self, vmamba_ckpt)

    def forward(self, x):
        h, w = x.size()[-2:]
        res1, res2, res3, res4 = self.backbone(x)
        if self.training:
            x, ah = self.decoder(res1, res2, res3, res4, h, w)
            return x, ah
        else:
            x = self.decoder(res1, res2, res3, res4, h, w)
            return x
