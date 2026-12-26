"""TriGLFormer without the window-global decoder pathway.

Copied from TriGLFormer.py. Each b2/b3/b4 block retains local convolutions
and CSMamba, summed before the unchanged shared projection.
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
from geoseg.models.mamba_sys import VSSBlock


class LocalPathway(nn.Module):
    """Original parallel 3x3 + 1x1 ConvBN pathway, before shared projection."""
    def __init__(self, dim=256):
        super().__init__()
        self.local1 = ConvBN(dim, dim, kernel_size=3)
        self.local2 = ConvBN(dim, dim, kernel_size=1)

    def forward(self, x):
        return self.local2(x) + self.local1(x)


class TriBlock(nn.Module):
    """No-window-global block: local l + CSMamba s.

    Shared projection, residual and MLP tails match full TriGLFormer.
    Input/output shape: (B, C, H, W).
    """
    def __init__(self, dim=64, num_heads=8, mlp_ratio=4., qkv_bias=False,
                 drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.ReLU6, norm_layer=nn.BatchNorm2d, window_size=8):
        super().__init__()
        self.window_size = window_size
        self.norm1 = norm_layer(dim)
        self.attn = LocalPathway(dim)
        # Fresh copy of the projection that originally lived inside
        # GlobalLocalAttention. Applied AFTER the 2-way sum.
        self.proj = SeparableConvBN(dim, dim, kernel_size=window_size)

        self.state_branch = VSSBlock(
            hidden_dim=dim,
            drop_path=drop_path,
            d_state=16,
            attn_drop_rate=attn_drop,
            layer=1,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                       out_features=dim, act_layer=act_layer, drop=drop)
        self.norm2 = norm_layer(dim)

    def _state_forward(self, x_nchw):
        # VSSBlock expects (B, H, W, C); .contiguous() guards downstream conv
        # ops against stride issues from non-contiguous permutations.
        s = x_nchw.permute(0, 2, 3, 1).contiguous()
        s = self.state_branch(s)
        s = s.permute(0, 3, 1, 2).contiguous()
        return s

    def forward(self, x):
        H, W = x.shape[-2:]
        normed = self.norm1(x)

        l = self.attn(normed)
        s = self._state_forward(normed)

        fused = l + s

        # Replicate original GlobalLocalAttention.pad_out + proj + crop tail,
        # now applied once on the 2-way fused output.
        fused = F.pad(fused, pad=(0, 1, 0, 1), mode='reflect')
        fused = self.proj(fused)[:, :, :H, :W]

        x = x + self.drop_path(fused)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class TriDecoder(nn.Module):
    """
    Mirror of UNetFormer's Decoder that swaps Block for TriBlock at b2/b3/b4.
    All other components (pre_conv, WF skip-fusion, FeatureRefinementHead,
    AuxHead, segmentation_head) are identical so this remains a drop-in
    replacement with the exact same forward signature, including the
    (x, ah) tuple during training that UnetFormerLoss expects.
    """
    def __init__(self,
                 encoder_channels=(64, 128, 256, 512),
                 decode_channels=64,
                 dropout=0.1,
                 window_size=8,
                 num_classes=6):
        super(TriDecoder, self).__init__()

        self.pre_conv = ConvBN(encoder_channels[-1], decode_channels, kernel_size=1)
        self.b4 = TriBlock(dim=decode_channels, num_heads=8, window_size=window_size)

        self.b3 = TriBlock(dim=decode_channels, num_heads=8, window_size=window_size)
        self.p3 = WF(encoder_channels[-2], decode_channels)

        self.b2 = TriBlock(dim=decode_channels, num_heads=8, window_size=window_size)
        self.p2 = WF(encoder_channels[-3], decode_channels)

        if self.training:
            self.up4 = nn.UpsamplingBilinear2d(scale_factor=4)
            self.up3 = nn.UpsamplingBilinear2d(scale_factor=2)
            self.aux_head = AuxHead(decode_channels, num_classes)

        self.p1 = FeatureRefinementHead(encoder_channels[-4], decode_channels)

        self.segmentation_head = nn.Sequential(ConvBNReLU(decode_channels, decode_channels),
                                               nn.Dropout2d(p=dropout, inplace=True),
                                               Conv(decode_channels, num_classes, kernel_size=1))
        self.init_weight()

    def forward(self, res1, res2, res3, res4, h, w):
        if self.training:
            x = self.b4(self.pre_conv(res4))
            h4 = self.up4(x)

            x = self.p3(x, res3)
            x = self.b3(x)
            h3 = self.up3(x)

            x = self.p2(x, res2)
            x = self.b2(x)
            h2 = x
            x = self.p1(x, res1)
            x = self.segmentation_head(x)
            x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)

            ah = h4 + h3 + h2
            ah = self.aux_head(ah, h, w)

            return x, ah
        else:
            x = self.b4(self.pre_conv(res4))
            x = self.p3(x, res3)
            x = self.b3(x)

            x = self.p2(x, res2)
            x = self.b2(x)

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


class TriGLFormerNoWindowGlobal(nn.Module):
    def __init__(self,
                 decode_channels=64,
                 dropout=0.1,
                 backbone_name='swsl_resnet18',
                 pretrained=True,
                 window_size=8,
                 num_classes=6
                 ):
        super().__init__()

        self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                          out_indices=(1, 2, 3, 4), pretrained=pretrained)
        encoder_channels = self.backbone.feature_info.channels()

        self.decoder = TriDecoder(encoder_channels, decode_channels, dropout, window_size, num_classes)

    def forward(self, x):
        h, w = x.size()[-2:]
        res1, res2, res3, res4 = self.backbone(x)
        if self.training:
            x, ah = self.decoder(res1, res2, res3, res4, h, w)
            return x, ah
        else:
            x = self.decoder(res1, res2, res3, res4, h, w)
            return x
