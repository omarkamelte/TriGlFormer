"""
TriGLFormer: UNetFormer with a Tri-branch GLTB.

The decoder GLTB (Block) is replaced with TriBlock, which adds a third
parallel state-space branch (CSMamba VSSBlock from CM-UNet) alongside the
original W-MHSA (global) and conv (local) branches. The encoder, WF
skip-fusion, FeatureRefinementHead, AuxHead, and segmentation head are
unchanged so this remains a drop-in replacement of UNetFormer.

This variant replaces the plain `g + l + s` sum with one of three learned
gated fusion modules from Omar/fusion_2.py:
    'mlp_gate'      -> TriBranchMLPGate
    'channel_attn'  -> TriBranchChannelAttentionGate
    'attn_gate'     -> TriBranchAttentionGate
All three are initialized so that fused == g + l + s at step 0.

All new logic lives here; UNetFormer.py is not modified. Helper modules that
are not branch-specific (ConvBN, SeparableConvBN, Mlp, WF, AuxHead, etc.)
are imported from UNetFormer.py to avoid duplication.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import DropPath, trunc_normal_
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
from Omar.fusion_2 import (
    TriBranchChannelAttentionGate,
    TriBranchMLPGate,
    TriBranchAttentionGate,
)


class GlobalLocalAttentionSplit(nn.Module):
    """
    Sibling of GlobalLocalAttention that returns the global (W-MHSA + cross
    pooling) and local (1x1 + 3x3 conv) branch outputs as a tuple (g, l)
    *without* the internal sum and *without* the final SeparableConvBN
    projection. Used by TriBlock so a third state-space branch can join the
    fusion before a single shared post-projection.
    """
    def __init__(self,
                 dim=256,
                 num_heads=16,
                 qkv_bias=False,
                 window_size=8,
                 relative_pos_embedding=True
                 ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // self.num_heads
        self.scale = head_dim ** -0.5
        self.ws = window_size

        self.qkv = Conv(dim, 3*dim, kernel_size=1, bias=qkv_bias)
        self.local1 = ConvBN(dim, dim, kernel_size=3)
        self.local2 = ConvBN(dim, dim, kernel_size=1)

        self.attn_x = nn.AvgPool2d(kernel_size=(window_size, 1), stride=1, padding=(window_size//2 - 1, 0))
        self.attn_y = nn.AvgPool2d(kernel_size=(1, window_size), stride=1, padding=(0, window_size//2 - 1))

        self.relative_pos_embedding = relative_pos_embedding
        if self.relative_pos_embedding:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads))

            coords_h = torch.arange(self.ws)
            coords_w = torch.arange(self.ws)
            coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
            coords_flatten = torch.flatten(coords, 1)
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()
            relative_coords[:, :, 0] += self.ws - 1
            relative_coords[:, :, 1] += self.ws - 1
            relative_coords[:, :, 0] *= 2 * self.ws - 1
            relative_position_index = relative_coords.sum(-1)
            self.register_buffer("relative_position_index", relative_position_index)
            trunc_normal_(self.relative_position_bias_table, std=.02)

    def pad(self, x, ps):
        _, _, H, W = x.size()
        if W % ps != 0:
            x = F.pad(x, (0, ps - W % ps), mode='reflect')
        if H % ps != 0:
            x = F.pad(x, (0, 0, 0, ps - H % ps), mode='reflect')
        return x

    def forward(self, x):
        B, C, H, W = x.shape
        local = self.local2(x) + self.local1(x)

        x = self.pad(x, self.ws)
        B, C, Hp, Wp = x.shape
        qkv = self.qkv(x)
        q, k, v = rearrange(qkv, 'b (qkv h d) (hh ws1) (ww ws2) -> qkv (b hh ww) h (ws1 ws2) d',
                            h=self.num_heads, d=C//self.num_heads,
                            hh=Hp//self.ws, ww=Wp//self.ws,
                            qkv=3, ws1=self.ws, ws2=self.ws)

        dots = (q @ k.transpose(-2, -1)) * self.scale
        if self.relative_pos_embedding:
            relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
                self.ws * self.ws, self.ws * self.ws, -1)
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
            dots += relative_position_bias.unsqueeze(0)

        attn = dots.softmax(dim=-1)
        attn = attn @ v
        attn = rearrange(attn, '(b hh ww) h (ws1 ws2) d -> b (h d) (hh ws1) (ww ws2)',
                         h=self.num_heads, d=C//self.num_heads,
                         hh=Hp//self.ws, ww=Wp//self.ws, ws1=self.ws, ws2=self.ws)
        attn = attn[:, :, :H, :W]

        g = self.attn_x(F.pad(attn, pad=(0, 0, 0, 1), mode='reflect')) + \
            self.attn_y(F.pad(attn, pad=(0, 1, 0, 0), mode='reflect'))

        return g, local


class TriBlock(nn.Module):
    """
    Tri-branch GLTB extending UNetFormer's Block with a third state-space
    (CSMamba VSSBlock) branch in parallel to W-MHSA (g) and conv (l).

    Approach (a): GlobalLocalAttentionSplit returns (g, l) without internal
    sum or projection; the state branch produces s; the three branches are
    fused by a learned gated module (initialized to identity sum), then
    pad_out + proj + crop (the original GlobalLocalAttention tail) is
    applied, followed by the standard residual + MLP tail.

    fusion: 'mlp_gate'     -> TriBranchMLPGate
            'channel_attn' -> TriBranchChannelAttentionGate
            'attn_gate'    -> TriBranchAttentionGate

    Input/output shape: (B, C, H, W).
    """
    def __init__(self, dim=64, num_heads=8, mlp_ratio=4., qkv_bias=False,
                 drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.ReLU6, norm_layer=nn.BatchNorm2d, window_size=8,
                 fusion='mlp_gate'):
        super().__init__()
        self.fusion = fusion
        self.window_size = window_size
        self.norm1 = norm_layer(dim)
        self.attn = GlobalLocalAttentionSplit(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, window_size=window_size,
        )
        # Fresh copy of the projection that originally lived inside
        # GlobalLocalAttention. Applied AFTER the 3-way fused output.
        self.proj = SeparableConvBN(dim, dim, kernel_size=window_size)

        self.state_branch = VSSBlock(
            hidden_dim=dim,
            drop_path=drop_path,
            d_state=16,
            attn_drop_rate=attn_drop,
            layer=1,
        )

        # Learned gated fusion replacing the plain g + l + s sum. All three
        # variants are initialized so that fused == g + l + s at step 0.
        if fusion == 'mlp_gate':
            self.fuse = TriBranchMLPGate(dim=dim)
        elif fusion == 'channel_attn':
            self.fuse = TriBranchChannelAttentionGate(dim=dim)
        elif fusion == 'attn_gate':
            self.fuse = TriBranchAttentionGate(dim=dim)
        else:
            raise ValueError(
                f"Unknown fusion mode: {fusion!r} "
                f"(expected 'mlp_gate' | 'channel_attn' | 'attn_gate')"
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

        g, l = self.attn(normed)
        s = self._state_forward(normed)

        fused = self.fuse(g, l, s)

        # Replicate original GlobalLocalAttention.pad_out + proj + crop tail,
        # now applied once on the 3-way fused output.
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
                 num_classes=6,
                 fusion='mlp_gate'):
        super(TriDecoder, self).__init__()

        self.pre_conv = ConvBN(encoder_channels[-1], decode_channels, kernel_size=1)
        self.b4 = TriBlock(dim=decode_channels, num_heads=8, window_size=window_size, fusion=fusion)

        self.b3 = TriBlock(dim=decode_channels, num_heads=8, window_size=window_size, fusion=fusion)
        self.p3 = WF(encoder_channels[-2], decode_channels)

        self.b2 = TriBlock(dim=decode_channels, num_heads=8, window_size=window_size, fusion=fusion)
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


class TriGLFormer(nn.Module):
    def __init__(self,
                 decode_channels=64,
                 dropout=0.1,
                 backbone_name='swsl_resnet18',
                 pretrained=True,
                 window_size=8,
                 num_classes=6,
                 fusion='mlp_gate'
                 ):
        super().__init__()

        self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                          out_indices=(1, 2, 3, 4), pretrained=pretrained)
        encoder_channels = self.backbone.feature_info.channels()

        self.decoder = TriDecoder(encoder_channels, decode_channels, dropout, window_size, num_classes, fusion)

    def forward(self, x):
        h, w = x.size()[-2:]
        res1, res2, res3, res4 = self.backbone(x)
        if self.training:
            x, ah = self.decoder(res1, res2, res3, res4, h, w)
            return x, ah
        else:
            x = self.decoder(res1, res2, res3, res4, h, w)
            return x
