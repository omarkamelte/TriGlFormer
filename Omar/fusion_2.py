import torch
import torch.nn as nn
import torch.nn.functional as F



class TriBranchChannelAttentionGate(nn.Module):
    """
    Drop-in replacement for:
        fused = g + l + s

    This version uses a stronger SE-style channel attention gate.
    It sees descriptors from the three branches together, then produces
    branch-specific channel weights.

    Initial behavior:
        fused = g + l + s
    """

    def __init__(self, dim, reduction=4):
        super().__init__()

        hidden = max(dim // reduction, 16)

        # Squeeze/excitation-style channel interaction
        self.squeeze = nn.Conv2d(3 * dim, hidden, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.excite = nn.Conv2d(hidden, 3 * dim, kernel_size=1, bias=True)

        # Optional channel mixing before excitation.
        # Depthwise 1x1 is effectively per-channel scaling over hidden channels,
        # cheap and stable.
        self.hidden_mix = nn.Conv2d(hidden, hidden, kernel_size=1, bias=True)

        # Start exactly as sum
        nn.init.zeros_(self.excite.weight)
        nn.init.zeros_(self.excite.bias)

    def forward(self, g, l, s):
        assert g.shape == l.shape == s.shape, (
            f"Expected same shapes, got g={g.shape}, l={l.shape}, s={s.shape}"
        )

        B, C, H, W = g.shape

        # Branch-specific pooling
        dg = F.adaptive_avg_pool2d(g, 1)

        dl = (
            F.adaptive_avg_pool2d(l, 1)
            + F.adaptive_max_pool2d(l, 1)
        )

        ds = F.adaptive_avg_pool2d(s, 1)

        desc = torch.cat([dg, dl, ds], dim=1)       # B, 3C, 1, 1

        z = self.squeeze(desc)                      # B, hidden, 1, 1
        z = self.act(z)
        z = self.hidden_mix(z)
        z = self.act(z)

        logits = self.excite(z)                     # B, 3C, 1, 1
        logits = logits.view(B, 3, C, 1, 1)

        # Independent channel gates, not softmax.
        # Initial = 1.
        weights = 2.0 * torch.sigmoid(logits)

        wg = weights[:, 0]
        wl = weights[:, 1]
        ws = weights[:, 2]

        fused = wg * g + wl * l + ws * s
        return fused

class TriBranchMLPGate(nn.Module):
    """
    Drop-in replacement for:
        fused = g + l + s

    Branch descriptors:
        g: avg pooling
        l: avg + max pooling
        s: avg pooling

    Output starts exactly as:
        fused = g + l + s
    """

    def __init__(self, dim, reduction=4):
        super().__init__()

        hidden = max(dim // reduction, 16)

        self.gate = nn.Sequential(
            nn.Conv2d(3 * dim, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, 3 * dim, kernel_size=1, bias=True),
        )

        # Make initial logits = 0
        # 2 * sigmoid(0) = 1
        # Therefore initial fusion = g + l + s
        last = self.gate[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, g, l, s):
        assert g.shape == l.shape == s.shape, (
            f"Expected same shapes, got g={g.shape}, l={l.shape}, s={s.shape}"
        )

        B, C, H, W = g.shape

        # Global branch descriptor
        dg = F.adaptive_avg_pool2d(g, 1)

        # Local branch descriptor: avg + max is safer for small objects
        dl = (
            F.adaptive_avg_pool2d(l, 1)
            + F.adaptive_max_pool2d(l, 1)
        )

        # Mamba/state branch descriptor
        ds = F.adaptive_avg_pool2d(s, 1)

        desc = torch.cat([dg, dl, ds], dim=1)      # B, 3C, 1, 1

        logits = self.gate(desc)                   # B, 3C, 1, 1
        logits = logits.view(B, 3, C, 1, 1)        # B, 3, C, 1, 1

        weights = 2.0 * torch.sigmoid(logits)      # initial = 1

        wg = weights[:, 0]                         # B, C, 1, 1
        wl = weights[:, 1]
        ws = weights[:, 2]

        fused = wg * g + wl * l + ws * s
        return fused


class TriBranchAttentionGate(nn.Module):
    """
    Drop-in replacement for:
        fused = g + l + s

    It builds 3 branch tokens:
        token 0 = global descriptor
        token 1 = local descriptor
        token 2 = mamba/state descriptor

    Then performs self-attention over the 3 branches
    and produces channel-wise independent weights.

    Initial behavior:
        fused = g + l + s
    """

    def __init__(self, dim, reduction=4, attn_dim=None):
        super().__init__()
        self.dim = dim

        if attn_dim is None:
            attn_dim = max(dim // reduction, 16)

        self.norm = nn.LayerNorm(dim)

        self.q = nn.Linear(dim, attn_dim, bias=True)
        self.k = nn.Linear(dim, attn_dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)

        self.out = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            nn.GELU()
            
        )

        # Final branch-to-channel logits
        self.to_logits = nn.Linear(dim, dim, bias=True)

        # Critical initialization:
        # make logits initially zero
        # 2 * sigmoid(0) = 1
        nn.init.zeros_(self.to_logits.weight)
        nn.init.zeros_(self.to_logits.bias)

        self.scale = attn_dim ** -0.5

    def forward(self, g, l, s):
        assert g.shape == l.shape == s.shape, (
            f"Expected same shapes, got g={g.shape}, l={l.shape}, s={s.shape}"
        )

        B, C, H, W = g.shape

        # Branch-specific descriptors
        dg = F.adaptive_avg_pool2d(g, 1).flatten(1)  # B, C

        dl = (
            F.adaptive_avg_pool2d(l, 1)
            + F.adaptive_max_pool2d(l, 1)
        ).flatten(1)                                 # B, C

        ds = F.adaptive_avg_pool2d(s, 1).flatten(1)  # B, C

        # Branch tokens: B, 3, C
        tokens = torch.stack([dg, dl, ds], dim=1)

        normed = self.norm(tokens)                   # B, 3, C

        q = self.q(normed)                           # B, 3, A
        k = self.k(normed)                           # B, 3, A
        v = self.v(normed)                           # B, 3, C

        attn = torch.softmax(
            torch.matmul(q, k.transpose(-2, -1)) * self.scale,
            dim=-1
        )                                           # B, 3, 3

        branch_context = tokens + torch.matmul(attn, v)  # B, 3, C  (residual)

        branch_context = self.out(branch_context)    # B, 3, C

        logits = self.to_logits(branch_context)      # B, 3, C

        # Independent weights.
        # initial = 1 for each branch/channel
        weights = 2.0 * torch.sigmoid(logits)        # B, 3, C

        wg = weights[:, 0].view(B, C, 1, 1)
        wl = weights[:, 1].view(B, C, 1, 1)
        ws = weights[:, 2].view(B, C, 1, 1)

        fused = wg * g + wl * l + ws * s
        return fused