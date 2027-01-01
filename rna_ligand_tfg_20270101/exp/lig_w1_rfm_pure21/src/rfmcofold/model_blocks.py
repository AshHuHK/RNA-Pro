"""Historical network blocks recovered from RNA-coDIT/rnadit/model.py transcript excerpts.
The gap8 convolution mask is an explicit argument instead of a mutable pre-hook.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class ChannelNorm(nn.Module):
    """Per-pixel norm: unlike batch or instance norm it is independent of L and of padding."""

    def __init__(self, c: int, affine: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(c, elementwise_affine=affine)

    def forward(self, x):  # B C L L
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class PairConv(nn.Module):
    """Bottleneck residual 2D block; returns the residual increment."""

    def __init__(self, c: int, dilation: int, dropout: float, c_cond: int = 0):
        super().__init__()
        self.c_cond = c_cond
        self.norm = ChannelNorm(c, affine=c_cond == 0)
        self.conv1 = nn.Conv2d(c, c, 1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation)
        self.conv3 = nn.Conv2d(c, c, 1)
        self.drop = nn.Dropout2d(dropout)
        if c_cond:
            self.film = nn.Linear(c_cond, 2 * c)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)

    def forward(self, z: torch.Tensor, keep: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:  # B L L C
        x = self.norm(z.permute(0, 3, 1, 2))
        if self.c_cond:
            gamma, beta = self.film(cond)[:, :, None, None].chunk(2, dim=1)
            x = x * (1 + gamma) + beta
        x = F.gelu(self.conv1(x))
        x = x * (keep[:, None, :, None] & keep[:, None, None, :])
        x = F.gelu(self.conv2(x))
        x = self.drop(self.conv3(x))
        return x.permute(0, 2, 3, 1)


class PairBiasAttention(nn.Module):
    """Token self-attention with a bias per pair, after AF3's AttentionPairBias."""

    def __init__(self, c_s: int, c_z: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.head_dim = heads, c_s // heads
        self.qkv = nn.Linear(c_s, 3 * self.heads * self.head_dim, bias=False)
        self.bias_norm = nn.LayerNorm(c_z)
        self.bias = nn.Linear(c_z, heads, bias=False)
        self.out = nn.Linear(self.heads * self.head_dim, c_s, bias=False)
        self.dropout = dropout

    def forward(self, a: torch.Tensor, z: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        B, L, _ = a.shape
        q, k, v = self.qkv(a).view(B, L, 3, self.heads, self.head_dim).unbind(2)
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        bias = self.bias(self.bias_norm(z)).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~keep[:, None, None, :], float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
        return self.out(out.transpose(1, 2).reshape(B, L, -1))


class Transition(nn.Module):
    def __init__(self, c: int, factor: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.a = nn.Linear(c, factor * c)
        self.b = nn.Linear(c, factor * c)
        self.out = nn.Linear(factor * c, c)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        x = self.norm(x)
        return self.out(F.silu(self.a(x)) * self.b(x))


class OuterUpdate(nn.Module):
    def __init__(self, c_s: int, c_z: int, c_h: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(c_s)
        self.left = nn.Linear(c_s, c_h, bias=False)
        self.right = nn.Linear(c_s, c_h, bias=False)
        self.out = nn.Linear(c_h, c_z, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, s):
        s = self.norm(s)
        return self.out(self.left(s)[:, :, None, :] * self.right(s)[:, None, :, :])


class AdaLN(nn.Module):
    """AF3 Alg. 26: the condition sets both scale and shift of the normalised input.

    Both projections start at zero, as in AF3, so the block begins as
    0.5 * LayerNorm(a) and the condition only enters once it has been learned.
    """

    def __init__(self, c: int, c_cond: int):
        super().__init__()
        self.norm_a = nn.LayerNorm(c, elementwise_affine=False)
        self.norm_c = nn.LayerNorm(c_cond, bias=False)
        self.scale = nn.Linear(c_cond, c)
        self.shift = nn.Linear(c_cond, c, bias=False)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.zeros_(self.shift.weight)

    def forward(self, a, cond):
        cond = self.norm_c(cond)
        return torch.sigmoid(self.scale(cond)) * self.norm_a(a) + self.shift(cond)


class Gate(nn.Module):
    """Sigmoid output gate with AF3's -2 bias, so each block starts close to identity."""

    def __init__(self, c: int, c_cond: int):
        super().__init__()
        self.linear = nn.Linear(c_cond, c)
        nn.init.zeros_(self.linear.weight)
        nn.init.constant_(self.linear.bias, -2.0)

    def forward(self, x, cond):
        return torch.sigmoid(self.linear(cond)) * x


class TrunkBlock(nn.Module):
    def __init__(self, cfg, dilation: int):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.c_s)
        self.attn = PairBiasAttention(cfg.c_s, cfg.c_z, cfg.n_heads, cfg.dropout)
        self.trans = Transition(cfg.c_s)
        self.outer = OuterUpdate(cfg.c_s, cfg.c_z)
        self.conv = PairConv(cfg.c_z, dilation, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, s, z, keep):
        s = s + self.drop(self.attn(self.norm(s), z, keep))
        s = s + self.trans(s)
        z = z + self.outer(s)
        return s, z + self.conv(z, keep)


class DiTBlock(nn.Module):
    def __init__(self, cfg, dilation: int, c_cond: int):
        super().__init__()
        self.adaln_attn = AdaLN(cfg.c_s, c_cond)
        self.attn = PairBiasAttention(cfg.c_s, cfg.c_z, cfg.n_heads, cfg.dropout)
        self.gate_attn = Gate(cfg.c_s, c_cond)
        self.adaln_trans = AdaLN(cfg.c_s, c_cond)
        self.t_a = nn.Linear(cfg.c_s, 2 * cfg.c_s, bias=False)
        self.t_b = nn.Linear(cfg.c_s, 2 * cfg.c_s, bias=False)
        self.t_out = nn.Linear(2 * cfg.c_s, cfg.c_s, bias=False)
        self.gate_trans = Gate(cfg.c_s, c_cond)
        self.outer = OuterUpdate(cfg.c_s, cfg.c_z)
        self.conv = PairConv(cfg.c_z, dilation, cfg.dropout, c_cond=cfg.c_s)

    def forward(self, a, z, cond_tok, cond_global, keep):
        a = a + self.gate_attn(self.attn(self.adaln_attn(a, cond_tok), z, keep), cond_tok)
        x = self.adaln_trans(a, cond_tok)
        a = a + self.gate_trans(self.t_out(F.silu(self.t_a(x)) * self.t_b(x)), cond_tok)
        z = z + self.outer(a)
        return a, z + self.conv(z, keep, cond_global)


def fourier(t: torch.Tensor, c: int) -> torch.Tensor:
    """Fixed embedding of the undecided fraction. log-spaced so that the informative
    tail near 1 (nothing committed) is separated from t just below it."""
    freqs = torch.exp(torch.linspace(0.0, math.log(256.0), c // 2, device=t.device, dtype=t.dtype))
    x = t[:, None] * freqs * math.pi
    return torch.cat([x.sin(), x.cos()], dim=-1)
