"""RFMcoFold discrete-completion network, reconstructed from the archived model and manuscript."""
from contextlib import nullcontext
from dataclasses import dataclass
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .features import RESIDUE, PAIR
from .model_blocks import TrunkBlock, DiTBlock, fourier
from .model_state import State


@dataclass
class ModelConfig:
    c_s: int = 384
    c_z: int = 96
    n_heads: int = 12
    n_trunk: int = 8
    n_dit: int = 6
    triangle_rank: int = 32
    triangle_at: tuple = (4, 8)
    dropout: float = 0.25
    emb_dropout: float = 0.10
    grad_ckpt: bool = True
    hint_trunk: bool = False
    thermo_gate: bool = False
    recycle_trunk: bool = False

    def __post_init__(self):
        if self.n_heads < 1 or self.c_s % self.n_heads or self.c_s % 2:
            raise ValueError("c_s must be even and divisible by n_heads")
        if any(i < 1 or i > self.n_trunk for i in self.triangle_at):
            raise ValueError("triangle_at is one-based; each block must exist")
        if self.hint_trunk and self.recycle_trunk:
            raise ValueError("Choose the archived hard/loop/partner projections or the portable eight-channel projection")


class TriangleMultiplication(nn.Module):
    def __init__(self, width, rank, incoming):
        super().__init__()
        self.incoming = incoming
        self.norm = nn.LayerNorm(width)
        self.left = nn.Linear(width, rank)
        self.right = nn.Linear(width, rank)
        self.left_gate = nn.Linear(width, rank)
        self.right_gate = nn.Linear(width, rank)
        self.out_norm = nn.LayerNorm(rank)
        self.out_gate = nn.Linear(width, width)
        self.out = nn.Linear(rank, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, keep):
        x = self.norm(z)
        mask = (keep[:, :, None] & keep[:, None, :])[..., None]
        left = self.left(x) * self.left_gate(x).sigmoid() * mask
        right = self.right(x) * self.right_gate(x).sigmoid() * mask
        equation = "bkic,bkjc->bijc" if self.incoming else "bikc,bjkc->bijc"
        shared = torch.einsum(equation, left, right)
        return self.out(self.out_norm(shared)) * self.out_gate(x).sigmoid() * mask


class Triangles(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.outgoing = TriangleMultiplication(width, rank, False)
        self.incoming = TriangleMultiplication(width, rank, True)

    def forward(self, z, keep):
        return self.outgoing(z, keep) + self.incoming(z, keep)


class FeatureAdapter(nn.Module):
    def __init__(self, source, target):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(source, target), nn.GELU(), nn.Linear(target, target))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)


def structure_projection(channels, width):
    """Bias-free projection used in the November 30 and December 1 partial branches."""
    net = nn.Sequential(nn.Linear(channels, 32, bias=False), nn.SiLU(),
                        nn.Linear(32, width, bias=False))
    nn.init.zeros_(net[-1].weight)
    return net


class RFMcoFold(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        cfg = self.cfg
        s, z = cfg.c_s, cfg.c_z
        self.emb_proj = nn.Linear(1280, s)
        self.emb_norm = nn.LayerNorm(1280)
        self.emb_drop = nn.Dropout(cfg.emb_dropout)
        self.nt_embed = nn.Embedding(5, s)
        self.z_i = nn.Linear(s, z, bias=False)
        self.z_j = nn.Linear(s, z, bias=False)
        self.relpos = nn.Module()
        self.relpos.embed = nn.Embedding(49, z)
        self.pair_type = nn.Embedding(7, z)
        self.adapters = nn.Module()
        self.adapters.residue = nn.ModuleDict({k: FeatureAdapter(v, s) for k, v in RESIDUE.items() if k != "emb"})
        self.adapters.pair = nn.ModuleDict({k: FeatureAdapter(v, z) for k, v in PAIR.items()})
        self.trunk = nn.ModuleList(TrunkBlock(cfg, 2**(i%4)) for i in range(cfg.n_trunk))
        self.study_pair_blocks = nn.ModuleDict({str(i-1): Triangles(z, cfg.triangle_rank) for i in cfg.triangle_at})
        self.t_embed = nn.Sequential(nn.Linear(s, s), nn.SiLU(), nn.Linear(s, s))
        self.state_embed = nn.Embedding(3, s)
        self.state_pair = nn.Linear(4, z)
        self.state_i = nn.Linear(s, z, bias=False)
        self.state_j = nn.Linear(s, z, bias=False)
        self.cond_z = nn.Linear(z, z)
        self.dit = nn.ModuleList(DiTBlock(cfg, 2**(i%4), s) for i in range(cfg.n_dit))
        self.a_norm = nn.LayerNorm(s)
        self.z_norm = nn.LayerNorm(z)
        self.pair_head = nn.Sequential(nn.Linear(z, z), nn.GELU(), nn.Linear(z, 1))
        self.unpaired_head = nn.Sequential(nn.Linear(s, s), nn.GELU(), nn.Linear(s, 1))
        if cfg.thermo_gate:
            self.thermo = nn.ModuleDict({key: nn.Sequential(nn.Linear(dim,16), nn.GELU(), nn.Linear(16,out))
                                        for key,dim,out in (("gate",10,1),("prob",1,z),("descriptor",10,z))})
            for key in ("prob","descriptor"):
                nn.init.zeros_(self.thermo[key][-1].weight)
                nn.init.zeros_(self.thermo[key][-1].bias)
            nn.init.zeros_(self.thermo["gate"][-1].bias)
        if cfg.hint_trunk:
            self.hint_projection = nn.Linear(8, z, bias=False)
            nn.init.zeros_(self.hint_projection.weight)
        if cfg.recycle_trunk:
            self.hard_projection = structure_projection(4, z)
            self.recycle_projection = structure_projection(1, z)
            self.loop_projection = structure_projection(4, z)
            self.partner_projection = structure_projection(3, z)

    def _block(self, block, *args):
        if self.cfg.grad_ckpt and self.training and torch.is_grad_enabled():
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def condition(self, layout, feature_values, feature_masks, hint_channels=None, *,
                  prompt_fields=None, previous=None):
        keep = layout.valid[None]
        pixels = (keep[:, :, None] & keep[:, None, :])[..., None]
        token = self.nt_embed(layout.tokens)
        emb = self.emb_proj(self.emb_drop(self.emb_norm(feature_values["emb"])))
        s = (token + emb * feature_masks["emb"][:, None])[None]
        table = self.relpos.embed.weight
        tied = torch.cat((table[:45], table[45:47].mean(0).expand(2,-1), table[47:49].mean(0).expand(2,-1)))
        z = self.z_i(s)[:, :, None] + self.z_j(s)[:, None, :]
        z = z + self.pair_type(layout.pair_type) + tied[layout.relpos]
        for k, ad in self.adapters.residue.items():
            if feature_masks[k].any():
                s = s + ad.proj(feature_values[k]) * feature_masks[k][..., None]
        for k, ad in self.adapters.pair.items():
            if feature_masks[k].any():
                z = z + ad.proj(feature_values[k]) * feature_masks[k][..., None]
        if self.cfg.thermo_gate:
            if "inter_thermo" not in feature_values:
                raise ValueError("This checkpoint needs the dimer BPP and ten descriptor channels")
            delta = torch.zeros_like(z)
            for ix, jx, prob, desc in feature_values["inter_thermo"]:
                block = self.thermo["gate"](desc).sigmoid() * self.thermo["prob"](prob)
                block = block + self.thermo["descriptor"](desc)
                delta[:, ix, jx] = block
                delta[:, jx, ix] = block.transpose(0,1)
            z = z + delta
        if self.cfg.hint_trunk and hint_channels is not None:
            z = z + self.hint_projection(hint_channels)
        if self.cfg.recycle_trunk:
            for name, field in (prompt_fields or {}).items():
                projection = getattr(self, name + "_projection")
                z = z + projection(field).to(z.dtype) * pixels
            if previous is not None:
                z = z + self.recycle_projection(previous[..., None]).to(z.dtype) * pixels
        for index, block in enumerate(self.trunk):
            s, z = self._block(block, s, z, keep)
            if str(index) in self.study_pair_blocks:
                z = z + self._block(self.study_pair_blocks[str(index)], z, keep)
            z = z * pixels
        return s, z, keep, pixels

    def forward(self, cached, state):
        return self._decode(cached, state.features())

    def _decode(self, cached, feats):
        s, z, keep, pixels = cached
        tok = self.state_embed(feats["token"])
        t = self.t_embed(fourier(feats["undecided_fraction"], self.cfg.c_s))
        ctx = s + t[:, None]
        a = s + tok
        z = self.cond_z(z) + self.state_pair(feats["pair"].to(z.dtype))
        z = z + self.state_i(tok)[:, :, None] + self.state_j(tok)[:, None, :]
        for block in self.dit:
            a, z = self._block(block, a, z, ctx, t, keep)
            z = z * pixels
        pair = self.pair_head(self.z_norm(z)).squeeze(-1)
        pair = (pair + pair.transpose(1, 2)) * 0.5
        single = self.unpaired_head(self.a_norm(a)).squeeze(-1)
        return pair[0].float(), single[0].float()

    def read_recycled(self, layout, values, masks, prompt_fields, remaining, depth):
        """Repeat the complete shared trunk and empty-state decoder.

        `remaining` is the sequence-legal domain after applying public hard
        constraints. Only the soft feedback uses this restricted normalizer.
        Returned logits precede the constraint so that given-prompt adherence,
        hidden-target loss and conditioned matching may use their own domains.
        """
        if not self.cfg.recycle_trunk:
            raise ValueError("Full-trunk recycling requires ModelConfig(recycle_trunk=True)")
        if type(depth) is not int or not 1 <= depth <= 4:
            raise ValueError("Supported partial recycle read depths are 1 through 4")
        if (remaining.shape != layout.domain.shape or remaining.dtype != torch.bool
                or not torch.equal(remaining, remaining.T) or (remaining & ~layout.domain).any()):
            raise ValueError("remaining must be a symmetric subset of the sequence-legal domain")
        width = {"hard": 4, "loop": 4, "partner": 3}
        for name, field in (prompt_fields or {}).items():
            if name not in width or tuple(field.shape) != (*remaining.shape, width[name]):
                raise ValueError(f"Invalid public pair field {name!r}")
        empty = State.empty(layout).features()
        previous = None
        for read in range(1, depth + 1):
            with (nullcontext() if read == depth else torch.no_grad()):
                cached = self.condition(layout, values, masks, prompt_fields=prompt_fields, previous=previous)
                pair, single = self._decode(cached, empty)
                if read < depth:
                    choices = torch.cat((single[:, None], pair.masked_fill(~remaining, -torch.inf)), dim=-1)
                    row = choices.log_softmax(-1)[:, 1:]
                    previous = ((row + row.T) * 0.5).exp().masked_fill(~remaining, 0.).detach()
                    del cached
        return pair, single
