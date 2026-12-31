"""S-only RNA-Pro host adapter. Inject at L308, after template embedding, before MSA.
Call once per recycle on s_cur in the host gradient context. Original token indices only.
Use synchronize_activity after DDP backward and before branch clipping on each optimizer step.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from functools import lru_cache
import json, hashlib, re
import numpy as np
import torch
import torch.distributed as dist
from torch import nn

WEIGHT_SHA = '06b5b78b2fef3932ec459d32839b3aeef22c7e384373fbddc2ec608b296d6128'
DROP = 0.25
LR = 5e-5

def slot_dropped(tag, training, probability=DROP):
    if not 0 <= probability <= 1:
        raise ValueError('invalid dropout probability')
    seed = hashlib.sha256(f'{tag}|rnet2_drop'.encode()).digest()
    return bool(training and np.random.default_rng(int.from_bytes(seed[:16], 'little')).random() < probability)

def normalized(s):
    return re.sub('[^ACGU]', 'N', ''.join(s.upper().split()).replace('T','U'))

def key(s):
    return hashlib.sha256(s.encode('ascii')).hexdigest()

class RNet2CacheProvider:
    """Only decompress the per-residue array and length from old caches. No pair allocation."""
    def __init__(self, cache_dir, delta_dir, max_ram_items=4096):
        self.old = Path(cache_dir)
        self.delta = Path(delta_dir)
        self.manifest = json.loads((self.delta/'manifest.json').read_text())
        old_manifest = json.loads((self.old/'rnet2_cache_manifest.json').read_text())
        if (old_manifest['cache_version'] != 'RNET2_PER_CHAIN_W0_46_L1024_FP16_V1'
            or self.manifest['cache_version'] != 'RNET2_S_ONLY_W0_46_NODEC_V4'
            or any(m['weights_sha256'] != WEIGHT_SHA for m in (self.manifest,old_manifest))):
            raise ValueError('incompatible cache')
        self.items = {r['seq_sha256']:r for r in self.manifest['items']}
        if len(self.items) != self.manifest['n_chains'] or len(self.items) != len(self.manifest['items']):
            raise ValueError('duplicate or incomplete delta')
        self._load_chain = lru_cache(maxsize=max_ram_items)(self._read)

    def _read(self, seq):
        L = len(seq)
        h = key(seq)
        if not 1 <= L <= 1500:
            raise ValueError('invalid feature length')
        row = self.items.get(h)
        if row is None and L > 1024:
            raise KeyError(f'missing windowed feature {h}')
        p = (self.delta if row else self.old)/'chains'/f'{h}.npz'
        if row:
            with p.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != row['npz_sha256']:
                    raise ValueError(f'bad hash {h}')
        with np.load(p,allow_pickle=False) as data:
            a = data['s_rnet']
            if int(data['seq_len']) != L or a.shape != (L,384) or a.dtype != np.float16 or not np.isfinite(a).all():
                raise ValueError(f'bad single representation {h}')
            if row and (row['length'] != L or not np.array_equal(data['s_mask'],np.frombuffer(seq.encode(),dtype='S1') != b'N')):
                raise ValueError(f'mask mismatch {h}')
        a.setflags(write=False)
        return a

    def align(self, sequences, is_rna, asym_ids, entity_ids, label_seq_ids, *, dropped=False):
        """Map the post-crop centres to verified 1-based chain coordinates, masking all duplicates."""
        n = len(is_rna)
        if not (len(asym_ids)==len(entity_ids)==n and (label_seq_ids is None or len(label_seq_ids)==n)):
            raise ValueError('inconsistent centre arrays')
        x = np.zeros((n,384),np.float16)
        keep = np.zeros(n,bool)
        counter = Counter()
        by_entity = {}
        by_asym = {}
        coords = []
        freq = Counter()
        if not dropped:
            for t in np.flatnonzero(is_rna):
                eid = str(entity_ids[t])
                if eid not in by_entity:
                    by_entity[eid] = normalized(sequences.get(eid,'') or '')
                seq = by_entity[eid]
                if len(seq)>1500:
                    counter['overlen'] += 1
                    continue
                v = str(label_seq_ids[t]).strip() if label_seq_ids is not None else ''
                if not v.isascii() or not v.isdigit() or not 1 <= int(v) <= len(seq):
                    counter['unverified_pos'] += 1
                    continue
                aid, pos = int(asym_ids[t]), int(v)-1
                if by_asym.setdefault(aid,seq) != seq:
                    raise ValueError('mixed chain identity')
                coords.append((t,aid,pos))
                freq[aid,pos] += 1
        for t,aid,pos in coords:
            seq = by_asym[aid]
            if freq[aid,pos] != 1:
                counter['dup'] += 1
            elif seq[pos] not in 'ACGU':
                counter['unknown_base'] += 1
            else:
                x[t] = self._load_chain(seq)[pos]
                keep[t] = True
        return dict(has_rnet2=bool(keep.any()),s_rnet=torch.from_numpy(x),s_mask=torch.from_numpy(keep),
                    n_rna_tokens=int(np.count_nonzero(is_rna)),n_valid_tokens=int(keep.sum()),
                    dropped_by_slot_p=bool(dropped),
                    **{'n_masked_'+k:counter[k] for k in ('dup','overlen','unknown_base','unverified_pos')})

    def build_rnet2_cond(self,bioassembly_dict,*,domain,slot_seed_tag,crop_size,full_max_tokens,
                         training,rnp_interface_safe_crop,rnet2_drop_prob=DROP,forbidden_centers=None):
        from t001_dataset import crop_bioassembly_v2
        crop = crop_bioassembly_v2(bioassembly_dict,domain=domain,crop_size=crop_size,
                full_max_tokens=full_max_tokens,crop_seed_tag=f'{slot_seed_tag}|crop',training=training,
                forbidden_centers=forbidden_centers,rnp_interface_safe_crop=rnp_interface_safe_crop)
        centres = crop['atom_array'][crop['token_array'].get_annotation('centre_atom_index')]
        return self.align(bioassembly_dict.get('sequences',{}),centres.is_rna.astype(bool),centres.asym_id_int,
                centres.label_entity_id,getattr(centres,'label_seq_id',None),
                dropped=slot_dropped(slot_seed_tag,training,rnet2_drop_prob))

def pack_cond(cond,device):
    if cond is None or not cond['has_rnet2']:
        return None
    return {k:cond[k].to(device,non_blocking=True) for k in ('s_rnet','s_mask')}

class RNet2ResidualInjector(nn.Module):
    def __init__(self,init_seed=20261229):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            g = torch.Generator(device='cpu').manual_seed(int(init_seed))
            self.ff = nn.Sequential(nn.Linear(384,384,bias=False),nn.LayerNorm(384),nn.ReLU(),
                                    nn.Linear(384,384,bias=False),nn.LayerNorm(384))
            for m in self.ff:
                if isinstance(m,nn.Linear):
                    bound = (6/384)**.5
                    with torch.no_grad():
                        m.weight.uniform_(-bound,bound,generator=g)
            self.out = nn.Linear(384,384,bias=False)
            nn.init.zeros_(self.out.weight)
            self.logit = nn.Parameter(torch.zeros(384))

    def forward(self,x):
        return self.out(self.ff(x.float())) * (2*torch.sigmoid(self.logit))

class RNet2SOnlyBranch(nn.Module):
    def __init__(self,init_seed=20261229):
        super().__init__()
        self.rnet2_s_inj = RNet2ResidualInjector(init_seed)
    def trainable_param_groups(self,weight_decay=1e-4):
        return [dict(name='rnet2',params=list(self.parameters()),lr=LR,weight_decay=weight_decay)]
    def forward(self,base,cond=None,*,cycle=0,layer='L308',audit=None,max_ratio=None):
        if base.shape[-1] != 384:
            raise ValueError('expected host width 384')
        with torch.autocast(device_type=base.device.type,enabled=False):
            if cond is None:
                mask = torch.zeros(base.shape[:-1],dtype=torch.bool,device=base.device)
                anchor = self.rnet2_s_inj(base.new_zeros((1,384),dtype=torch.float32)).sum()*0
                delta = torch.zeros_like(base,dtype=torch.float32)+anchor
            else:
                x,mask = cond['s_rnet'],cond['s_mask']
                if mask.shape != base.shape[:-1] or x.shape != base.shape or mask.dtype != torch.bool:
                    raise ValueError('invalid single input')
                delta = self.rnet2_s_inj(x.masked_fill(~mask[...,None],0)).masked_fill(~mask[...,None],0)
            result = torch.where(mask[...,None],base+delta.to(base.dtype),base)
            if not torch.isfinite(result).all() or not torch.isfinite(delta).all():
                raise FloatingPointError(f'nonfinite residual, {layer} cycle {cycle}')
            if audit is not None or max_ratio is not None:
                with torch.no_grad():
                    denom = (mask.sum()*base.shape[-1]).clamp(min=1)
                    rms = lambda a: float((a.float().square().sum()/denom).sqrt())
                    host = rms(base.masked_fill(~mask[...,None],0))
                    residual = rms(delta)
                    ratio = residual/max(host,1e-12)
                    if audit is not None:
                        audit.append(dict(cycle=cycle,layer=layer,active=int(mask.sum()),host_rms=host,
                                          residual_rms=residual,ratio=ratio))
                    if not np.isfinite(ratio) or (max_ratio is not None and ratio>max_ratio):
                        raise FloatingPointError(f'residual RMS ratio {ratio}, {layer} cycle {cycle}')
            return result

def synchronize_activity(branch,local_active):
    """Once per optimizer step across all accumulated microbatches, after DDP reduction."""
    flag = torch.tensor(int(local_active),device=next(branch.parameters()).device,dtype=torch.long)
    if dist.is_initialized():
        dist.all_reduce(flag,op=dist.ReduceOp.SUM)
    if not flag.item():
        for p in branch.parameters():
            p.grad = None
        return False
    return True

@torch.no_grad()
def update_ema(branch,ema,decay,active):
    if active:
        for name,p in branch.named_parameters():
            ema[name].lerp_(p.detach(),1-decay)
