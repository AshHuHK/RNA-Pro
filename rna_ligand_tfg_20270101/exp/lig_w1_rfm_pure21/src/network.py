"""Batched gap-8 empty-state RFMcoFold and an oriented Leontis-Westhof head."""
from pathlib import Path
import os,sys,math,hashlib,json,base64
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from rfmcofold.layout import make_layout
from rfmcofold.model import ModelConfig,RFMcoFold
from rfmcofold.model_blocks import fourier,PairConv
from offline import W
LW='cWW tWW cWH cHW tWH tHW cWS cSW tWS tSW cHH tHH cHS cSH tHS tSH cSS tSS'.split()
REV=[LW.index(c+a+b) for c,b,a in LW]
assert [REV[z] for z in REV]==list(range(18))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def lines(p):return list(map(json.loads,p.open()))
def write(p,x):
    with p.open('x') as f:json.dump(x,f,sort_keys=True,allow_nan=False,ensure_ascii=False)
def verify(p):
    for row in (p/'SHA256SUMS').read_text().splitlines():
        h,s=row.split('  ',1);q=(p/s).resolve();assert q.is_relative_to(p) and sha(q)==h,q
    return sha(p/'SHA256SUMS')
def phys(row):
    raw=base64.b64decode(row['data']);assert hashlib.sha256(raw).hexdigest()==row['sha']
    z=torch.from_numpy(np.frombuffer(raw,'<f4').copy());n=math.isqrt(len(z));z=z.reshape(n,n)
    assert (z>=0).all() and (z<=1).all() and torch.equal(z,z.T) and not z.diagonal().any()
    return z
def fields(row,bp,targets=None):
    seqs=row['seq']
    g=make_layout([{'id':str(j),'sequence':s} for j,s in enumerate(seqs)],device='cpu')
    at=g.valid.nonzero(as_tuple=True)[0];L=len(g.valid)
    assert int(len(at))==sum(map(len,seqs))==len(bp)
    bpp=torch.zeros(L,L);bpp[at[:,None],at[None,:]]=bp
    q=dict(nt=g.tokens,mask=g.valid,pos=g.relpos,kind=g.pair_type,domain=g.domain,p=bpp)
    if targets is not None:
        assert targets['sha']==row['sha_cif'] and targets['id']==row['id']
        known=torch.zeros(L,dtype=torch.bool);known[at[targets['valid']]]=True
        assert not (known & g.tokens.eq(4)).any()
        usable=(known[:,None]&known[None,:])&~torch.eye(L,dtype=torch.bool)
        y=torch.zeros((L,L,18),dtype=torch.uint8)
        for which in ('rna','fr','joint'):
            for i,j,k in targets[which]:
                assert i<j and usable[at[i],at[j]]
                h=LW.index(k)
                v=2 if which=='joint' else 1
                y[at[i],at[j],h]=y[at[j],at[i],REV[h]]=v
        q.update(y=y,use=usable)
    return q,at
def batch(items,device):
    n=len(items);nmax=max(len(r['nt']) for r in items);l=((nmax+7)//8)*8
    result={}
    for key,x in items[0].items():
        t=torch.full((n,l)+(() if x.ndim==1 else (l,)+tuple(x.shape[2:])),4 if key=='nt' else 0,dtype=x.dtype)
        for j,row in enumerate(items):
            h=len(row[key])
            if x.ndim==1:t[j,:h]=row[key]
            else:t[j,:h,:h]=row[key]
        result[key]=t.to(device,non_blocking=True)
    return result
class Pure(nn.Module):
    def __init__(self):
        super().__init__()
        cfg=ModelConfig(c_s=96,c_z=48,n_heads=4,n_trunk=4,n_dit=2,triangle_rank=12,triangle_at=(3,),dropout=.15,grad_ckpt=False)
        self.net=n=RFMcoFold(cfg)
        # Remove every pretrained-feature entry point. nt_embed is a randomly initialized one-hot projection.
        for name in ('emb_proj','emb_norm','emb_drop','adapters'):delattr(n,name)
        self.bpp=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,48,bias=False))
        self.pair_nt=nn.Embedding(25,48)
        self.motif=nn.ModuleList([PairConv(48,r,.12) for r in (1,2,1)])
        self.oriented=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,64),nn.GELU(),nn.Linear(64,18))
        self.register_buffer('transpose_lw',torch.tensor(REV,dtype=torch.long),persistent=False)
        self.register_buffer('freq',fourier(torch.ones(1),96),persistent=False)
        self.register_buffer('shift',torch.tensor([0.]+[-5.]*17),persistent=False)
    def forward(self,q,thermal):
        n=self.net;valid=q['mask'];both=valid[:,None,:]&valid[:,:,None];pix=both[...,None]
        nt=q['nt'];dom=q['domain']
        s=n.nt_embed(nt);p=q['p'] if thermal else torch.zeros_like(q['p'])
        left=p.amax(-1,keepdim=True).expand_as(p);right=left.transpose(1,2)
        thermo=torch.stack([p,p.sqrt(),left,right,left*right,torch.log1p(p*100.)*.2],-1)
        r=n.relpos.embed.weight
        table=torch.cat([r[:45],r[45:47].mean(0).expand(2,-1),r[47:49].mean(0).expand(2,-1)])
        z=n.z_i(s)[:,:,None]+n.z_j(s)[:,None,:]+n.pair_type(q['kind'])+F.embedding(q['pos'],table)
        z=(z+self.pair_nt(5*nt[:,:,None]+nt[:,None,:])+self.bpp(thermo))*pix
        for i,layer in enumerate(n.trunk):
            s,z=layer(s,z,valid)
            if str(i) in n.study_pair_blocks:z=z+n.study_pair_blocks[str(i)](z,valid)
            z=z*pix
        # Empty-state decoding (no native partner, coordinate, or teacher hint).
        status=(~(valid & dom.any(-1))).long()
        tok=n.state_embed(status)
        state=torch.stack([torch.zeros_like(dom),dom,torch.zeros_like(dom),both],-1).float()
        t=n.t_embed(self.freq.expand(len(nt),-1))
        a=s+tok
        z=(n.cond_z(z)+n.state_pair(state)+n.state_i(tok)[:,:,None]+n.state_j(tok)[:,None,:])*pix
        for layer in n.dit:
            a,z=layer(a,z,s+t[:,None],t,valid)
            z=z*pix
        zn=n.z_norm(z)
        raw=n.pair_head(zn).squeeze(-1)
        score=.5*(raw+raw.transpose(1,2))+2.0*dom.float()+5.*p-2.
        single=n.unpaired_head(n.a_norm(a)).squeeze(-1)
        for conv in self.motif:z=(z+conv(z,valid))*pix
        raw18=self.oriented(z)
        sym=(raw18+raw18.transpose(1,2).index_select(-1,self.transpose_lw))*.5
        logits=sym+self.shift
        cww=score+logits[...,0]
        return cww,single,logits[...,1:]
def probabilities(output,q):
    cw,s,nc=output;L=cw.shape[-1]
    pairs=(q['mask'][:,None,:]&q['mask'][:,:,None])&~torch.eye(L,device=cw.device,dtype=torch.bool)[None]
    score=cw.masked_fill(~pairs,-1.e4)
    row=torch.cat([s[...,None],score],-1).log_softmax(-1)[...,1:]
    cww=(.5*(row+row.transpose(1,2))).exp()*pairs
    return torch.cat([cww[...,None],torch.sigmoid(nc)*pairs[...,None]],-1)
def objective(out,q):
    c,s,n=out;soft=q['y'].float()
    y=torch.where(soft>1,1.,soft*.32)
    yc=y[...,0];yn=y[...,1:]
    mask=q['use'];active=mask.any(-1).float()
    # Normalize supervision among partners and the unpaired token.
    total=yc.sum(-1,keepdim=True)
    soft_target=torch.cat([(1-total).clamp_min(0),yc],-1)/total.clamp_min(1.)
    logp=torch.cat([s[...,None],c.masked_fill(~mask,-1.e4)],-1).log_softmax(-1)
    ce=-(logp*soft_target).sum(-1)
    row=((ce*active).sum(-1)/active.sum(-1).clamp_min(1.)).mean()
    # Class-aware losses over all named bases. Empty positions are still retained in the record.
    def loss(score,label,m):
        p=score.sigmoid()
        pos=F.softplus(-score)*label*m
        neg=F.softplus(score)*(1-label)*m*p.detach()
        count=(label*m).sum().clamp_min(1)
        return (pos.sum()+neg.sum())/count
    binary=loss(c-2.,yc,mask)
    nc=loss(n,yn,mask[...,None])
    any_nc=loss(torch.logsumexp(n,-1),yn.amax(-1),mask)
    return row+.12*binary+.40*nc+.12*any_nc
