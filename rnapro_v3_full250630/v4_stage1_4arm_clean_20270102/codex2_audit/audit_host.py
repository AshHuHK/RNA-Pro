"""Native host and distance-head checks on CPU only."""
import io
import hashlib
from collections import Counter

import torch
import torch.nn.functional as F
from audit_common import RAW, checked, key, need, reject


def check_query(host):
    n = 17
    main = torch.arange(n).view(-1,1).expand(n,5)
    values = dict(msa=main, has_deletion=(main!=0).long(), deletion_value=main*3)
    dim = {k:-2 for k in values}
    feat = dict(values, v4_true_query=main[0].clone(), _v4_depths=[])
    reject(lambda:host.sample_query(dict(feat,has_deletion=main+40),dim), "query with deletions")
    reject(lambda:host.sample_query(values,dim), "missing query identity")
    bad = dict(feat,msa=main.roll(1,0))
    reject(lambda:host.sample_query(bad,dim), "non-query row zero")
    reject(lambda:host.sample_query(dict(feat,deletion_value=main[:-1]),dim), "misaligned MSA")
    sizes = set()
    for seed in range(64):
        torch.random.default_generator.manual_seed(seed)
        expected = min(int(torch.randint(1,n+1,(1,)).item()),11)
        torch.random.default_generator.manual_seed(seed)
        y = host.sample_query(feat,dim,cutoff=11)
        need(feat["_v4_depths"][-1]==expected,"sampled depth missing")
        idx = y["msa"][:,0]
        need(len(idx)==expected and int(idx[0])==0 and len(idx.unique())==len(idx), "query order or count")
        need(all(torch.equal(y[k],values[k][idx]) for k in values), "MSA features desynchronized")
        sizes.add(expected)
    need(1 in sizes and 11 in sizes,"single row and cutoff coverage")
    return sorted(sizes)


def freeze(model):
    h = hashlib.sha256()
    params = {k:p for k,p in model.named_parameters() if not p.requires_grad}
    params.update(dict(model.named_buffers()))
    for k,w in sorted(params.items()):
        h.update(k.encode())
        h.update(repr((tuple(w.shape),str(w.dtype))).encode())
        h.update(w.detach().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def head_update(head, ce, opt):
    torch.random.default_generator.manual_seed(415)
    old = {k:v.detach().clone() for k,v in head.named_parameters()}
    ema = {k:v.clone() for k,v in old.items()}
    x = torch.randn(19,19,128,requires_grad=True)
    y = 6*torch.randn(19,3)
    r = torch.ones(19)
    r[4] = 0
    matrix = head(x)
    labels = torch.bucketize(torch.cdist(y,y),torch.linspace(2.3125,21.6875,63))
    valid = r[:,None]*r[None,:]
    gt = (F.cross_entropy(matrix.permute(2,0,1).unsqueeze(0), labels[None],
                          reduction="none")[0]*valid).sum()/(valid.sum()+1.e-6)
    score = ce(logits=matrix,true_coordinate=y,coordinate_mask=r,rep_atom_mask=torch.ones(19,dtype=torch.bool))
    need(torch.isfinite(score) and abs(gt.item()-score.item()) < 2.e-6, "CE or diagonal")
    (.03*score).backward()
    need(x.grad is not None and x.grad.norm()>0 and torch.isfinite(x.grad).all(), "CE cut from trunk")
    for name,p in head.named_parameters():
        need(p.grad is not None and p.grad.norm()>0 and torch.isfinite(p.grad).all(), "head gradient "+name)
    gn = torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        for k,p in head.named_parameters():
            ema[k].lerp_(p,1.-2./11.)
            need(not torch.equal(old[k],p) and not torch.equal(old[k],ema[k])
                 and opt.state[p]["step"].item()==1, "optimizer or EMA skipped "+k)
    f = io.BytesIO()
    torch.save((head.state_dict(),ema,opt.state_dict()),f)
    f.seek(0)
    restored, shadows, state = torch.load(f,map_location="cpu",weights_only=True)
    need(all(torch.equal(restored[k],p) and torch.equal(shadows[k],ema[k])
             for k,p in head.named_parameters()), "head save roundtrip")
    need(all(torch.equal(v["exp_avg"],state["state"][k]["exp_avg"]) for k,v in opt.state_dict()["state"].items()),
         "AdamW moment roundtrip")
    return dict(loss=score.item(),grad=gn.item(),z_grad=x.grad.norm().item())


def model_check(root, fast=False):
    import host
    from protenix.model.modules import pairformer
    need(host.RAW.resolve()==root.resolve(), "RAW path differs")
    checked(root,RAW)
    query = check_query(host)
    torch.random.default_generator.manual_seed(415)
    # Fast reruns may omit the random initializer that is immediately discarded
    # by strict RAW loading. All resulting parameters are compared bit for bit.
    from contextlib import nullcontext
    from unittest.mock import patch
    from protenix.model.triangular import layers
    with (patch.object(layers.truncnorm, "rvs", side_effect=lambda *a, **k: __import__("numpy").zeros(k["size"]))
          if fast else nullcontext()):
        model,ce = host.build(torch.device("cpu"))
    need(pairformer.sample_msa_feature_dict_random_without_replacement is host.sample_query,
         "MSA row guard not installed")
    need(not torch.cuda.is_initialized(), "GPU initialized")
    raw = {k.removeprefix("module."):v for k,v in
           torch.load(root,map_location="cpu",weights_only=True,mmap=True)["model"].items()}
    live = model.state_dict()
    need(live.keys()==raw.keys() and all(torch.equal(live[k],raw[k]) for k in live), "RAW parameter parity")
    del raw, live
    counts = Counter()
    eligible = {}
    for k,p in model.named_parameters():
        prefix = k.split(".",1)[0]
        train = prefix in ("msa_module","pairformer_stack","distogram_head","diffusion_module")
        train = train and "fourier_embedding" not in k
        need(train==p.requires_grad and p.device.type=="cpu","unfreeze mismatch "+k)
        if train:
            counts[prefix] += p.numel()
            eligible[k] = p
    need(counts==dict(msa_module=3001024,pairformer_stack=147400704,diffusion_module=203257073,
                      distogram_head=8256), "parameter counts")
    for name in counts:
        need(getattr(model,name).training, name+" in eval mode")
    for name in ("input_embedder","template_embedder","confidence_head"):
        need(not getattr(model,name).training, name+" in train mode")
    groups = host.groups(model)
    need([g["name"] for g in groups]==["host","distogram_head"], "optimizer groups")
    for g in groups:
        desired = {id(p) for k,p in eligible.items() if k.startswith("distogram_head.")==(g["name"]=="distogram_head")}
        need({id(p) for p in g["params"]}==desired and len(g["params"])==len(desired),"group membership")
    frozen = freeze(model)
    candidate = host.frozen_digest(model)
    opt = torch.optim.AdamW(groups,lr=2.e-7,betas=(.9,.999),eps=1.e-8,weight_decay=1.e-4)
    update = head_update(model.distogram_head,ce,opt)
    need(frozen==freeze(model) and host.frozen_digest(model)==candidate, "frozen drift after update")
    p = next(model.confidence_head.parameters())
    with torch.no_grad():
        old = p.detach().clone()
        p.reshape(-1)[0] += 1.
        need(host.frozen_digest(model)!=candidate, "frozen fingerprint insensitive")
        p.copy_(old)
    p.requires_grad_(True)
    reject(lambda:host.groups(model), "extra trainable parameter")
    p.requires_grad_(False)
    need(freeze(model)==frozen,"frozen rollback")
    return dict(skip_discarded_random_init=fast, sha=RAW, trainable=dict(counts), optimizer_groups=2, head=update, frozen=frozen,
                candidate_frozen=candidate, query_sizes=query)

