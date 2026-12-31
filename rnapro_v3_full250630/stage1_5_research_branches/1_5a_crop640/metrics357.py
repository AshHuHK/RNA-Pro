from datetime import date
import json
class NotEligible:
    def __init__(self, dates):
        self.allowed=frozenset(k.lower() for k,v in dates.items() if v is not None and v<=date(2025,6,30))
        assert self.allowed
    def __contains__(self,pdb):return pdb.lower() not in self.allowed

def prefilter_from_public_dates(root):
    from p2_assembly_dataset import _parse_strict_iso_date
    dates=json.loads((root/'common/release_date_cache.json').read_text())
    return NotEligible({k:_parse_strict_iso_date(v.get("release_date","") if isinstance(v,dict) else v) for k,v in dates.items()})

def grad_vector(ps):
    import torch
    return torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad.detach()).float().reshape(-1) for p in ps])

def capture(model,ema,opt,names):
    pmap=dict(model.named_parameters())
    def clone(t):return t.detach().cpu().clone()
    return {'live':{n:clone(pmap[n]) for n in names},
        'ema':{n:clone(ema[n]) for n in names},
        'adamw':{n+'/'+k:clone(v) for n in names for k,v in opt.state.get(pmap[n],{}).items()}}

def compare(before,after):
    import torch
    result={}
    for k in before:
        a,b=before[k],after[k]
        result[k]={'tensors_before':len(a),'tensors_after':len(b),
           'exact':a.keys()==b.keys() and all(torch.equal(a[i],b[i]) for i in a),
           'max_abs_diff':max(((b[i]-a[i]).abs().max().item() for i in a.keys()&b.keys()),default=0.0)}
    return result

def audit_branch(model,ema,opt,names,before,active,decay,device):
    import torch
    after=capture(model,ema,opt,names)
    out=compare(before,after)
    # Repeat the EMA update on the saved pre-step value to distinguish a skipped
    # update from a decay toward unchanged live weights.
    err=0.
    with torch.no_grad():
        for n in names:
            reference=before['ema'][n].to(device)
            if active:reference.mul_(decay).add_(after['live'][n].to(device),alpha=1.-decay)
            err=max(err,float((reference-ema[n]).abs().max().item()))
            assert torch.equal(reference,ema[n]) and torch.isfinite(ema[n]).all()
    for v in after['adamw'].values():assert torch.isfinite(v).all()
    out['ema_reference']=dict(update=active,decay=decay,max_abs_error=err)
    return out
