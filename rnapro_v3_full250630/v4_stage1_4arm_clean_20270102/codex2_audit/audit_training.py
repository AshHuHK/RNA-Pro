"""Follow the production step dispatcher with CPU tensors and instrumented model boundaries."""
import ast
import math
from unittest.mock import patch

import torch
from scipy.special import ndtr

from audit_common import ROOT, key, need, read, reject


def micro_example(m, arm):
    from protenix.model.loss import DistogramLoss
    from protenix.model.modules.head import DistogramHead
    import audit_math
    z = audit_math.sample(37,"mixed")
    gen = torch.Generator().manual_seed(911)
    host = torch.nn.Module()
    host.distogram_head = DistogramHead()
    with torch.no_grad():
        for p in host.parameters():
            p.copy_(torch.randn(p.shape,generator=gen)*.01)
    y, valid = z.y, z.valid
    x = (y[None]+torch.randn(8,len(y),3,generator=gen)*.75).requires_grad_()
    sigma = torch.linspace(2.,32.,8)
    pair = torch.randn(len(y),len(y),128,generator=gen,requires_grad=True)
    feat = dict(is_rna=z.r,is_protein=z.p,is_dna=z.dna,is_ligand=z.lig,
                distogram_rep_atom_mask=torch.ones(len(y),dtype=torch.bool))
    sites=dict(asym_id=(1+z.p.long()),orig_res_id=3*torch.arange(len(y)),c1_mask=(z.r&valid))
    pack = dict(gt=y,mask=valid.float(),ifd=feat,meta={"slot_idx":0},physical=sites)
    sl = dict(trunk_seed=415,diff_seed=714,stream="main",slot_sha256=key(0),n_cycle=3,loss_multiplier=.25)
    def trunk(h,f,n):
        need(n==3 and h is host,"wrong trunk")
        f["_v4_depths"] = [1]*n
        return f,torch.ones(1),torch.zeros(1),pair
    def diffuse(h,f,inp,s,a,b,c,d):
        need(a is pair and d==714,"pair or diffusion seed changed")
        return x.detach(),x,sigma
    ce = DistogramLoss(min_bin=2.3125,max_bin=21.6875,no_bins=64,eps=1e-6)
    with patch.object(m,"trunk",trunk),patch.object(m,"diffuse",diffuse):
        row = m.micro(host,ce,torch.device("cpu"),arm,sl,pack,True)
    need(row["weight"]==.25 and all(math.isfinite(v) and v>0 for v in row["grad_norm"].values()),
         "zero component in production micro")
    extra=row.get("advanced",{}).get("interface",0.)
    need(abs(row["total"]-4*(row["mse"]+row["sl"])-.03*row["ce"]-.5*extra)<1.e-5,"micro loss formula")
    if arm=="FRONTIER_TOPO":
        need(extra>0 and row["grad_norm"]["interface_x"]>0,"interface not recorded")
    if arm=="SIGMA_MULTISCALE":
        need(row["advanced"]["transfer"]>0,"coarse replacement missing")
    if hasattr(m,"distance_loss"):
        truth=m.distance_loss(arm,ce,host.distogram_head(pair),y,valid.float(),
                              feat["distogram_rep_atom_mask"],feat)[0]
    else:
        truth=ce(host.distogram_head(pair),y,valid.float(),feat["distogram_rep_atom_mask"])
    grad = torch.autograd.grad(.25*.03*truth,pair)[0]
    need(torch.equal(grad,pair.grad),"distogram disconnected from final pair or wrong loss multiplier")
    return dict(common=row["common_sha256"],ce=row["ce"],components=row["grad_norm"])


def audit(four=False):
    import train_ddp as m
    from audit_baseline import FOUR
    need(m.MAX_RESERVED==(65 if four else 68)*1024**3,"memory limit")
    tape = read(ROOT/"data_v4_2500"/"schedule.json")
    rank = [m.sequence(tape,r) for r in (0,1)]
    if four:
        plan=m.virtual_sequence(tape)
        expected=[[] for _ in range(2502)]
        for s in tape["slots"]+tape["onehop_slots"]:
            expected[s["step"]].append(s)
        need(expected==plan,"virtual order")
        for t,b in enumerate(plan[1:2501],1):
            need(m.virtual_cursor(b)==[[s["slot_idx"] for s in rank[j][t]] for j in (0,1)],"cursor")
            need(abs(sum(s["loss_multiplier"] for s in b)-2.)<1.e-12,"rank weights")
    for t in range(1,2501):
        block = rank[0][t]+rank[1][t]
        need(sum(s["stream"]=="main" for s in block)==8 and len({s["pdb_id"] for s in block})==len(block)
             and all(s["step"]==t for s in block), "production rank tape")
    for sl in tape["slots"][::701]:
        seed = sl["diff_seed"]
        x = m.Noise(seed)((8,),torch.device("cpu"))
        need(torch.equal(x,m.Noise(seed)((8,),torch.device("cpu"))),"noise seed")
        prob = ndtr(((x.double()/16).log().numpy()+1.2)/1.5)
        need(sorted(int(t*8) for t in prob)==list(range(8)),"noise distribution")
    reject(lambda:m.Noise(413)((7,),torch.device("cpu")), "wrong diffusion batch")
    tree = ast.parse((ROOT/"train_ddp.py").read_text())
    fn = {v.name:v for v in tree.body if isinstance(v,ast.FunctionDef)}
    calls = [v for v in ast.walk(fn["diffuse"]) if isinstance(v,ast.Call)
             and ast.unparse(v.func).endswith("sample_diffusion_training")]
    need(len(calls)==1, "expected one diffusion call site")
    kw = {v.arg:ast.unparse(v.value) for v in calls[0].keywords}
    need((kw["N_sample"],kw["diffusion_chunk_size"],kw["use_conditioning"])==("8","2","True"),"diffusion contract")
    x = {arm:micro_example(m,arm) for arm in (FOUR if four else FOUR[:2])}
    need(len(set(q["common"] for q in x.values()))==1,"common forward drift")
    need(x["NATIVE"]["common"]==x["BALANCED"]["common"] and
         x["NATIVE"]["ce"]==x["BALANCED"]["ce"],"common input or distance head differs")
    return x


def fingerprint():
    tree = ast.parse((ROOT/"train_ddp.py").read_text())
    return key({n.name:ast.dump(n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))
                and n.name in {"sequence","diffuse","micro","Noise","component_norm","move"}})

