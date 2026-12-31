"""Optional, review-only v4 checks for the signed §349 keep8515/§350 inputs.
Install beside teacher351.json. It validates training lineage in the checkpoint contract.
Record the actual final checkpoint digests in a separately approved ledger before consumption.
"""
import json,hashlib,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent
def require(v,why):
    if not v:raise ValueError(why)
def digest(b):return hashlib.sha256(b).hexdigest()
def objhash(o):return digest(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def filehash(p):
    with Path(p).open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def reference():
    b=(ROOT/'teacher351.json').read_bytes()
    require(digest(b)=='6579bbd265911c578f962c59e35e3d58048cac80e9abce92b2c923a2581b0217','teacher pins')
    return json.loads(b)
def check_source(teacher,ck,fit,fidx,folds,*,catalog=None,full_manifest=None):
    table=reference()
    pin=table['teachers'][teacher]
    require(filehash(folds)==table['folds'] and filehash(fidx)==table['feature_index'],'fold/index identity')
    if catalog is not None:require(filehash(catalog)==table['catalog'],'catalog identity')
    if full_manifest is not None:require(filehash(full_manifest)==table['teachers']['full']['raw'],'eval manifest identity')
    c=ck['contract']
    expect=24000 if teacher=='full' else 14000
    require(c['version']=='RFMcoFold-v4-nomsa-L1024' and c['mode']=='T3' and c['max_layout_len']==1024,'teacher format')
    require(c['msa_policy']=='PHYSICALLY_DISABLED_ZERO_MSA_V4' and c['steps']==ck['step']==expect,'teacher final step and policy')
    require(c['manifest_id_digest']==pin['ids'] and c['n_rows']==pin['size'],'teacher training rows')
    require(objhash(fit)==c['fit_sha256']==objhash(c['fit']) and fit['manifest_sha256']==pin['digest'],'wrong thermo or training source')
    if 'fit_sha256' in pin:require(c['fit_sha256']==pin['fit_sha256'],'fit identity')
    return pin['digest']
def exact_bindings(bindings,expected_route):
    want={k:t for k,t in expected_route.items() if t!='OFF'}
    require(set(bindings)==set(want),'eligible PDB set differs from OOF bindings')
    for k,t in want.items():
        b=bindings[k]
        require(b['pdb_id']==k and b['mode']=='oof' and b['teacher']==t,'OOF route '+k)
    return len(want)
def check_npz(z,b):
    require(all(str(z[k].item())==b[k] for k in ['pdb_id','teacher','model_sha256','window_mode']),'wrong NPZ identity')
    require(z['msa_policy'].item()=='PHYSICALLY_DISABLED_ZERO_MSA_V4' and z['version'].item()=='250630.v4_nomsa','NPZ policy')
    temp=float(b['temp_T'])
    require(1<=temp<=4 and np.float32(temp)==z['temp_T'].item(),'temperature')
    lens=list(map(int,b['target_chain_lengths']))
    asym=list(map(int,b['target_asym_id_ints']))
    require(len(lens)==len(asym)==len(set(asym))==len(b['target_chain_shas']) and min(lens)>0,'chain lengths')
    names=['A'+str(x)for x in asym]
    require(b['src_indices_in_target_order']==list(range(len(names))) and names==b['target_chain_order']==json.loads(z['chain_order'].item()),'v4 chain order')
    require(b['target_chain_shas']==json.loads(z['chain_shas'].item()),'v4 chain sha')
    expected=[[a,pos]for a,n in zip(names,lens)for pos in range(1,n+1)]
    require(json.loads(z['residue_map'].item())==expected,'v4 map')
    n=sum(lens);L=n+8*(len(lens)-1)
    require(1<=L<=1500 and b['window_mode']==('full'if L<=1024 else 'window_1024_512_right'),'length tier')
    starts=[0]if L<=1024 else [0,L-1024]
    coords=np.arange(n)+8*np.repeat(np.arange(len(lens)),lens)
    bits=sum((((coords>=s)&(coords<s+1024)).astype(np.uint8)<<i)for i,s in enumerate(starts))
    valid=(bits[:,None]&bits[None,:])!=0
    np.fill_diagonal(valid,False)
    require(starts==b['window_starts']==z['window_starts'].tolist() and np.array_equal(z['window_bits'],bits),'window placement')
    require(z['rfm_valid'].dtype==np.bool_ and np.array_equal(valid,z['rfm_valid']),'window mask')
    a=z['rfm_pair']
    require(a.shape==(n,n,24) and np.isfinite(a).all() and not a[~valid,:20].any(),'pair payload')
def monitored_metrics(y,logits,layout,row,greedy):
    """Micro NLL on known rows. Secondary F1 on joint observed edges only."""
    import torch
    from losses_250630 import visible,supervised_domain
    require(y.ndim==2 and y.shape[0]==1 and y.shape[1]==len(logits),'one-state calibration only')
    y=y[0];mask=y!=-100
    idx=mask.nonzero(as_tuple=True)[0]
    if not len(idx):return None
    require(torch.isfinite(logits[idx,y[idx]]).all().item(),'nonfinite target')
    q=logits.softmax(-1)
    pair=q[:,1:]
    p=(pair*pair.T).sqrt().detach().cpu().numpy()
    _,obs=visible(layout,row)
    dom=(supervised_domain(layout,row)&obs&mask[:,None]&mask[None,:]).cpu().numpy()
    pred=greedy(p,dom,thr=0.5)
    gold={(i,j)for i,j in layout.edges(row['graphs'][0]['pairs']) if dom[i,j]}
    return logits[mask].detach().cpu(),y[mask].detach().cpu(),pred,gold
