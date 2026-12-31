"""Prediction-only P1b features and ranker. Independent GT metrics are computed after ranking."""
from contract import *
import __future__,ast,types
import numpy as np
import torch
from scipy.spatial import cKDTree
from protenix.model import sample_confidence as conf

W5=H/'node4090/w5_eval_v3_and_tfg_pack/eval_flagship_v3_j2.py'
W8=H/'node4090/w8_unified_scoring_pack/score_and_compare_v3_vs_native.py'
PH=H/'nodeA/diag_q1_le1500/q1b_physics_v3/physics_repair_v3_pure.py'
SOURCES={W5:'e474663a78ce328f6a052888531cca1f9f73615d163c06f28b9de44ab6d989be',
         W8:'3962eeed23564374f7c9772737a20d16da478a39df3c66691d5e709b6c9f85d9',
         PH:'0c3e5c4595f31b6f13f7620c57af16992707e34be0394965b85887bcb850251b'}

def isolated(path,names):
    check(sha(path)==SOURCES[path],'prediction source pin')
    body=[]
    for n in ast.parse(path.read_text()).body:
        if isinstance(n,ast.FunctionDef) and n.name in names:body.append(n)
        if path==W8 and isinstance(n,ast.AnnAssign) and getattr(n.target,'id',None)=='P1B_PREDIFACE_WEIGHTS':body.append(n)
    check({n.name for n in body if isinstance(n,ast.FunctionDef)}==set(names),'prediction API')
    ns=dict(torch=torch,np=np,conf=conf,cKDTree=cKDTree,InputRepairTopology=types.SimpleNamespace)
    exec(compile(ast.Module(body,type_ignores=[]),str(path),'exec',flags=__future__.annotations.compiler_flag),ns)
    return types.SimpleNamespace(**ns)
w5=isolated(W5,['extract_pred_side_anchor_indices_input_only','compute_pred_side_pae_plddt_4scalars'])
w8=isolated(W8,['_zscore_1d','score_p1b_prediface_rerank','compute_utility'])
ph=isolated(PH,['_union_find_components','extract_input_only_o3p_pairs_from_atom_array','extract_input_repair_topology_from_atom_array','find_active_nonbonded_pairs_kdtree'])
RULE=dict(version='W5_PAE4_W8_P1b_locked',sources={str(k):v for k,v in SOURCES.items()},weights=w8.P1B_PREDIFACE_WEIGHTS,
          normalization='per-target per-head per-budget z score with population std, zero below 1e-8',
          selection='max raw score, smallest stable candidate ID',data='prediction and topology only',iface='predicted 12A, nearest 32 fallback')

def anchors_and_topology(bio):
    a=w5.extract_pred_side_anchor_indices_input_only(bio)
    t=ph.extract_input_repair_topology_from_atom_array(bio['atom_array'])
    return dict(anchors={k:torch.from_numpy(v).clone(memory_format=torch.contiguous_format) if isinstance(v,np.ndarray)else v for k,v in a.items()},
        graph={k:torch.from_numpy(getattr(t,k)).clone(memory_format=torch.contiguous_format) for k in ('asym_id','res_id','ref_space_uid','covalent_o3p_pairs')},
        bonds={k:torch.tensor(sorted(getattr(t,k)),dtype=torch.int64).reshape(-1,2) for k in ('bonds_12_set','bonds_13_set')})

def geometry(x,topo):
    t=types.SimpleNamespace(**{k:v.cpu().numpy() for k,v in topo['graph'].items()},
        **{k:set(map(tuple,v.tolist()))for k,v in topo['bonds'].items()})
    o=t.covalent_o3p_pairs
    ans=[]
    for draw in x.cpu().numpy().astype(np.float64):
        p=ph.find_active_nonbonded_pairs_kdtree(draw,t,radius=2.)
        distances=lambda a:np.linalg.norm(draw[a[:,0]]-draw[a[:,1]],axis=-1)
        d,b=distances(p),distances(o)
        ans.append(dict(nb_clash_20=int((d<2).sum()),nb_clash_15=int((d<1.5).sum()),o3p_total=len(b),
                        o3p_bad_hard=int(((b<1.45)|(b>1.78)).sum()),o3p_bad_tight=int(((b<1.52)|(b>1.70)).sum())))
    return ans

@torch.no_grad()
def predictive(head,state,x,topo,contact,cfg):
    """This API accepts no experimental labels. Keep all per-draw predictions in original order."""
    from engine import call_head
    check(not head.training and bool(torch.isfinite(x).all()),'native predictions')
    f=state['input_feature_dict']
    a={k:v.cpu().numpy()if torch.is_tensor(v)else v for k,v in topo['anchors'].items()}
    check(len(f['ref_pos'])==len(a['atom_is_rna']) and a['n_tokens']==len(f['token_index']),'anchor layout')
    scalars={};pred={k:[]for k in ('pae','pde','plddt')}
    for i in range(len(x)):
        y=x[i:i+1]
        pl,pa,pd,_=call_head(head,state,y)
        check(all(bool(torch.isfinite(z).all())for z in (pl,pa,pd)),'head logits')
        extra=w5.compute_pred_side_pae_plddt_4scalars(pae_logits_b=pa,plddt_logits_b=pl,xyz_b=y,cfg=cfg,anchors=a)
        sm,_=conf.compute_full_data_and_summary(configs=cfg,pae_logits=pa,plddt_logits=pl,pde_logits=pd,
             contact_probs=contact,token_asym_id=f['asym_id'],token_has_frame=f['has_frame'],atom_coordinate=y,
             atom_to_token_idx=f['atom_to_token_idx'],atom_is_polymer=1-f['is_ligand'],N_recycle=10,
             interested_atom_mask=None,return_full_data=False,mol_id=None,elements_one_hot=None)
        vals={k:float(sm[0][k]) for k in ('ranking_score','ptm','iptm','gpde','plddt')}
        vals['ranking_scores']=vals.pop('ranking_score')
        present=extra.pop('pred_iface_pae_present')
        check(i==0 or present==scalars['pred_iface_pae_present'],'contact presence changed')
        scalars['pred_iface_pae_present']=present
        vals.update({k:float(z[0])for k,z in extra.items()})
        for k,v in vals.items():
            check(math.isfinite(v),'nonfinite scalar')
            scalars.setdefault(k,[]).append(v)
        for k,logits in [('pae',pa),('pde',pd),('plddt',pl)]:
            v=conf.logits_to_score(logits,**conf.get_bin_params(getattr(cfg.loss,k)))
            pred[k].append(v[0].cpu()*(100 if k=='plddt' else 1))
    return scalars,{k:torch.stack(v)for k,v in pred.items()}

def rank(scalars,geom,domain,n):
    check(n in (4,5) and len(geom)>=n,'budget')
    out={}
    for head in ('F','C'):
        s={k:v[:n] if isinstance(v,list)else v for k,v in scalars[head].items()}
        check(set(s)=={'pred_iface_pae_present','ranking_scores','iptm','ptm','gpde','plddt','rna_mean_plddt',
              'pred_iface_mean_pae','pred_iface_p25_pae','rna_prot_mean_pae'},'scalar schema')
        for k,v in s.items():
            if k=='pred_iface_pae_present':check(type(v)is bool,'mask')
            else:check(len(v)==n and all(type(z) is float and math.isfinite(z) for z in v),'draw values')
        check(domain!='RNA' or not s['pred_iface_pae_present'],'pure RNA interface')
        check(s['pred_iface_pae_present']==scalars['F']['pred_iface_pae_present'],'inconsistent interface')
        for arm,vals in [(head,s['ranking_scores']),(head+'P',w8.score_p1b_prediface_rerank(s,geom[:n],domain))]:
            check(len(vals)==n and np.isfinite(vals).all(),'ranking')
            order=sorted(range(n),key=lambda i:(-float(vals[i]),i))
            out[arm]=dict(scores=[float(v)for v in vals],order=order,selected=order[0],
                ties_at_top=sum(vals[i]==vals[order[0]] for i in range(n)).item() if isinstance(vals,np.ndarray) else sum(vals[i]==vals[order[0]] for i in range(n)))
    return out

def reliability(y,p,bins):
    y,p=(v.detach().cpu().numpy().astype(np.float64).reshape(-1)for v in (y,p))
    check(len(y)==len(p) and np.isfinite(y).all() and np.isfinite(p).all(),'reliability input')
    if not len(p):return dict(n=0,mae=None,bias=None,ece=None,bins=[])
    bucket=np.searchsorted(bins,p,side='right')
    parts=[];acc=0.
    for i in sorted(set(bucket.tolist())):
        m=bucket==i
        obs=float(y[m].mean());est=float(p[m].mean());n=int(m.sum())
        parts.append(dict(bin=int(i),n=n,observed=obs,predicted=est))
        acc+=n*abs(obs-est)
    delta=p-y
    return dict(n=len(y),mae=float(np.abs(delta).mean()),bias=float(delta.mean()),ece=acc/len(y),bins=parts,
                positive_bias=float(np.maximum(delta,0.).mean()),negative_bias=float(np.minimum(delta,0.).mean()))

@torch.no_grad()
def calibration(cfg,state,x,gt,preds):
    from engine import Losses
    from protenix.utils.torch_utils import cdist
    loss=Losses(cfg,x.device)
    f=state['input_feature_dict']
    g=gt['mask'].bool()
    l,w,den=loss.truth(f,gt,x)
    val=(w[0,:,0]>0).cpu()
    atom=(l/w.clamp_min(1.))[:,:,0].cpu()*100
    rna=f['is_rna'].bool()[g].cpu()
    pd_rep=f['distogram_rep_atom_mask'].bool()
    pd_true=cdist(gt['x'][pd_rep],gt['x'][pd_rep])
    pd_pred=cdist(x[:,pd_rep],x[:,pd_rep])
    pd_err=(pd_pred-pd_true).abs().cpu()
    pd_mask=(g[pd_rep,None]&g[pd_rep][None,:]).cpu()
    result={key:[] for key in preds}
    for i in range(len(x)):
        pa2,_,mask=loss.pa.calculate_label(pred_coordinate=x[i:i+1],true_coordinate=gt['x'],coordinate_mask=gt['mask'],
            frame_atom_index=f['frame_atom_index'],rep_atom_mask=f['pae_rep_atom_mask'],has_frame=f['has_frame'])
        pae_true=pa2[0][mask].clamp_min(0).sqrt().cpu()
        check(len(pae_true)==den['pae'] and int(pd_mask.sum())==den['pde'],'pair denominators')
        for key,y in preds.items():
            pl=y['plddt'][i,g.cpu()]
            pa=y['pae'][i,f['has_frame'].bool().cpu()][mask.cpu()]
            pd=y['pde'][i][pd_mask]
            near=val & (pl>=65)&(pl<75)
            result[key].append(dict(
                plddt=reliability(atom[i,val],pl[val],list(range(10,100,10))),
                rna_plddt=reliability(atom[i,val&rna],pl[val&rna],list(range(10,100,10))),
                plddt_65_75=reliability(atom[i,near],pl[near],[67.5,70.,72.5]),
                pae=reliability(pae_true,pa,[1,2,4,8,12,16,24,32]),
                pde=reliability(pd_err[i][pd_mask],pd,[1,2,4,8,12,16,24,32]),
                resolved=den['plddt'],no_neighbor=den['plddt_no_neighbors'],total=den['resolved']))
    return result

@torch.no_grad()
def quality(state,x,gt,domain):
    """Resolved, directed all-atom lDDT. Nucleic neighbor radius 30 A, others 15 A."""
    f=state['input_feature_dict'];g=gt['mask'].bool()
    obs=gt['x'][g];cand=x[:,g]
    r,p,nuc=f['is_rna'][g].bool(),f['is_protein'][g].bool(),(f['is_rna'][g].bool()|f['is_dna'][g].bool())
    check(bool(torch.isfinite(obs).all()),'truth')
    idx=torch.arange(len(obs),device=obs.device)
    counts={k:torch.zeros((),device=x.device,dtype=torch.long)for k in ['rna','protein','iface','complex']}
    hits={k:torch.zeros((len(x),),device=x.device,dtype=torch.long)for k in counts}
    for start in range(0,len(obs),128):
        a=slice(start,start+128)
        d=torch.cdist(obs[a],obs,compute_mode='donot_use_mm_for_euclid_dist')
        diff=(torch.cdist(cand[:,a],cand,compute_mode='donot_use_mm_for_euclid_dist')-d).abs()
        values=sum((diff<z).int()for z in (.5,1.,2.,4.))
        close=(d<torch.where(nuc,30.,15.)) & (idx[a,None]!=idx[None,:])
        masks=dict(complex=close,rna=close&r[a,None]&r[None],protein=close&p[a,None]&p[None],
                   iface=close&((p[a,None]&r[None])|(r[a,None]&p[None])))
        for k,mask in masks.items():
            counts[k]+=mask.sum()
            hits[k]+=(values*mask).sum((-1,-2))
    ans=[]
    for i in range(len(x)):
        m={k:float(hits[k][i])/(4*int(counts[k])) if counts[k] else None for k in counts}
        m['utility']=w8.compute_utility(domain,m['rna'],m['iface'])
        check(m['utility'] is not None,'no RNA geometry reference. Retain target and stop the comparison')
        ans.append(m)
    return ans
