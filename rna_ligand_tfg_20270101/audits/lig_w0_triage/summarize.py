"""Unit of inference = family. All best-of-K values here are descriptive post hoc upper bounds."""
from lig_eval_core import *
from lock import guard,seeds,arms,models
from statistics import mean
from itertools import product
def avg(q,key):
    v=[float(r[key]) for r in q if r.get(key) is not None]
    return mean(v) if v else None
def tab(q,keys):
    return {k:avg(q,k) for k in keys}
def grouped(q,*names):
    result={}
    for r in q:result.setdefault(tuple(r[n] for n in names),[]).append(r)
    return result.items()
def choose(q):
    assert len(q)==3 and {r['rank'] for r in q}=={1,2,3} and {r['seed'] for r in q}==set(seeds)
    top=min(q,key=lambda v:v['rank'])
    oracle=min(q,key=lambda v:(v['lrms'],v['rank']))
    valid=[v for v in q if v['valid']]
    feasible=[v for v in q if v['safe']]
    safe=min(feasible,key=lambda v:(v['lrms'],v['rank'])) if feasible else None
    return top,oracle,safe,dict(
          best_seed=oracle['seed'],best_lrms=oracle['lrms'],best_rank=oracle['rank'],best_geo2=oracle['geo2'],best_geo4=oracle['geo4'],
          best_pli=oracle['pli'],best_safe=oracle['safe'],best_pose_valid=oracle['valid'],
          best_safe_seed=safe['seed'] if safe else None,best_safe_lrms=safe['lrms'] if safe else None,
          any_safe=bool(feasible),any_valid=bool(valid),n_geo2=sum(v['geo2'] for v in q),
          n_valid=len(valid),n_safe=len(feasible),n_D=sum(v['D'] for v in q),
          C=oracle['geo2'] and not top['geo2'],C_valid_gap=bool(valid) and not top['valid'],
          C_rank_after_safety=bool(valid) and not min(feasible,key=lambda v:v['rank'])['valid'])
basic='geo2 geo4 safe safe_noion valid valid_noion valid4 lrms lrms_chain c1 pocket_c1 center_dist pli lddt30 ligand_contact_f1 cww_f1 nc17_f1 fr_cww_f1 fr_nc17_f1 rna_cww_f1 rna_nc17_f1 full15 full20 noion15 noion20 missing_link short_link break_link bond_bad tetra_fail chemistry pb_pass stereo_ok pb_noion probe_ok clashscore A A_geom A_2D B D'.split()
diagnoses='A A_geom A_2D low_cww low_nc17 B C C_valid_gap C_rank_after_safety D'.split()
counters='geo2 geo4 valid valid4 valid_noion safe safe_noion chemistry pb_pass stereo_ok pb_complete probe_ok rna_ok geometry_noion geometry_full'.split()
clash=[a+b for a in ['rr','rl','ll','ri','li','ii','full','noion'] for b in ['15','20']]
errors=clash+'missing_link short_link break_link bond_bad tetra_fail sugar1 sugar2 sugar3 sugar4 lig_chiral_fail lig_ez_fail'.split()
gaps='best_lrms best_geo2 best_geo4 best_pose_valid any_safe any_valid C C_valid_gap C_rank_after_safety'.split()
delta='lrms lrms_chain c1 pocket_c1 pli lddt30 ligand_contact_f1 cww_f1 nc17_f1 geo2 geo4 valid safe full15 full20 noion15 noion20 chemistry'.split()
def summary(q,selection):
    z=dict(selection=selection,n=len(q))
    cols=counters+('best_geo2 best_geo4 best_pose_valid any_safe any_valid'.split()+diagnoses if selection=='top1' else ['A','A_2D','A_geom','B','D'])
    for k in cols:z[k]=sum(int(r[k]) for r in q)
    for k in errors:z[k]=sum(r[k] for r in q);z[k+'_poses']=sum(r[k]>0 for r in q)
    for k in ['lrms','lrms_chain','pli','lddt30','c1','pocket_c1','cww_f1','nc17_f1','clashscore']:
        z[k+'_avg']=avg(q,k);z[k+'_n']=sum(r.get(k) is not None for r in q)
    fail=collections.Counter(t for r in q for t in r['pb_failed'])
    z['pb_reason']=dict(fail)
    if selection=='top1':
        for k in diagnoses+['valid','geo2','any_valid','any_safe','best_geo2']:
            z[k+'_targets']=','.join(r['target'] for r in q if r[k])
        z['d2_families']=len({r['family'] for r in q if r['C_valid_gap']})
        z['d2_space_ok']=z['C_valid_gap']>=2 and z['d2_families']>=2
        z['B_only']=sum(r['B'] and not r['A_2D'] for r in q)
        z['A_and_B']=sum(r['A'] and r['B'] for r in q)
    return z
def sensitivity(families,names):
    samples=[]
    for (base,arm,selection),group in grouped(families,'base','arm','selection'):
        assert len(group)==8
        for drop in [None,*[r['family'] for r in group]]:
            sub=[r for r in group if r['family']!=drop]
            cols=names+(gaps if selection=='top1' else [])
            samples.append(dict(base=base,arm=arm,selection=selection,drop=drop or 'none',
                        omitted_id=next((r['target'] for r in group if r['family']==drop),''),nfam=len(sub),**tab(sub,cols)))
    return samples
def paired(v,selection):
    out=[]
    fields=['base','target','family']+(['seed'] if selection=='same_seed' else [])
    for key,q in grouped(v,*fields):
        a,b=sorted(q,key=lambda r:r['arm'])
        assert [a['arm'],b['arm']]==arms
        m=dict(zip(fields,key))
        d={'d_'+k:b[k]-a[k] if a[k] is not None and b[k] is not None else None for k in delta}
        caution=(d['d_c1']>=2 or d['d_lddt30']<=-.10)
        out.append(dict(**m,selection=selection,control=m['target'] in ('7E9I','8Q6N'),seed_L0=a['seed'],seed_MG=b['seed'],
              L0=a['lrms'],MG=b['lrms'],L0_valid=a['valid'],MG_valid=b['valid'],warning=caution,**d))
    return out
def triage(rs,emit):
    assert len({r['family'] for r in rs})==8 and len(rs)==96
    tops=[];best=[];safest=[]
    for (b,t,arm),q in grouped(rs,'base','target','arm'):
        v,w,s,meta=choose(q);tops.append(dict(**v,**meta));best.append(w)
        if s:safest.append(s)
    assert len(tops)==32
    emit('top1',tops);emit('best3_geometric',best)
    selection={'top1':tops,'best_geometric':best,'all_seeds':rs}
    totals=[];families=[];byseed=[]
    for mode,group in selection.items():
        for (b,arm),q in grouped(group,'base','arm'):
            for sub in [q,[r for r in q if r['target']!='8U5J']]:
                totals.append(dict(base=b,arm=arm,omit_8U5J=len(sub)<len(q),**summary(sub,mode)))
        for (b,arm,family),q in grouped(group,'base','arm','family'):
            assert len({r['target'] for r in q})==1
            cols=basic+(gaps if mode=='top1' else [])
            families.append(dict(base=b,arm=arm,family=family,target=q[0]['target'],selection=mode,n=len(q),
                            **tab(q,cols)))
    for (base,arm,seed),q in grouped(rs,'base','arm','seed'):byseed.append(dict(base=base,arm=arm,seed=seed,**summary(q,'one_seed')))
    emit('by_seed',byseed);emit('panel',totals);emit('family',families);emit('sensitivity',sensitivity(families,basic))
    emit('types',[{k:r[k] for k in 'base target family arm seed geo2 valid lrms pocket_c1 cww_f1 cww_true nc17_f1 nc17_true best_lrms any_valid'.split()+diagnoses} for r in tops])
    changes=paired(rs,'same_seed')+paired(tops,'top1');emit('E_changes',changes)
    cols=['d_'+k for k in delta];per=[];overall=[]
    for (b,mode,t),q in grouped(changes,'base','selection','target'):
        per.append(dict(base=b,selection=mode,target=t,family=q[0]['family'],control=q[0]['control'],n=len(q),n_warning=sum(r['warning'] for r in q),
                    n_L_better=sum(r['d_lrms']<0 for r in q),**tab(q,cols)))
    for (b,mode),q in grouped(per,'base','selection'):
        for label,subset in [('all',q),('control',[r for r in q if r['control']]),('recorded_ion',[r for r in q if not r['control']]),
                             ('omit_8U5J',[r for r in q if r['target']!='8U5J'])]:
            overall.append(dict(base=b,selection=mode,subset=label,n=len(subset),n_warning=sum(r['n_warning'] for r in subset),
                            n_L_better=sum(r['d_lrms']<0 for r in subset),**tab(subset,cols)))
    emit('E_per_target',per);emit('E_groups',overall)
    control=[r for r in changes if r['control'] and r['warning']]
    print('WARN Mg vs L0 in negative controls',[(r['base'],r['target'],r.get('seed','ranked'),r['d_c1'],r['d_lddt30']) for r in control])
    for t in totals:
        if t['omit_8U5J'] or t['selection']!='top1':continue
        print(*(t[k] for k in ['base','arm','geo2','valid','any_valid','A','B','C','C_valid_gap','D','d2_space_ok']))
    print('96 scored. upper bound across 32 groups, safe candidate available:',len(safest))
if __name__=='__main__':
    guard(D,'methods.sha256');guard(D,'ranking.sha256');triage(load(D/'seeds.json'),out)
