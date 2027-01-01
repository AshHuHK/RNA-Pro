from base82 import *
from itertools import groupby,product
A0='raw';A1='v4_allh';A2='v42_allh';A3='v42_rnp';O='openmm'
S=D/'tables'
def avg(vals):return statistics.mean(vals) if vals else None
def med(vals):return statistics.median(vals) if vals else None
def high(vals):return max(vals) if vals else None
def total(vals):return sum(vals) if vals else None
def project(r,field):
    if field=='valid2':return r.get('valid') if r.get('pb_pass') is not None else None
    if field=='valid_rings':return r.get('valid') if 'safe_path' in r else None
    if field=='pp0':return r.get('safe') and not r['pp_all20'] if 'pp_all20' in r else None
    return r.get(field)
SUM='safe safe_narrow safe_plus_pp pp0 safe_path ext_safe_path safe_rings valid_rings hits safe_hits Jrev_path Jswap_path cycles unmasked_rings false_paths valid2 valid4 pb_pass rr15 rr20 rp15 rp20 pp15 pp20 pp_all15 pp_all20 pp_new15 pp_new20 pp_lost20 nb15 nb20 full15 full20 rl20 ll20 ri20 ii20 sugar1 sugar2 sugar3 sugar4 flipped tetra_fail bond_bad missing_link link_missing link_short link_break break_link short_link narrow outside_narrow link_bad probe_clashes p_moved outside_allowed eligible p_bond_new_bad p_chi_bad energy_rise tp2 tp3'.split()
MEAN='r30 i15 p15 c15 fnat full_fnat fnat_reverse fnat_shift c1 ca dock_c1 lddt30 core_c1 lrms pli mg_f1_2 mg_f1_3 mg_safe_f1_2 all_f1_2 clashscore'.split()
MAX='max_r p_max bb_max bb_cb_max p_bond_delta p_plane_delta'.split()
SCORE='safe safe_plus_pp safe_narrow safe_path valid2 pb_pass probe_clashes r30 i15 fnat pli c1 core_c1 lrms lddt30'.split()
def subset(d,key):
    return [project(z,key) for z in d if project(z,key) is not None]
def groups(rows,selector=None):
    panels=sorted(set(x['panel'] for x in rows))
    for pn in panels:
        a=[r for r in rows if r['panel']==pn]
        choices=[('all',a)]
        if len({r['base'] for r in a})>1:
            choices.extend((v,[r for r in a if r['base']==v]) for v in ('v2','v1def'))
        if pn=='RNP':
            choices.extend([('compact',[r for r in a if r['name']<='rx03']),('long',[r for r in a if r['name']>'rx03']),('drop8P7B',[r for r in a if r['target']!='8P7B'])])
        if pn=='D2':
            choices.extend((v,[r for r in a if r['arm']==v]) for v in ('RNA','RNA_MG2'))
        if pn in ['PostGuard','PreRegression']:choices.extend((v,[r for r in a if r['arm']==v]) for v in ('RNA','K2'))
        for v in sorted(set(q['target'] for q in a)):choices.append(('target_'+v,[r for r in a if r['target']==v]))
        for label,g in choices:
            for rank in ('all','top1'):
                ss=[r for r in g if rank=='all' or r.get('rank')==1]
                if not ss:continue
                yield pn,label,rank,ss
def sums(rows):
    results=[]
    for pn,label,rank,vs in groups(rows):
        where={ (w['key'],w['mode']):w for w in vs}
        modes=[m for m in [A0,O,A1,A2,A3] if any(w['mode']==m for w in vs)]
        for mode in modes:
            q=[w for w in vs if w['mode']==mode];n=len(q);assert n==len(vs)//len(modes)
            ok=[w for w in q if w.get('ok',True)]
            rec=dict(panel=pn,group=label,rank=rank,mode=mode,n=n,success=len(ok),param_fail=sum(w['status']=='param_fail' for w in q),
                   crash=sum(w['status']=='crash' for w in q),rollbacks=sum(w['status']=='rollback' for w in q),unchanged=sum(w['status']=='unchanged' for w in q),accepted=sum(w['status']=='accepted' for w in q))
            for arr,fn in [(SUM,total),(MEAN,avg),(MAX,high)]:
                for key in arr:rec[key]=fn(subset(ok,key))
            for key in ('body','wall','elapsed','solver'):
                vals=subset(q,key);rec[key+'_n']=len(vals);rec[key+'_median']=med(vals)
            for ref,comp in [(A0,'raw'),(A1,'v40'),(A2,'v42')]:
                for key in SCORE:
                    vals=[]
                    for t in ok:
                        u=where[t['key'],ref]
                        f,g=project(t,key),project(u,key)
                        if f is not None and g is not None:vals.append(float(f)-float(g))
                    if not vals:continue
                    p=key+'_vs_'+comp
                    rec[p+'_incr']=sum(v>0 for v in vals);rec[p+'_decr']=sum(v<0 for v in vals)
                    rec[p+'_delta']=avg(vals);rec[p+'_min']=min(vals);rec[p+'_max']=max(vals)
            if pn=='RNP':
                rec['no_new_pp_poses']=sum(not w['pp_new20'] for w in ok)
                rec['existing_pp_poses']=sum(w['pp20']>0 for w in ok)
                rec['zero_fnat']=sum(w['fnat']==0 for w in ok)
                rec['zero_fnat_safe']=sum(w['fnat']==0 and w['safe'] for w in ok)
                rec['bb_bit_exact']=sum(w['bb_cb_bits'] for w in ok)
                rec['protein_bit_exact']=sum(w['protein_bits'] for w in ok)
                rec['i15_drop_gt005']=sum(w['i15']-where[w['key'],A0]['i15']<-.005 for w in ok)
            results.append(rec)
    return results
def contrasts(rows):
    pairs=[]
    for pn,label,rank,vs in groups(rows):
        if pn not in ('MON','RNP','C4','X4','D2','G4') or label not in ('all','v2','v1def','compact','drop8P7B'):continue
        for tested,comp in [(A2,A1),(A2,O),(A3,A2),(A3,A1),(A3,O),(O,A0)]:
            score={ (r['key'],r['mode']):r for r in vs}
            if not (any(r['mode']==tested for r in vs) and any(r['mode']==comp for r in vs)):continue
            for endpt in ['safe','safe_plus_pp','safe_path','valid2','probe_clashes','i15','fnat','r30','c1']:
                ds=collections.defaultdict(list)
                for r in vs:
                    if r['mode']!=tested:continue
                    u=score[r['key'],comp];x=project(r,endpt);y=project(u,endpt)
                    if x is None or y is None:continue
                    ds[r['target']].append(float(x)-float(y))
                if not ds:continue
                values=[avg(x) for x in ds.values()];n=len(values)
                assert n<=12
                t=abs(sum(values))
                p=sum(abs(sum(v for v in flipped))>=t-1e-12 for flipped in product(*[(x,-x) for x in values]))/(2**n)
                pairs.append(dict(panel=pn,group=label,rank=rank,method=tested,reference=comp,endpoint=endpt,targets=n,trials=sum(len(x) for x in ds.values()),avg_change=avg(values),
                    n_pos=sum(x>0 for x in values),n_neg=sum(x<0 for x in values),n_tie=sum(x==0 for x in values),p_signflip=p,by_target=dict(zip(ds,values))))
    return pairs
def breakdown(rows):
    out=[];hist=[]
    for v in rows:
        if v['mode']==A0:continue
        base,=[r for r in rows if r['mode']==A0 and r['key']==v['key']]
        old,=[r for r in rows if r['mode']==A1 and r['key']==v['key']]
        z={t:v.get(t) for t in 'key panel target base arm seed rank mode status reasons'.split()}
        for key in SCORE:
            if project(v,key) is None:continue
            z[key]=project(v,key);z[key+'_raw']=project(base,key);z[key+'_v4']=project(old,key)
        for key in ['pp_new20','bb_cb_max','p_max','link_bad','bond_bad','flipped','energy_rise']:z[key]=v.get(key)
        hist.append(z)
        if not v.get('ok',True) or v['status']=='rollback' or v.get('pp_new20') or v.get('energy_rise') or v.get('flipped') or v.get('link_bad') or v.get('bond_bad') or any(z.get(key) is False and (z.get(key+'_raw') or z.get(key+'_v4')) for key in ['safe','pb_pass','valid2','safe_path']) or v['probe_clashes']>min(base['probe_clashes'],old['probe_clashes']):out.append(z)
    return hist,out
def legacy():
    a=load(D/'legacy/all.json')
    for z in a:z['key']=z['slug']
    return a
def report(data,f):
    summary=sums(data);hist,out=breakdown(data)
    tab(S/(f+'_summary.tsv'),summary);put(S/(f+'_summary.json'),summary)
    tab(S/(f+'_paired.tsv'),hist);tab(S/(f+'_exceptions.tsv'),out);tab(S/(f+'_contrasts.tsv'),contrasts(data))
    for q in summary:
        if q['group']=='all' and q['rank']=='all':
            print(*[q.get(t) for t in ('panel','mode','n','safe','safe_plus_pp','safe_path','pb_pass','valid2','probe_clashes','probe_clashes_vs_raw_incr','probe_clashes_vs_v40_incr','safe_vs_v40_decr','i15','fnat')])
if __name__=='__main__':
    if sys.argv[1]=='legacy':report(legacy(),'legacy')
    else:report(load(D/'fold/all.json'),'fold')
