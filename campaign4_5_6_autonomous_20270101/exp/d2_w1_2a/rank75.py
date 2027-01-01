"""D2-P0-v1 reference-receptor ranking only. No gradients or predicted anchors."""
from base75 import *
from fractions import Fraction as Q

SEEDS = (7501,7502,7503)
MODELS = ('full','type','geo','dist')
CORE = ('type','geo','dist','TrueForce','RepulsionOnly')
EXT = CORE+('J_perm_DA','J_shift_stack','NonSpec_Compress')
AUX = ('infer_type','infer_geo','J_ortho_stack')
ARMS = ('full',)+EXT+AUX
SEEDED = tuple(f'{arm}_{s}' for arm in MODELS for s in SEEDS)
ALL = ARMS+SEEDED
VIEWS = ('clean','all','clean_contact','clean_noI')
DEV = tuple(f'd{i:02}' for i in range(1,7))
W0 = tuple(f'w{i:02}' for i in range(1,9))
JOINT = ('d01','d06')
KINDS = ('rigid','flex')
HALF = Q(1,2)
THRESHOLD = Q(13,20)
MARGIN = Q(1,20)


def avg(values):
    a = list(values)
    assert a
    return sum(a,Q())/len(a)


def median(values):
    a = sorted(values)
    assert a
    return (a[(len(a)-1)//2]+a[len(a)//2])/2


def twice(near,mid):
    """Integer 2*wins + ties, lower near energy is better."""
    a = np.sort(near)
    return int(np.searchsorted(a,mid,side='left').sum()+np.searchsorted(a,mid,side='right').sum())


def sign(values):
    a = [v for v in values if v]
    w = sum(v>0 for v in a)
    n = len(a)
    return w,n,Q(sum(math.comb(n,j) for j in range(w,n+1)),2**n)


def holm(values):
    out = {}
    prev = Q()
    for i,key in enumerate(sorted(values,key=values.get)):
        prev = min(Q(1),max(prev,(len(values)-i)*values[key]))
        out[key] = prev
    return out


def matches(pool,contacts,view):
    """Construct strata once independently of scores. Exact contact matching."""
    kind,st,binid,hard = (pool[k] for k in ('kind','stratum','bin','hard'))
    mask = np.ones_like(hard,dtype=bool) if view=='all' else ~hard
    keep = mask & (binid<2)
    summary = dict(near=int((keep&(binid==0)).sum()),mid=int((keep&(binid==1)).sum()))
    plan=[]
    for k in np.unique(kind):
        for h in np.unique(st[kind==k]):
            active = np.flatnonzero(keep & (kind==k) & (st==h))
            cells=[]
            for c in (np.unique(contacts[active]) if view=='clean_contact' else [None]):
                ids = active if c is None else active[contacts[active]==c]
                a = ids[binid[ids]==0]
                b = ids[binid[ids]==1]
                if len(a) and len(b):
                    cells.append((a,b))
            if cells:
                plan.append((int(k),int(h),cells,sum(len(i)*len(j) for i,j in cells)))
    summary.update(matched_near=sum(len(a) for _,_,cells,_ in plan for a,b in cells),
                   matched_mid=sum(len(b) for _,_,cells,_ in plan for a,b in cells),
                   pairs=sum(p for _,_,_,p in plan),
                   n_rigid=sum(k==0 for k,_,_,_ in plan),n_flex=sum(k==1 for k,_,_,_ in plan))
    summary['eligible']=int(summary['near']>=16 and summary['mid']>=16 and summary['pairs']>0)
    return summary,plan


def target(pool,scores,view):
    counts,plan=matches(pool,scores['contacts'],view)
    prefix='E0_' if view=='clean_noI' else 'E_'
    per=[]
    for kind,stratum,cells,n in plan:
        result=dict(kind=KINDS[kind],stratum=stratum,pairs=n,matched_cells=len(cells))
        for arm in ALL:
            energy=scores[prefix+arm]
            w=sum(twice(energy[a],energy[b]) for a,b in cells)
            result[arm]=Q(w,2*n)
        per.append(result)
    parts=[]
    for kind in KINDS:
        subset=[r for r in per if r['kind']==kind]
        if subset:
            parts.append(dict(kind=kind,n_strata=len(subset),pairs=sum(r['pairs'] for r in subset),
                              **{arm:avg(r[arm] for r in subset) for arm in ALL}))
    values={arm:avg(r[arm] for r in parts) if counts['eligible'] else HALF for arm in ALL}
    return dict(**counts,**values),parts,per


def load_inputs(layer,name):
    p='data/'+name+'_ref.npz'
    q='scores/'+layer+'_'+name+'.npz'
    with np.load(D/p,allow_pickle=False) as raw:
        pool={k:raw[k] for k in ('kind','index','stratum','bin','hard')}
    with np.load(D/q,allow_pickle=False) as raw:
        scores={k:raw[k] for k in ('contacts','I')+tuple(h+a for h in ('E_','E0_') for a in ALL)}
    n=len(pool['kind'])
    assert n in (4096,8192) and all(x.shape==(n,) for x in pool.values()),name
    idx=np.arange(n)
    assert np.array_equal(pool['kind'],idx//4096) and np.array_equal(pool['index'],idx%4096)
    assert np.array_equal(pool['stratum'],np.where(idx<4096,0,(idx%4096)//64+1))
    assert pool['hard'].dtype==np.bool_ and np.isin(pool['bin'],[0,1,2]).all()
    for k,x in scores.items():
        assert x.shape==(n,) and x.dtype==(np.int64 if k=='contacts' else np.float32),(name,k,x.shape,x.dtype)
        assert np.isfinite(x).all(),(name,k)
    assert (scores['contacts']>=0).all()
    return pool,scores,dict(layer=layer,name=name,pool=sha(p),scores=sha(q))


def group_cases(cases,field):
    result=[]
    for key in sorted(set(r[field] for r in cases)):
        subset=[r for r in cases if r[field]==key]
        result.append(dict(unit=key,n_targets=len(subset),covered=sum(r['eligible'] for r in subset),
                           **{a:avg(r[a] for r in subset) for a in ALL}))
    return result


def aggregate(head,cases,output):
    dev=head['split']=='dev'
    joint=head['layer']=='joint'
    units=group_cases(cases,'block' if dev else 'name')
    blocks=group_cases(cases,'block')
    n=len(units)
    formal=not joint and head['view']=='clean'
    needed=math.ceil(3*n/4) if dev else 6
    mids={a:median(r[a] for r in units) for a in ALL}
    hits={a:sum(r[a]>=THRESHOLD for r in units) for a in ALL}
    gaps={a:mids['full']-mids[a] for a in ALL}
    for unit in units:
        output['units'].append(dict(**head,**unit))
    for model in MODELS:
        seeds=[f'{model}_{s}' for s in SEEDS]
        worst=min(seeds,key=lambda a:(mids[a],hits[a],a))
        output['seeds'].append(dict(**head,arm=model,ensemble_median=mids[model],ensemble_votes=hits[model],
            **{f'median_{s}':mids[f'{model}_{s}'] for s in SEEDS},
            **{f'votes_{s}':hits[f'{model}_{s}'] for s in SEEDS},
            worst_by_median=worst,worst_median=mids[worst],fewest_votes=min(hits[a] for a in seeds)))
    leaves=[]
    for b in blocks:
        remain=[r for r in cases if r['block']!=b['unit']]
        if not remain:continue
        retained=group_cases(remain,'block' if dev else 'name')
        m={a:median(r[a] for r in retained) for a in ARMS}
        row=dict(**head,omitted_block=b['unit'],remaining_units=len(retained),full_median=m['full'],
                 **{a:m['full']-m[a] for a in ARMS if a!='full'})
        leaves.append(row)
        output['leaveout'].append(row)
    for arm in ARMS:
        family_delta=[r['full']-r[arm] for r in blocks]
        wins,total,p=sign(family_delta)
        output['effects'].append(dict(**head,arm=arm,n=n,votes=hits[arm],median=mids[arm],
            full_minus_arm=gaps[arm],mean_block_delta=avg(family_delta),
            min_leaveout_delta=min(r[arm] for r in leaves) if leaves and arm!='full' else '',
            wins=wins,losses=total-wins,ties=len(blocks)-total,
            p_one_sided=p if formal and arm in EXT else ''))
    row=dict(**head,n_units=n,covered_targets=sum(r['eligible'] for r in cases),n_targets=len(cases),
             full_votes=hits['full'],required=needed if formal else '',full_median=mids['full'],
             min_gap5=min(gaps[a] for a in CORE),min_gap8=min(gaps[a] for a in EXT))
    for suffix,controls in (('5',CORE),('8',EXT)):
        margin=all(gaps[a]>=MARGIN for a in controls)
        positive=bool(leaves) and all(r[a]>0 for r in leaves for a in controls)
        row['leaveout_positive'+suffix]=int(positive) if leaves else ''
        row['rank_gate'+suffix]=int(hits['full']>=needed and margin and (not dev or positive)) if formal else ''
    output['summary'].append(row)


def adjusted(output):
    for suffix,controls in (('5',CORE),('8',EXT)):
        selected={(r['split'],r['arm']):r for r in output['effects']
                  if r['p_one_sided']!='' and r['arm'] in controls}
        if not selected:continue
        probs={k:v['p_one_sided'] for k,v in selected.items()}
        pooled=holm(probs)
        for split in sorted({k[0] for k in probs}):
            local=holm({k:p for k,p in probs.items() if k[0]==split})
            for k,p in local.items():
                selected[k]['holm_split'+suffix]=p
                selected[k]['holm_both'+suffix]=pooled[k]


def render(rows_):
    return [{k:format(float(v),'.12g') if isinstance(v,Q) else v for k,v in row.items()} for row in rows_]


def run():
    guard()
    groups=rows('groups.tsv')
    roster={r['name']:r for r in groups if r['name'] in DEV+W0}
    assert set(roster)==set(DEV+W0)
    assert len({roster[n]['block'] for n in DEV})==3
    output=collections.defaultdict(list)
    for layer,names in (('main',DEV+W0),('joint',JOINT)):
        for name in names:
            guard()
            split='dev' if name in DEV else 'w0'
            row=roster[name]
            assert row['split']==split
            pool,scores,info=load_inputs(layer,name)
            output['sources'].append(info)
            for view in VIEWS:
                result,parts,strata=target(pool,scores,view)
                identity=dict(layer=layer,split=split,view=view,name=name,block=row['block'])
                output['targets'].append(dict(**identity,**result))
                for label,table in [('kinds',parts),('strata',strata)]:
                    output[label].extend(dict(**identity,**r) for r in table)
    for layer,split in [('main','dev'),('main','w0'),('joint','dev')]:
        for view in VIEWS:
            head=dict(layer=layer,split=split,view=view)
            cases=[r for r in output['targets'] if all(r[k]==v for k,v in head.items())]
            assert len(cases)==(2 if layer=='joint' else 6 if split=='dev' else 8)
            aggregate(head,cases,output)
    adjusted(output)
    guard()
    root=D/'rank'
    root.mkdir()
    for label,data in output.items():
        dump(root/(label+'.tsv'),render(data))
    for row in render(output['summary']):
        if row['view']=='clean':print(row)
    print('reference-only ranking diagnostic. No predicted-domain or gradient verdict.')


if __name__=='__main__':run()
