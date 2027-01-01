"""Independently check A pocket labels, alternate ligands, counterfactual support and the 3D pool bound."""
from split73 import *
from rdkit import Chem
from scipy.optimize import linear_sum_assignment
from itertools import permutations
def attr(k):
    c,=rec[k]['ccd']
    m=Chem.MolFromSmiles(chem[c]['smiles'])
    assert m.GetNumHeavyAtoms()==chem[c]['heavy']
    return c,m.GetNumHeavyAtoms(),Chem.GetFormalCharge(m)
def sites(k):
    b,ent,r,p,l,ops=view(k)
    raw,partial=xt.atomdata(b)
    c,n,z=attr(k)
    xy=np.array([y for t in l for y in xt.place(raw,ops,t).values()])
    assert xy.shape==(len(l)*n,3)
    a=ar[k];labels=[];obsr=[]
    assert set(t[0]+'@'+t[1] for t in l)==set(a['ligand_chains'].split(','))
    chains={a+'@'+j:(a,j,s) for a,j,s in r}
    seq=a['seq'].split(',')
    for name,s in zip(a['rna_chains'].split(','),seq,strict=True):
        spec=chains[name]
        assert spec[2]==s
        coords=xt.place(raw,ops,spec)
        lab={i for (i,_),ok in zip(coords,cdist(list(coords.values()),xy).min(axis=1)<4.5,strict=True) if ok}
        seen={i for i,t in coords if t=="C1'"}
        assert lab<=seen
        labels.append(lab);obsr.append(seen)
    return dict(id=k,ccd=c,heavy=n,charge=z,copies=len(l),labels=labels,observed=obsr,seq=seq)
def match(k,h,copies):
    c,n,z=attr(k);u,m,v=attr(h)
    return (5*max(n,m)<=6*min(n,m),z==v,copies[k]==copies[h])
def check_mates():
    rows={t['id']:t for t in read(A/'pockets.tsv')}
    keys=tr|dv;s={k:sites(k) for k in sorted(keys)}
    assert set(rows)==keys
    for k,r in rows.items():
        t=s[k]
        for j in ['ccd','charge','heavy','copies']:assert str(t[j])==r[j],(k,j)
        assert json.loads(r['pocket'])==[sorted(z) for z in t['labels']]
        assert json.loads(r['observed'])==[sorted(z) for z in t['observed']]
    cop={k:t['copies'] for k,t in s.items()}
    for t in read(A/'holdout/stoichiometry.tsv'):
        k=t['id'];cop[k]=int(t['ligand_copies'])
        assert set(t['ligands'].split(','))==rec[k]['ccd']
    a={(t['id1'],t['id2']):t for t in read(A/'contrasts.tsv')}
    alt=[]
    for k,h in combinations(sorted(keys),2):
        r,t=s[k],s[h]
        if ar[k]['stream']!=ar[h]['stream'] or sorted(r['seq'])!=sorted(t['seq']) or r['ccd']==t['ccd']:continue
        val=[]
        for idx in permutations(range(len(t['seq']))):
            if r['seq']!=[t['seq'][j] for j in idx]:continue
            changes=total=0
            for i,j in enumerate(idx):
                common=r['observed'][i]&t['observed'][j]
                x=r['labels'][i]&common;y=t['labels'][j]&common
                changes+=len(x^y);total+=len(x|y)
            val.append((changes,total))
        delta,count=min(val)
        size_match,charge_match,copy_match=match(k,h,cop)
        z=a.get((k,h),a.get((h,k)))
        values=dict(matched_size=int(size_match),matched_charge=int(charge_match),matched_copies=int(copy_match),matched=int(size_match and charge_match and copy_match),min_symmetric_diff=delta,union_at_min=count,n_permutations=len(val))
        assert all(int(z[j])==w for j,w in values.items())
        alt.append(dict(first=k,second=h,stream=ar[k]['stream'],partition=ar[k]['partition'],block=ar[k]['block'],generic_overlap=bool(rec[k]['ring']&rec[h]['ring']),**values))
    assert len(alt)==len(a)
    out=[]
    for pn,ids in {'train_pure':tr&p0,'dev_pure':dv&p0,'train_all':tr,'dev_all':dv,**grp,'post16':post-grp['R4']}.items():
        for scheme in ['physical','different_ring']:
            x=sorted(ids)
            def accepts(k,h):
                if k==h or rec[k]['fam']==rec[h]['fam'] or (k in q and ar[k]['block']==ar[h]['block']):return False
                if rec[k]['ccd']&rec[h]['ccd'] or rec[k]['smiles']&rec[h]['smiles']:return False
                if scheme=='different_ring' and rec[k]['ring']&rec[h]['ring']:return False
                return all(match(k,h,cop))
            cost=np.array([[int(accepts(k,h)) for h in x] for k in x])
            ii,jj=linear_sum_assignment(-cost)
            keep={x[i] for i,j in zip(ii,jj) if cost[i,j]}
            out.append(dict(partition=pn,scheme=scheme,n=len(x),any_partner=int((cost.sum(1)>0).sum()),
                            max_distinct=len(keep),families_with_choice=len({ar[k]['block'] if k in q else rec[k]['fam'] for k,y in zip(x,cost) if y.sum()}),
                            no_choice=[k for k,y in zip(x,cost) if not y.sum()]))
    return alt,out
def coverage():
    z=read(check(U/'if4_b66_review/pool.tsv','242080042c5f60ac8bec6b919e8f932f79433b44cbaaa5b0db94d442a8599618'))
    out=[]
    for (panel,base) in sorted({(x['panel'],x['base']) for x in z}):
        ss=[x for x in z if (x['panel'],x['base'])==(panel,base)]
        misses=[x for x in ss if not int(x['v4_top'])]
        out.append(dict(panel=panel,base=base,n=len(ss),hit=len(ss)-len(misses),any_hit=sum(int(x['v4_n'])>0 for x in ss),
                    miss_pool=len(misses)*3,available_in_miss=sum(int(x['v4_n']) for x in misses),
                    rigid2_ruled_out=[x['target'] for x in misses if float(x['k3_rigid2_lb'])>=2]))
    assert all(r['available_in_miss']==0 for r in out)
    return out
if __name__=='__main__':
    alt,mat=check_mates()
    print('verified',len(alt),'matched changed',[(x['first'],x['second']) for x in alt if x['matched'] and x['min_symmetric_diff']])
    print('partners',[(v['partition'],v['scheme'],v['n'],v['any_partner'],v['max_distinct']) for v in mat])
    table(D/'mate_labels.tsv',alt);table(D/'swap_capacity.tsv',mat);table(D/'pool_opportunity.tsv',coverage())
