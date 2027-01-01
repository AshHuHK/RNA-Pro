"""Check entire A eligibility denominator with alternative occupancy semantics kept visible."""
from peer73 import *
full=defaultdict(dict)
for r in read(A/'site_audit.tsv'):
    k=r['id']
    if k in q0 and r['ccd'] in q0[k]['ccd'].split(','):
        full[k][r['chain'],r['op'],r['ccd']]=r
def count(k):
    stop()
    row=q0[k]
    assert row['date']==census[k]['date']==days[k][0] and census[k]['sha']==obs[k]['sha']
    check(path(k),obs[k]['sha']);b=cif(k)
    ent,poly,lig=xt.composition(b)
    assembly,ops=xt.assembly(b)
    ra=[(h,j,en) for h,j in assembly if (en:=ent[h]) in poly and poly[en][0]=='polyribonucleotide']
    labels=set(row['ccd'].split(','))
    assert set(full[k])=={(h,j,lig[ent[h]]) for h,j in assembly if lig.get(ent[h]) in labels}
    raw,partials=xt.atomdata(b)
    rx=np.array([z for t in ra for z in xt.place(raw,ops,t).values()])
    all_xyz=defaultdict(list)
    for h,x,y,z,mo,elem in cat(b,'atom_site','label_asym_id Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num type_symbol'):
        if lig.get(ent[h]) in labels and mo=='1' and elem not in ('H','D'):all_xyz[h].append([x,y,z])
    results=[]
    for (ch,j,c),r in full[k].items():
        rot,v=ops[j]
        all_l=np.asarray(all_xyz[ch],float).reshape(-1,3)@rot.T+v
        norm_l=np.array(list(xt.place(raw,ops,(ch,j,c)).values())).reshape(-1,3)
        a=int(r['nc'] or 0);m=int((cdist(all_l,rx)<4.5).sum());z=int((cdist(norm_l,rx)<4.5).sum())
        results.append(dict(id=k,stream=row['stream'],chain=ch,op=j,ccd=c,nc=a,all_alt=m,chosen_alt=z,
                        rejected=r['fail'],any_delta=int(bool(a)!=bool(m)),count_delta=m-a,alt_delta=z-m))
    return results
def review():
    with ProcessPoolExecutor(4) as p:details=[r for batch in p.map(count,sorted(q0),chunksize=6) for r in batch]
    out=[]
    for g in ('RNA','RNP'):
        rs=[r for r in details if r['stream']==g]
        change=[r for r in rs if r['alt_delta']]
        h=dict(stream=g,records=len({r['id'] for r in rs}),nccd=len({r['ccd'] for r in rs}),copies=len(rs),
         contact_A=len({r['id'] for r in rs if r['nc']}),contact_B=len({r['id'] for r in rs if r['all_alt']}),
         contact_B_one=len({r['id'] for r in rs if r['chosen_alt']}),n_delta=sum(r['any_delta'] for r in rs),
         count_diff=sum(bool(r['count_delta']) for r in rs),alt_choice_changes=len(change),kept_changes=sum(r['id'] in q for r in change))
        print(h);out.append(h)
    print([(r['id'],r['count_delta'],r['rejected']) for r in details if r['count_delta']][:12])
    return details,out
if __name__=='__main__':
    de,au=review();table(D/'broad_check.tsv',de);table(D/'broad_summary.tsv',au)
