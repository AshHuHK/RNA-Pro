"""Measure complex geometry from coordinates rather than correction logs. Exclude true peptide/nucleotide backbone links only."""
from frame import *
import inspect
import allatom as probes
from rdkit import Chem
def multi_rec(x,ions,seq):
    assert len(ions)==0
    m=Chem.RWMol();c=Chem.Conformer(len(x));c.Set3D(True)
    for j,((h,i,res,n,el),z) in enumerate(sorted(x.items())):
        info=Chem.AtomPDBResidueInfo();info.SetName(n.ljust(4));info.SetChainId(h)
        info.SetResidueNumber(i);info.SetResidueName(res);info.SetIsHeteroAtom(False)
        atom=Chem.Atom(el.capitalize());atom.SetNoImplicit(True);atom.SetMonomerInfo(info)
        assert m.AddAtom(atom)==j
        c.SetAtomPosition(j,z.astype(float))
    m.AddConformer(c,assignId=True);m=m.GetMol();m.UpdatePropertyCache(strict=False)
    assert all(L.get_atom_type_mask(m,['hydrogens','waters','organic_cofactors','inorganic_cofactors']))
    return m
def pdb_string(x,seq):
    lines=[];last=None
    for j,((h,i,a),z) in enumerate(sorted(x.items()),1):
        if last is not None and last!=h:lines.append('TER')
        name=(' '+a).ljust(4) if len(a)<4 else a
        lines.append(f'ATOM  {j:5d} {name:4s} {seq[h][i-1]:>3s} {chr(65+h)}{i:4d}    {z[0]:8.3f}{z[1]:8.3f}{z[2]:8.3f}  1.00  0.00          {a[0]:>2s}')
        last=h
    return '\n'.join(lines)+'\nTER\nEND\n'
def rebind(fn,symbol,value):
    env=dict(fn.__globals__);env[symbol]=value
    exec(compile(inspect.getsource(fn),'<frozen method with multichain receptor>','exec'),env)
    return env[fn.__name__]
dock=rebind(L.pose,'receptor',multi_rec)
probe=rebind(probes.assess_probe,'pdb_string',pdb_string)
def safety(row,x,u,arr,blocks):
    key=row['ccd'];spec=specs(row);n=len(spec)
    rna={t:v for t,v in x.items() if spec[t[0]][0]=='r'}
    protein={t:v for t,v in x.items() if spec[t[0]][0]=='p'}
    polymer={}
    for c,block in enumerate(blocks[:n]):
        for j in range(*block['atoms']):
            h,i,r,a,e=[arr[q][j] for q in ['chain_id','res_id','res_name','atom_name','element']]
            polymer[str(h),int(i),str(r),str(a),str(e)]=arr['xyz'][0,j]
    assert len(polymer)==len(x)
    chemistry=[];reports=[]
    for lig in u:
        q,t=dock(key,lig.astype('f'),polymer,np.empty((0,3),'f'),'')
        assert q['pb_complete'] and q['pb_n']==22
        chemistry.append(q);reports.append(t)
    g=dict(pb_pass=all(t['pb_pass'] for t in chemistry),pb_complete=True,pb_count=len(u),
          stereo_ok=all(t['stereo_ok'] for t in chemistry),pb_failed=[t['pb_failed'] for t in chemistry],
          lig_chiral_fail=sum(t['lig_chiral_fail'] for t in chemistry),lig_ez_fail=sum(t['lig_ez_fail'] for t in chemistry))
    chains=[s for tag,s in spec if tag=='r']
    tests=[];details=[]
    for h,seq in enumerate(chains):
        atom={(i,a):v for (z,i,a),v in x.items() if z==h}
        assert len([1 for i,a in atom if a=="C1'"])==len(seq)
        safety,detail=L.physical(atom,u[0].astype('f'),np.empty((0,3),'f'),seq,key)
        tests.append(safety)
        details.append({k:detail[k] for k in ('sugar','links','bond_errors')})
    for t in 'outside_narrow short_link break_link missing_link bond_bad tetra_fail sugar1 sugar2 sugar3 sugar4'.split():g[t]=sum(v[t] for v in tests)
    for t in ('min_link','max_link'):g[t]=(min if t=='min_link' else max)(v[t] for v in tests)
    keys=sorted(x)+[(n+i,j,key) for i,lig in enumerate(u) for j in range(len(lig))]
    points=xyz([x[t] if t[0]<n else u[t[0]-n][t[1]] for t in keys])
    types=[spec[h][0] if h<n else 'l' for h,i,a in keys]
    index={'rr':[],'rl':[],'ll':[],'rp':[],'pl':[],'pp':[]}
    flags=[];topo=Chem.GetDistanceMatrix(L.graph(key))
    for a,b in sorted(cKDTree(points).query_pairs(2.00001)):
        h,i,at=keys[a];j,l,bt=keys[b];kind=types[a]+types[b]
        if h==j:
            if kind=='ll' and topo[i,l]<=2:continue
            if kind!='ll' and (l==i or l==i+1 and (kind,at,bt) in [('pp','C','N'),('rr',"O3'",'P')]):continue
        d=float(np.linalg.norm((points[a]-points[b]).astype(np.float32)))
        if d<2:
            flags.append(dict(first=keys[a],second=keys[b],category=kind,d=d))
            index[kind].append(d)
    for t,values in index.items():
        g[t+'15']=sum(w<1.5 for w in values);g[t+'20']=len(values)
    for tag in ('15','20'):
        g['full'+tag]=sum(g[c+tag] for c in index if c!='pp')
        g['including_protein_internal'+tag]=g['full'+tag]+g['pp'+tag]
        assert g['rr'+tag]>=sum(v['rr'+tag] for v in tests)
    g['safe']=g['pb_pass'] and g['stereo_ok'] and not any(g[t] for t in ('full20','short_link','break_link','missing_link','bond_bad','tetra_fail'))
    g['all_including_protein_safe']=g['safe'] and not g['pp20']
    g['safe_narrow']=g['safe'] and not g['outside_narrow']
    pr=probe(rna,chains);assert pr['probe_atoms']>len(rna)
    if len(chains)==1:
        assert pdb_string(rna,chains)==probes.pdb_string({(i-1,a):v for (h,i,a),v in rna.items()},chains[0])
    g.update(pr,probe_ok=True)
    return g,dict(chains=details,clashes=flags,chemistry=reports)
