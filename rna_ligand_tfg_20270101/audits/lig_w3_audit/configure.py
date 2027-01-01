"""Build only the blind v1-default input adapter. Keep the frozen sampler, confidence, deterministic gate and initial weights."""
from tools55 import *
import shutil
assert verify(C)=='c7d6a2e3274266d87233da3be28e80e72c14a813434f8ad3b4c0d74d7f431bce'
assert verify(C/'src')=='11e07627451b459b82d40bd6d34be271f45e3dd31dac2ec0c0a95270411cb0d4'
eligible=checkp(D/'eligible.tsv','1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec')
s=B/'src';s.mkdir()
for name in ['confidence.py','loop_c.py','host_v1.py']:shutil.copyfile(C/'src'/name,s/name)
shutil.copyfile(eligible,B/'xray_confirm_inputs.tsv')
def file(q,t):
    writable(q)
    with q.open('x') as f:f.write(t)
def patch(t,a,b):
    assert t.count(a)==1,a
    return t.replace(a,b)
def common(t):
    return t.replace('confirm_inputs.tsv','xray_confirm_inputs.tsv').replace('84f7ac83dafc5f11da2a46df343ca8a908e88f84600e002b1a2faccb32e054fc',sha(eligible))
file(B/'ligand_graphs.py',common((C/'ligand_graphs.py').read_text()))
t=common((C/'src/run_panel.py').read_text())
t=t.replace('Wave 2','Wave 3').replace('FIRST=20270111','FIRST=20270121')
t=patch(t,'for r in rows})==4','for r in rows})==5')
t=patch(t,'len(inventory)==12','len(inventory)==15')
i=t.index('def layout(');j=t.index('def save_tape(',i)
t=t[:i]+"""def polymers(row):
    return row['seq'].split(','),(row['protein'].split(',') if row['protein'] else [])
def descriptor(row):
    import itertools
    rr,pp=polymers(row);entries=[]
    for kind,seqs in [('rnaSequence',rr),('proteinChain',pp)]:
        for seq,copies in itertools.groupby(seqs):
            entries.append({kind:dict(sequence=seq,count=len(list(copies)))})
    entries.append(dict(ligand=dict(ligand='CCD_'+row['ccd'],count=int(row['n_lig']))))
    return dict(name='xray',sequences=entries)
def layout(kw,atoms,row):
    feat=kw['input_feature_dict']
    arr={k:np.asarray(getattr(atoms,k),dtype='U') for k in ('atom_name','res_name','chain_id','element')}
    arr.update(res_id=np.asarray(atoms.res_id,dtype=np.int64),token=feat['atom_to_token_idx'].cpu().numpy().astype('int64'))
    rr,pp=polymers(row);lig=row['ccd'];ncopy=int(row['n_lig'])
    spec=[('rna',v) for v in rr]+[('protein',v) for v in pp]+[('ligand',lig)]*ncopy
    from rdkit import Chem
    from Bio.SeqUtils import seq1
    q=ccd.get_component_rdkit_mol(lig)
    assert q and q.ref_conf_id>=0 and q.ref_conf_type=='rdkit'
    mol=Chem.Mol(q);Chem.SanitizeMol(mol)
    groups=list(dict.fromkeys(arr['chain_id'].tolist()))
    assert len(groups)==len(spec) and torch.isfinite(feat['ref_pos']).all()
    assert not set(arr['element'])&{'H','D'}
    pos=tok=0;layout=[];total={'rna':0,'protein':0,'ligand':0}
    for ch,(kind,s) in zip(groups,spec,strict=True):
        ix=np.flatnonzero(arr['chain_id']==ch);end=pos+len(ix);new=tok+(q.GetNumHeavyAtoms() if kind=='ligand' else len(s))
        assert np.array_equal(ix,np.arange(pos,end)) and np.array_equal(np.unique(arr['token'][ix]),np.arange(tok,new))
        if kind=='ligand':
            assert len(ix)==len(set(arr['atom_name'][ix]))==q.GetNumHeavyAtoms()
            assert set(arr['res_name'][ix])=={lig} and torch.all(feat['ref_mask'][pos:end]>0)
        else:
            for j in ix:
                c=arr['res_name'][j]
                assert s[arr['token'][j]-tok]==(c if kind=='rna' else seq1(str(c)))
        layout.append(dict(kind=kind,chain=str(ch),atoms=[pos,end],tokens=[tok,new]))
        total[kind]+=int(len(ix));pos=end;tok=new
    assert pos==len(atoms)
    return arr,dict(n_rna=total['rna'],n_lig=total['ligand'],n_protein=total['protein'],n_mg=0,copies=ncopy,chain_layout=layout,
             ref_conf_id=q.ref_conf_id,ref_conf_type=q.ref_conf_type,canonical_smiles=Chem.MolToSmiles(mol,True),atoms_sha={k:digest(v) for k,v in arr.items()})
"""+t[j:]
t=patch(t,"r['id'],r['seq'],r.get('ccd')","r['id'],r['seq'].replace(',',''),r['ccd']")
i=t.index('                desc=describe');j=t.index('                ip=',i)
t=t[:i]+'                desc=descriptor(r)\n'+t[j:]
t=patch(t,'layout(kw,atoms,seq,lig,nmg)','layout(kw,atoms,r)')
i=t.index('                if nmg==0:');j=t.index('                h=save_tape',i)
t=t[:i]+'                tape=tape_for(kw,seed)\n'+t[j:]
i=t.index('                    if nmg:');j=t.index('                    ref,expected=',i)
t=t[:i]+t[j:]
def tree(s):return {r.name:ast.dump(r) for r in ast.parse(s).body if isinstance(r,(ast.FunctionDef,ast.ClassDef))}
a,b=tree((C/'src/run_panel.py').read_text()),tree(t)
assert all(a[k]==b[k] for k in a if k not in ('main','layout','extend_pair'))
file(s/'run_xray.py',t)
file(s/'SHA256SUMS',''.join(sha(q)+'  '+q.name+'\n' for q in sorted(s.glob('*.py'))))
file(B/'inputs.sha256',''.join(sha(B/q)+'  '+q+'\n' for q in ('src/SHA256SUMS','xray_confirm_inputs.tsv','gpu1.sh','ligand_graphs.py','cpu.sh')))
print(verify(s),verify(B,'inputs.sha256'))
