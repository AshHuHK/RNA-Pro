"""Predeclared reference-only masking by canonical label_seq_id, no prediction imports."""
from facts import *
bonds=load(check(U/'b06_p0_and_kernel_audit/ccd.json','1810e4997fddf8e68e41b67e05cc256e6b01905b6cc99101c55f58efa2096cab'))['atoms']
baseatoms={c:{name for link in edges for name in link if "'" not in name and not name.startswith(('OP','P'))} for c,edges in bonds.items() if c in ('A','G','C','U')}
def ref(k):
    r=cases[k];p=check(ROOT/r['reference'],r['ref_sha'])
    day=r['ordinal1'];assert '2021-10-01'<=day<='2025-06-30'
    pub=gemmi.cif.read_file(str(check(ROOT/'project/template_data/mmcif'/(r['id']+'.cif'),r['source_sha']))).sole_block()
    assert [dt for i,dt in rows(pub,'pdbx_audit_revision_history','ordinal revision_date') if i=='1']==[day]
    b=pub if r['panel']=='RNA' else gemmi.cif.read_file(str(p)).sole_block()
    mapping={r['ref_rna']:'r'}
    if r['protein']:mapping[r['ref_protein']]='p'
    x={};weights={};dups=0
    for chain,i,c,n,e,m,occ,alt,x0,x1,x2 in rows(b,'atom_site','label_asym_id label_seq_id label_comp_id label_atom_id type_symbol pdbx_PDB_model_num occupancy label_alt_id Cartn_x Cartn_y Cartn_z'):
        if chain not in mapping or m!='1' or float(occ)<=0 or e.upper() in ('H','D'):continue
        g=mapping[chain];i=int(i);key=(g,i,n)
        seq=r['seq' if g=='r' else 'protein']
        assert 1<=i<=len(seq) and (c if g=='r' else seq1(c))==seq[i-1],(k,key)
        w=float(occ),alt in ('','A')
        if key in x:
            dups+=1
            if w<=weights[key]:continue
        weights[key]=w;x[key]=np.array([x0,x1,x2],float)
    assert dups==int(r['alt_sites'])
    anchor={g:sorted(i for t,i,a in x if t==g and a==name) for g,name in [('r',"C1'"),('p','CA')]}
    assert anchor['r']==json.loads(r['rna_observed'])
    for g,t,seq in [('r','missing_C1',r['seq']),('p','missing_CA',r['protein'])]:
        assert sorted(set(range(1,len(seq)+1))-set(anchor[g]))==json.loads(r[t])
    eligible=[i for i in anchor['r'] if all(('r',i,a) in x for a in baseatoms[r['seq'][i-1]])]
    assert eligible==[i for i in anchor['r'] if not (k=='fb04' and i==7)]
    if k=='fb07':assert r['source_rna']=='C' and r['ref_rna']=='B'
    if k=='fb09':assert anchor['r']==list(range(40,60))
    return x,dict(**info(k),n=len(x),n_c1=len(anchor['r']),n_ca=len(anchor['p']),anchors=anchor,lw_ids=eligible,alts=dups,sha=r['ref_sha'])
def ann(k,x,mask):
    r=cases[k]
    return dict(seq=r['seq'],xyz=[[i,a,v] for (h,i,a),v in sorted(x.items()) if h=='r' and i in mask['lw_ids']])
def run():
    masks=[]
    for k in cases:
        x,m=ref(k);masks.append(m)
        put(D/'masks'/(k+'.json'),dict(data=[[h,i,n,q] for (h,i,n),q in sorted(x.items())],mask=m))
        put(D/'lw_input'/('ref_'+k+'.json'),dict(id='ref_'+k,**ann(k,x,m)))
        print(k,m['n'],m['n_c1'],m['n_ca'],len(m['lw_ids']))
    if not (D/'masks.tsv').exists():table(D/'masks.tsv',masks)
if __name__=='__main__':run()
