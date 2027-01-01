"""Read-only, independent official output, tape and postprocessor receipt checks."""
from facts import *
def decode(k,buf):
    b=gemmi.cif.read_string(buf).sole_block()
    assert b.name==k+'_sample_0_predicted_by_protenix'
    assert b.find_value('_entry.id')==k
    cats={n:b.get_mmcif_category(n,raw=True) for n in b.get_mmcif_category_names()}
    assert {'_entry.','_entity.','_chem_comp.','_entity_poly.','_entity_poly_seq.','_atom_site.'}<=set(cats)
    spec={};seqs={};keys=[];r=cases[k]
    for e,h,t in rows(b,'entity_poly','entity_id pdbx_strand_id type'):
        assert t in ('polyribonucleotide','polypeptide(L)') and h not in spec
        g='r' if t=='polyribonucleotide' else 'p';spec[h]=(e,g)
        seqs[e]=r['seq' if g=='r' else 'protein']
    assert [q[1] for q in spec.values()]==(['p','r'] if r['protein'] else ['r'])
    assert list(spec)==(['A','B'] if r['protein'] else ['A'])
    order=[]
    for e,h,t in rows(b,'entity_poly_seq','entity_id num mon_id'):
        i=int(h);assert seqs[e][i-1]==(t if len(t)==1 else seq1(t))
        order.append((e,i))
    assert order==[(e,i+1) for e,s in seqs.items() for i in range(len(s))]
    atoms=b.get_mmcif_category('_atom_site.')
    assert list(atoms)[14:17]==['Cartn_x','Cartn_y','Cartn_z']
    xyz=np.column_stack([np.asarray(atoms['Cartn_'+j],np.float32) for j in 'xyz'])
    plddt=np.asarray(atoms['B_iso_or_equiv'],np.float32)
    n=len(plddt);assert n==len(xyz) and 0<=plddt.min()<=plddt.max()<=100 and np.isfinite(xyz).all()
    assert set(atoms['pdbx_PDB_model_num'])=={'1'} and list(map(int,atoms['id']))==list(range(1,n+1))
    assert set(map(float,atoms['occupancy']))=={1.} and set(atoms['group_PDB'])=={'ATOM'}
    for v in ('asym_id','seq_id','comp_id','atom_id'):assert atoms['label_'+v]==atoms['auth_'+v]
    for h,e,i,c,a in zip(*(atoms['label_'+v] for v in ('asym_id','entity_id','seq_id','comp_id','atom_id')),strict=True):
        i=int(i);g=spec[h][1]
        assert e==spec[h][0] and seqs[e][i-1]==(c if g=='r' else seq1(c))
        keys.append((g,i,a))
    assert len(set(keys))==len(keys) and not (set(atoms['type_symbol'])&{'H','D'})
    for j in 'xyz':del cats['_atom_site.']['Cartn_'+j]
    lines=[];count=0;fixed=[]
    for line in buf.splitlines(keepends=True):
        if line.startswith(b'ATOM '):
            fields=list(re.finditer(rb'\S+',line));assert len(fields)==20
            if keys[count][0]=='r':
                for j in (16,15,14):
                    field=fields[j];line=line[:field.start()]+b'?'+line[field.end():]
            else:fixed.append(line)
            count+=1
        lines.append(line)
    assert count==n
    return dict(keys=keys,xyz=xyz,plddt=plddt,cat_sha=hb(dump(cats).encode()),byte_sha=hb(b''.join(lines)),
                fixed_sha=hb(b''.join(fixed)),atoms=atoms,prot=len(fixed))
def original(base,k,s,p=None):
    sentinel=p is not None;p=p or folder(base,k,s)
    summary=verify(p);m=load(p/'meta.json');r=cases[k]
    assert (m['model'],m['name'],m['seed'],m['weights'])==('protenix-v2' if base=='v2' else 'protenix_base_default_v1.0.0',k,s,WEIGHTS[base])
    assert m['sentinel']==sentinel and m['input_list_sha']==INPUT and m['native_randn_verified']==401
    if p.is_relative_to(B):assert m['native_rotations_verified']==200
    assert m['msa_rows']==1 and not any(m['template_active'].values())
    assert load(check(p/'input.json',m['input_sha']))==[next(t for t in descs if t['name']==k)]
    assert len(load(check(p/'steps.json',m['trace_sha'])))==200
    check(p/'features.json',m['features_sha'])
    z=npz(check(p/'raw.npz',m['raw_sha']));conf=load(check(p/'raw_conf.json',m['conf_sha']))
    assert m['atoms_sha']=={key:hh(v) for key,v in z.items() if key!='xyz'}
    q=p/'predictions';assert verify(q,m['official_sha'])['n']==3
    assert check(q/(k+'_sample_0.cif'),m['cif_sha']).read_bytes()==check(p/'raw.cif',m['cif_sha']).read_bytes()
    raw=decode(k,(p/'raw.cif').read_bytes());xyz=raw['xyz']
    assert len(xyz)==m['atoms']==m['n_protein']+m['n_rna'] and raw['prot']==m['n_protein']
    assert eq(xyz,z['xyz'][0]) and len(r['seq'])+len(r['protein'])==m['n_tokens']
    for field,column in [('chain_id','label_asym_id'),('atom_name','label_atom_id'),('res_name','label_comp_id'),('element','type_symbol')]:
        assert z[field].tolist()==raw['atoms'][column],(field,k)
    assert z['res_id'].tolist()==list(map(int,raw['atoms']['label_seq_id']))
    assert z['token'].tolist()==conf['atom_to_token_idx'] and set(conf['atom_is_polymer'])=={1}
    assert np.array_equal(raw['plddt'],np.round(np.asarray(conf['per_atom_plddt'],np.float32)*100,2))
    assert m['ranking_score']==conf['ranking_score']==load(q/(k+'_summary_confidence_sample_0.json'))['ranking_score']
    ff=load(q/(k+'_full_data_sample_0.json'))
    assert len(ff['atom_plddt'])==len(xyz) and np.max(np.abs(np.asarray(ff['atom_plddt'])-np.asarray(conf['per_atom_plddt'])))<=0.005001
    pre=np.load(p/'pre_cterm.npy',allow_pickle=False);assert pre.shape==z['xyz'].shape
    delta=np.abs(pre[0]-xyz)
    changes=np.where(delta.max(-1)>0)[0].tolist()
    assert changes==m['cterm_atom_indices'] and float(delta.max())==m['cterm_max_abs']
    assert all(raw['keys'][i] in [('p',len(r['protein']),a) for a in ('O','OXT')] for i in changes)
    check(p/'tape.npz',m['tape_sha'])
    record=dict(input_sig=summary['sha'],source=m['cif_sha'],conf=m['conf_sha'],tape=m['tape_sha'],trace=m['trace_sha'],
           ranking_score=m['ranking_score'],n=m['atoms'],n_p=raw['prot'],n_r=m['n_rna'],cterm_atoms=len(changes),cterm_max_abs=m['cterm_max_abs'],
           n_steps=200,draws=m['native_randn_verified'],rotations=m.get('native_rotations_verified'),elapsed=m['elapsed_s'])
    return raw,record
def readout(base,k,s,m,raw,inputs):
    p=cli(base,k,s,m);w=cli(base,k,s,m,'repeat')
    assert verify(p)['n']==verify(w)['n']==5
    for f in ('receipt.json','polished.cif','stdout.log'):assert (p/f).read_bytes()==(w/f).read_bytes()
    pair=load(p.parent/'pair.json')
    assert pair['ok'] and pair['returncode_equal'] and pair['receipt_equal'] and pair['cif_equal']
    for d in [p,w]:
        receipt=load(check(d/'receipt.json',pair['receipt_sha256']));log=load(d/'run.json')
        check(d/'stdout.log',pair['receipt_sha256'])
        for t in ('input_sha256','output_sha256','status','mode'):assert receipt[t]==log[t]==pair[t]
        assert receipt['input_sha256']==inputs['source'] and log['wheel_sha256']==WHEEL and not log['error']
        assert receipt['pb_policy']==receipt['probe_policy']=='off' and receipt['mode']==m
        assert receipt['device']=='cpu' and log['returncode']==int(receipt['status']=='rollback')
        assert log['cmd'][1:4]==['-m','hpolish_rna','polish']
        args=dict(zip(log['cmd'][4::2],log['cmd'][5::2],strict=True))
        assert args=={'--in':str(folder(base,k,s)/'raw.cif'),'--out':str(d/'polished.cif'),'--audit-json':str(d/'receipt.json'),
                      '--mode':m,'--pb':'off','--probe':'off','--device':'cpu'}
    rec=load(p/'receipt.json')
    buf=check(p/'polished.cif',rec['output_sha256']).read_bytes();out=decode(k,buf)
    for t in ('keys','cat_sha','byte_sha','fixed_sha','prot'):assert raw[t]==out[t],(k,m,t)
    assert eq(raw['plddt'],out['plddt'])
    ix=np.array([h=='p' for h,i,a in out['keys']])
    assert eq(raw['xyz'][ix],out['xyz'][ix])
    shifts=np.linalg.norm(out['xyz'].astype(float)-raw['xyz'].astype(float),axis=-1)
    assert shifts.max()<=1.48002 and not shifts[ix].any()
    if rec['status']!='accepted':assert rec['input_sha256']==rec['output_sha256']
    times=[load(d/'run.json')['elapsed_s'] for d in (p,w)]
    return out,rec,dict(status=rec['status'],reasons=rec['reasons'],rc=log['returncode'],pose=rec['output_sha256'],
             cli_first=times[0],cli_repeat=times[1],max_move=float(shifts.max()),prot_move=float(shifts[ix].max(initial=0)),changed=int(np.count_nonzero(shifts)))
