"""Prepare anonymous full-precision mmCIF input from frozen historical prediction-only arrays."""
from c3 import *
from Bio.SeqUtils import seq1
WTS={'v2':'8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599','v1def':'2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04'}
def records():
    recs=[]
    for (panel,m,d,lock) in [('C4',m,C4[m],B52/f'rank_{m}.json') for m in C4]+[('X4',m,XR[m],B55/f'ranks_{m}.json') for m in XR]+[('D2','v2',I,B52/'rank_ion.json')]:
        for r in load(lock)['ranks']:
            k=r['target'];s=r['seed'];a=r['arm'];p=d/'results'/k/str(s)/a
            assert r['base']==m
            recs.append(dict(panel='T1' if k=='8TG4' else panel,base=m,target=k,seed=s,arm=a,path=str(p.relative_to(T)),
                        day=allowed(k),rank=r['rank'],score=r['score'],raw_sha=r['raw_sha'],tape_sha=r['tape_sha']))
    rel={q['id']:q for q in read(B39/'release.tsv')}
    for r in read(B39/'a_execution.tsv')+read(B39/'b_execution.tsv'):
        if r['version']!='v1' or not (r['group']=='G4' and r['entity']=='K2' or r['group']=='negative'):continue
        k=r['id'];v=rel[k];p=T/r['path']
        assert r['entity'] in ('RNA','K2') and (p.is_relative_to(G4A) or p.is_relative_to(G4B))
        assert v['ordinal']=='1' and v['release']<= '2025-06-30'
        if v['release']<='2021-09-30':
            assert r['group']=='negative' and v['panel']=='Pre21'
            panel='PreRegression'
        else:
            assert v['release']==allowed(k[:4])
            panel='G4' if r['group']=='G4' else 'PostGuard'
        check(p/'SHA256SUMS',r['manifest'])
        recs.append(dict(panel=panel,base='v1def',target=k,seed=int(r['seed']),arm=r['entity'],rank=None,day=v['release'],
           score=None,path=r['path'],raw_sha=sha(p/'raw.npz'),tape_sha=r['tape']))
    assert collections.Counter(r['panel'] for r in recs)==dict(C4=24,X4=24,T1=6,D2=18,G4=36,PostGuard=6,PreRegression=20)
    assert len({z['path'] for z in recs})==134
    for i,r in enumerate(recs):r['slug']=f'p{i:04}'
    return recs
def together(p,stage='raw'):
    z=npz(p/(stage+'.npz'));n=len(z['token'])
    if 'element' not in z:z['element']=np.array([v[0] for v in z['atom_name']])
    if (p/(stage+'_ions.npz')).exists():
        a=npz(p/(stage+'_ions.npz'));assert list(a['element'])==['K','K']
        a.update(res_id=np.ones(2,dtype=int),atom_name=a['element'],token=np.arange(2)+z['token'].max()+1)
        assert set(a)==set(z)
        z={key:np.concatenate([v,a[key]],axis=1 if key=='xyz' else 0) for key,v in z.items()}
    assert z['xyz'].shape==(1,len(z['token']),3) and z['xyz'].dtype==np.float32 and np.isfinite(z['xyz']).all()
    return z,n
def types(z):
    out=[];seen=set()
    for h in dict.fromkeys(z['chain_id']):
        ids=np.flatnonzero(z['chain_id']==h);a,b=ids[0],ids[-1]+1
        assert np.array_equal(ids,np.arange(a,b))
        res=list(dict.fromkeys((int(i),str(c)) for i,c in zip(z['res_id'][ids],z['res_name'][ids],strict=True)))
        assert [i for i,c in res]==list(range(1,len(res)+1))
        if all(c in {'A','C','G','U'} for i,c in res):tag='rna'
        elif len(res)>1:tag='protein'
        elif len(ids)==1:tag='ion'
        else:tag='ligand'
        out.append((str(h),tag,res,int(a),int(b)))
    return out
def cif(z,plddt):
    # Distinct author labels exercise metadata preservation. Entity IDs are shared for identical copies.
    entities={};asym={};poly={};polyseq={};data=[]
    for h,tag,res,a,b in types(z):
        key=(tag,tuple(res));e=entities.setdefault(key,len(entities)+1);asym[h]=e
        if tag in ('rna','protein'):
            typ='polyribonucleotide' if tag=='rna' else 'polypeptide(L)'
            seq=''.join((c if tag=='rna' else seq1(c)) for i,c in res)
            assert 'X' not in seq
            poly[e]=(typ,seq);polyseq[e]=res
        for j in range(a,b):
            n=str(z['atom_name'][j]);i=int(z['res_id'][j]);c=str(z['res_name'][j]);el=str(z['element'][j])
            group='ATOM' if tag in ('rna','protein') else 'HETATM'
            name=gemmi.cif.quote(n)
            line=[group,str(1001+j),el,name,'.',c,h,str(e),str(i) if group=='ATOM' else '.','?']
            line.extend(format(float(t),'.9g') for t in z['xyz'][0,j])
            line.extend(['1.00',format(100*float(plddt[j]),'.6f'),str(i+11),c,'z'+h,name,'1'])
            data.append(' '.join(line))
    lines=['data_prediction','# original annotations must remain intact',"_entry.id prediction","_audit_conform.dict_name 'mmcif_pdbx.dic'",'#','loop_','_entity.id','_entity.type','_entity.pdbx_description']
    lines+=[str(e)+' '+('polymer' if e in poly else 'non-polymer')+" 'input entity "+str(e)+"'" for e in entities.values()]
    lines+=['#','loop_','_entity_poly.entity_id','_entity_poly.type','_entity_poly.pdbx_seq_one_letter_code_can']
    lines+=[f"{e} {typ} {seq}" for e,(typ,seq) in poly.items()]
    lines+=['#','loop_','_entity_poly_seq.entity_id','_entity_poly_seq.num','_entity_poly_seq.mon_id']
    lines+=[f'{e} {i} {c}' for e,res in polyseq.items() for i,c in res]
    lines+=['#','loop_','_struct_asym.id','_struct_asym.entity_id']+[f'{h} {e}' for h,e in asym.items()]
    keys='group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_comp_id auth_asym_id auth_atom_id pdbx_PDB_model_num'
    lines+=['#','loop_']+['_atom_site.'+f for f in keys.split()]+data+['#','']
    return ('\n'.join(lines)).encode()
def parse(buf):
    b=gemmi.cif.read_string(buf).sole_block()
    assert b.name=='prediction'
    cat=b.get_mmcif_category('_atom_site.',raw=True)
    xyz=np.column_stack([np.asarray(cat[k],dtype=np.float32) for k in ('Cartn_x','Cartn_y','Cartn_z')])
    assert np.isfinite(xyz).all()
    return b,xyz
def metadata(buf):
    b,xyz=parse(buf)
    tables={k:b.get_mmcif_category(k,raw=True) for k in b.get_mmcif_category_names()}
    cat=tables['_atom_site.']
    for k in ('Cartn_x','Cartn_y','Cartn_z'):cat.pop(k)
    return hashb(dump(tables).encode()),xyz
def prep(r):
    stop();p=T/r['path'];key=r['target'];verify(p)
    meta=load(p/'meta.json')
    assert meta['seed']==r['seed'] and meta['name']==key and meta['tape_sha']==r['tape_sha'] and meta['weights']==WTS[r['base']]
    check(p/'raw.npz',r['raw_sha']);z,n=together(p);desc=types(z)
    seq=','.join(''.join(c for i,c in res) for h,tag,res,a,b in desc if tag=='rna')
    assert hashb(seq.replace(',','').encode())==meta['seq_sha']
    conf=load(p/'raw_conf.json')
    if r['score']!=None:assert r['score']==conf['ranking_score']
    pl=conf['per_atom_plddt']
    assert 0<=min(pl)<=max(pl)<=1 and len(pl)==len(z['token']) and np.array_equal(z['token'],conf['atom_to_token_idx'])
    data=cif(z,pl);h,xyz=metadata(data);assert eq(xyz,z['xyz'][0])
    out=D/'inputs'/(r['slug']+'.cif')
    if out.exists():assert out.read_bytes()==data
    else:
        writable(out)
        with out.open('xb') as f:f.write(data)
    record=dict(r,seq=seq,n0=n,n=len(pl),blocks=[[h,t,a,b] for h,t,res,a,b in desc],meta=h,cif_sha=sha(out),
        source_manifest=sha(p/'SHA256SUMS'),conf_sha=sha(p/'raw_conf.json'))
    if n!=len(pl):record['ion_sha']=sha(p/'raw_ions.npz')
    return record
if __name__=='__main__':
    assert (D/'parents.json').exists()
    recs=records()
    with ProcessPoolExecutor(max_workers=5) as pool:
        result=list(pool.map(prep,recs))
    for r in result:
        if r['rank']==None:continue
        group=[x for x in result if x['base']==r['base'] and x['target']==r['target'] and x['arm']==r['arm']]
        assert len(group)==3 and sorted(group,key=lambda x:(-x['score'],x['seed'])).index(r)+1==r['rank']
    print('cases',len(result),'atoms',sum(r['n'] for r in result))
    put(D/'inventory.json',result);table(D/'inventory.tsv',result)
    table(D/'inputs'/'batch.tsv',[dict(id=r['slug'],input=r['slug']+'.cif') for r in result])
