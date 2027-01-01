"""Independent readback of all W0 integration receipts and both CIF states."""
from common import *
import gemmi
import numpy as np
loads=json.loads
def read_cif(buf,npz):
    block=gemmi.cif.read_string(buf).sole_block()
    tab=block.find_mmcif_category('_atom_site.')
    xyzkeys=['Cartn_'+c for c in 'xyz']
    coords=np.stack([np.array(list(tab.column(tab.loop.tags.index('_atom_site.'+k))),dtype=np.float32) for k in xyzkeys],axis=1)
    with np.load(npz,allow_pickle=False) as f:
        assert coords.tobytes()==f['xyz'][0].tobytes(),npz
        for z,k in [('atom_name','label_atom_id'),('res_name','label_comp_id'),('element','type_symbol'),('chain_id','label_asym_id'),('res_id','auth_seq_id')]:
            assert list(map(str,f[z]))==[gemmi.cif.as_string(a) for a in tab.column(tab.loop.tags.index('_atom_site.'+k))],(npz,z)
    l=tab.loop
    for k in xyzkeys:
        i=l.tags.index('_atom_site.'+k)
        for j in range(l.length()):l[j,i]='0'
    return block.as_string(),len(coords)
def compare(m,w):
    chem=m['chem']
    ligand,=chem['copies']
    assert chem['pb_status']==ligand['pb_status']=='checked' and m['probe']['status']=='disabled'
    ints={k:m[k] for k in ('bond_bad','safe')}
    for group in ('rr','rl','ll','ri','li','ii'):
        for n in ('15','20'):ints[group+n]=m[group+n]
    ints.update(tetra_fail=m['flipped'],short_link=m['link_short'],break_link=m['link_break'],outside_narrow=m['narrow'],
                full20=m['nb20'],full15=m['nb15'],missing_link=int(w['n_nt'])-1-m['link_count'])
    for i in range(1,5):ints['sugar'+str(i)]=m['sugar_failures'][f"C{i}'"]
    for k in ('pb_pass','pb_n','pb_complete','pb_missing','pb_failed','stereo_ok','lig_chiral_fail','lig_ez_fail','ccd'):
        ints[k]=ligand[k]
    groups={'chem_'+k:(k,chem[k]) for k in ('pb_pass','pb_complete','stereo_ok')}
    groups.update(safe_with_pb=('safe',m['safe_with_pb']),pb_verified=('pb_pass',m['pb_verified']),
                  chemistry=('chemistry',chem['pb_pass'] and chem['stereo_ok']))
    pairs={k:(k,v) for k,v in ints.items()}
    pairs.update(groups)
    def decode(v,y):
        if type(v) is bool:assert y in ('True','False');return y=='True'
        if type(v) is int:return int(y)
        if isinstance(v,list):return loads(y)
        return y
    errors={k:[v,w[q]] for k,(q,v) in pairs.items() if decode(v,w[q])!=v}
    if m['link_bad']!=int(w['short_link'])+int(w['break_link']):errors['link_bad']=True
    floats={'min_link':m['link_min'],'max_link':m['link_max'],'bond_min':m['bond_min'],'bond_max':m['bond_max'],'energy_ratio':ligand['energy_ratio']}
    # rl_min only exists in the local candidate set. For W0 compare when present.
    if m['rl_min'] is not None:floats['closest_RL']=m['rl_min']
    d={k:abs(float(v)-float(w[k])) for k,v in floats.items()}
    return len(pairs)+1,errors,d
def one(job):
    check()
    r,v=job
    f=folder(r,v)
    report=loads((f/'receipt.json').read_bytes())
    assert 'error' not in report and report['pb_policy']=='on' and report['probe_policy']=='off'
    assert report['mode']=={'v4_a':'v4_allh','v31':'v31'}[v] and report['device']=='cpu'
    assert report['operation']=='polish' and report['status'] in ('rollback','unchanged','accepted')
    z=[];mds=[];paths=[f/'receipt.json']
    for phase,label,filename,npz,h in [
        ('before','raw','raw.cif',T/r['raw'],'input_sha256'),
        ('after',v,'polished.cif',W/'poses'/v/r['base']/r['target']/r['seed']/'with_rollback.npz','output_sha256')]:
        m=report[phase];w=scores[r['id'],label]
        cif=f/filename
        assert sha(cif)==report[h] and sha(npz)==w['input_sha']
        md,atoms=read_cif(cif.read_bytes(),npz)
        assert report['entities']['total']==atoms
        paths.extend([cif,npz]);mds.append(md)
        n,errors,d=compare(m,w)
        z.append(dict(**base(r),version=v,status=report['status'],phase=phase,score_version=label,
                      sha256_cif=report[h],sha256_npz=w['input_sha'],atoms=atoms,xyz_exact=True,
                      checks=n,disagreements=len(errors),errors=json.dumps(errors,sort_keys=True),
                      float_checks=len(d),float_max_abs=max(d.values()),**{k+'_abs':e for k,e in d.items()}))
    assert mds[0]==mds[1]
    if report['status']!='accepted':assert report['input_sha256']==report['output_sha256']
    assert bool(report['reasons'])==(report['status']=='rollback')
    return z,{os.path.relpath(p,D):sha(p) for p in paths}
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:
        records=list(ex.map(one,[(r,v) for r in rows for v in ('v4_a','v31')]))
    data=[m for part,_ in records for m in part]
    tsv(D/'checks.tsv',data)
    manifest={p:h for _,item in records for p,h in item.items()}
    for p in (R/'poses.tsv',W/'score/w0.tsv'):
        manifest[os.path.relpath(p,D)]=sha(p)
    (D/'inputs.sha256').write_text(''.join(manifest[p]+'  '+p+'\n' for p in sorted(manifest)))
    out=[]
    for v in ('v4_a','v31'):
        for phase in ('before','after'):
            part=[r for r in data if r['phase']==phase and r['version']==v]
            summary=dict(version=v,phase=phase,n=len(part))
            for status in ('accepted','unchanged','rollback'):summary[status]=sum(m['status']==status for m in part)
            for k in ('checks','disagreements','float_checks'):summary[k]=sum(m[k] for m in part)
            for k in ('min_link','max_link','bond_min','bond_max','closest_RL','energy_ratio'):
                ds=[m[k+'_abs'] for m in part if k+'_abs' in m]
                summary[k+'_n']=len(ds)
                summary[k+'_max_abs']=max(ds)
                summary[k+'_diffs']=sum(x!=0 for x in ds)
            out.append(summary)
            print(summary)
    tsv(D/'checks_summary.tsv',out)
    print('total',len(data),'discrete',sum(m['checks'] for m in data),'diffs',sum(m['disagreements'] for m in data),
          'float',sum(m['float_checks'] for m in data),'max',max(m['float_max_abs'] for m in data))
