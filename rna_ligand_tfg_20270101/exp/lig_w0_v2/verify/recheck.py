"""CPU recheck inputs, tapes, Gate 0, outputs and manifests. Does not read structural labels."""
from pathlib import Path
import csv,hashlib,json,sys,os
import numpy as np

assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
HERE=Path(__file__).resolve().parent
W=HERE.parent
D=W.parents[1]
ROSTER=D/'audits/lig_b43_review/w0_inputs.tsv'
TABLE_SHA='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
ARMS=('L0','L0_MG2')
FILES={'input.json','features.json','tape.npz','raw.npz','raw_conf.json','meta.json','steps.json'}
MODELS={'v2':('protenix-v2','8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599',256,464442431),
        'v1def':('protenix_base_default_v1.0.0','2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04',128,368484735)}
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def same(a,b):return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def manifest(d,names):
    m=d/'SHA256SUMS'
    assert {p.name for p in d.iterdir() if p.is_file()}==names|{'SHA256SUMS'},d
    lines=m.read_text().splitlines()
    assert len(lines)==len(names)>0 and set(lines)=={sha(d/n)+'  '+n for n in names},d
    return sha(m)
def check_host(job,flavor):
    h=read(job/'host.json')
    n,w,c,p=MODELS[flavor]
    assert (h['model'],h['sha256'],h['c_z'],h['params'])==(n,w,c,p)
    assert set(h['model_dims'].values())=={c} and h['template_blocks']==2
    assert h['verified_before']==4174 and (h['cycles'],h['steps'],h['batch'])==(10,200,1)
    assert not any(h[k] for k in ('msa','rna_msa','template','tf32')) and h['math_sdpa'] and h['dtype']=='fp32'
    assert h['skip_amp']['sample_diffusion'] and h['skip_amp']['confidence_head']
    assert h['input_sha']==TABLE_SHA and h['src_sha']==sha(W/'src/SHA256SUMS')
    return h

def check_gate(job,kind,arm,host):
    d=job/kind
    manifest(d,{'gate.json','tape.npz','native.npy','full.npy','window.npy'})
    g=read(d/'gate.json')
    assert g['name']=='7EOI' and g['seed']==20270101
    assert g['arm']==arm.name and g['sha256']==host['sha256']
    assert g['verified_before']==g['verified_after']==4174 and g['tape_sha']==sha(d/'tape.npz')
    assert g['randn_replay_calls']==(401 if kind=='L0_MG2_paired' else 0)
    a=read(arm/'meta.json')
    assert g['features_sha']==a['features_sha'] and g['atoms_sha']==a['atoms_sha']
    for mode,indices in [('full',range(200)),('window',range(94,160))]:
        q=g[mode]
        assert q['updates']==q['exact_steps']==200 and q['max_diff']==0 and q['vjps']==len(indices)
        assert [s['i'] for s in q['steps']]==list(indices)
        assert all(s['actual_rms']==s['vjp_rms']==0 for s in q['steps'])
        assert q['input_sha256']==g['native_input_sha256'] and len(set(q['input_sha256']))==200
        assert q['max_force_grad_dx']==[0.,0.,0.] and sha(d/(mode+'.npy'))==sha(d/'native.npy')
    if kind.endswith('_paired'):
        assert sha(arm/'tape.npz')==g['tape_sha']
        assert read(arm/'steps.json')==g['native_input_sha256']
        with np.load(arm/'raw.npz',allow_pickle=False) as raw:assert same(raw['xyz'],np.load(d/'native.npy',allow_pickle=False))
    else:assert sha(arm/'tape.npz')!=g['tape_sha']
    print(job.name,kind,'native / full / window exact, 200 step inputs equal',sha(d/'native.npy'))

def item(d,host,row,seed,base):
    h=manifest(d,FILES)
    meta=read(d/'meta.json')
    name,seq,lig=row['id'],row['seq'],row['ccd']
    nmg=2 if d.name=='L0_MG2' else 0
    req=[{'rnaSequence':{'count':1,'sequence':seq}},{'ligand':{'count':1,'ligand':'CCD_'+lig}}]
    if nmg:req.append({'ion':{'count':2,'ion':'MG'}})
    assert read(d/'input.json')==[{'name':'rna_ligand','sequences':req}]
    assert (meta['name'],meta['seed'],meta['arm'],meta['ccd'])==(name,seed,d.name,lig)
    assert meta['weights']==host['sha256'] and meta['model']==host['model']
    assert meta['src_sha']==host['src_sha'] and meta['roster_sha']==TABLE_SHA and meta['ccd_sha']==host['ccd']
    assert meta['seq_sha']==hashlib.sha256(seq.encode()).hexdigest() and len(seq)==meta['nucleotide_count']
    assert meta['ref_conf_type']=='rdkit' and meta['ref_conf_id']>=0
    assert meta['msa_rows']==1 and not any(meta['template_active'].values()) and meta['vjps']==0 and meta['updates']==200
    for k,f in [('raw','raw.npz'),('conf','raw_conf.json'),('tape','tape.npz'),('input','input.json'),('features','features.json'),('trace','steps.json')]:
        assert sha(d/f)==meta[k+'_sha']
    assert len(set(read(d/'steps.json')))==200
    ft=read(d/'features.json')
    rebuilt,=[u for u in read(HERE/'input_hashes.json') if (u['name'],u['seed'],u['arm'])==(name,seed,d.name)]
    assert len(rebuilt)==10 and all(ft[k]['sha256']==v for k,v in rebuilt.items() if k not in ('name','seed','arm'))
    assert all(k in ft for k in ('ref_pos','ref_mask','ref_atom_name_chars','ref_element','atom_to_token_idx'))
    assert all(v['dtype'] not in ('torch.bfloat16','torch.float16','torch.float64') for v in ft.values())
    n=meta['atoms']
    nr=meta['n_rna']
    assert ft['ref_pos']['shape']==[n,3] and ft['ref_mask']['shape']==[n]
    assert n==nr+meta['n_lig']+nmg and meta['n_mg']==nmg
    with np.load(d/'raw.npz',allow_pickle=False) as payload:
        xyz=payload['xyz']; arr={k:payload[k] for k in payload if k!='xyz'}
    assert xyz.dtype==np.float32 and xyz.shape==(1,n,3) and np.isfinite(xyz).all()
    assert {k:digest(v) for k,v in arr.items()}==meta['atoms_sha']
    assert set(arr['res_name'][nr:n-nmg])=={lig} and all(seq[i]==b for i,b in zip(arr['token'][:nr],arr['res_name'][:nr]))
    if nmg:assert [x.upper() for x in arr['element'][-2:]]==['MG','MG']
    assert all(v.shape==(n,) for v in arr.values()) and len(set(arr['chain_id']))==2+nmg
    with np.load(d/'tape.npz',allow_pickle=False) as tape:
        t={k:tape[k] for k in tape}
    assert set(t)=={'eps0','eps','rotation','translation','schedule','sample_id'}
    assert all(np.isfinite(v).all() and v.dtype==(np.int64 if k=='sample_id' else np.float32) for k,v in t.items())
    assert t['eps'].shape==(200,1,n,3) and t['eps0'].shape==(1,n,3)
    if nmg:
        pa,pt,ph=base
        assert meta['shared_prefix_tape_sha']==ph
        assert all(same(v,arr[k][:-2]) for k,v in pa.items())
        assert all(same(v,t[k][...,:-2,:] if k in ('eps','eps0') else t[k]) for k,v in pt.items())
    else:assert meta['shared_prefix_tape_sha']==meta['tape_sha']
    c=read(d/'raw_conf.json')
    assert all(np.isfinite(c[k]) for k in ('ranking_score','gpde','plddt','pde','pae'))
    assert len(c['per_atom_plddt'])==len(c['atom_to_token_idx'])==n
    assert np.array_equal(np.array(c['atom_to_token_idx']),arr['token'])
    for k in ('pair_pae','pair_pde'):
        mat=np.asarray(c[k],dtype=np.float32)
        assert mat.shape==(len(seq)+meta['n_lig']+nmg,)*2 and np.isfinite(mat).all()
    result=dict(model=meta['model'],name=name,seed=seed,arm=d.name,ccd=lig,n_rna=nr,n_lig=meta['n_lig'],n_mg=nmg,
                path=str(d.relative_to(W)),manifest=h,atom_order_sha=meta['atom_order_sha'],ref_pos=ft['ref_pos']['sha256'],
                ref_mask=ft['ref_mask']['sha256'],**{k:meta[k] for k in ('input_sha','features_sha','tape_sha','trace_sha','raw_sha','conf_sha')})
    return result,(arr,t,meta['tape_sha'])

def main(jobs,smoke=False):
    assert sha(ROSTER)==TABLE_SHA
    with ROSTER.open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==8
    manifest(W/'src',{'host_v1.py','host_v2.py','run_lig.py','loop_c.py','confidence.py'})
    results=[]
    pairs=[]
    for arg in jobs:
        flavor='v1def' if arg.startswith('v1def') else 'v2'
        job=W/arg
        host=check_host(job,flavor)
        sent=W/('sentinel_7eoi' if flavor=='v2' else 'sentinel_7eoi_v1def')
        for kind,arm in [('L0_paired','L0'),('L0_MG2_native','L0_MG2'),('L0_MG2_paired','L0_MG2')]:
            if smoke and not (sent/arm/'SHA256SUMS').exists():continue
            check_gate(job,kind,sent/arm,host)
        expected=[]
        for row in rows:
            name=row['id']
            for seed in range(20270101,20270104):
                s=name=='7EOI' and seed==20270101
                if flavor=='v1def' and not s:continue
                root=sent if s else W/'results'/name/str(seed)
                base=None
                for arm in ARMS:
                    path=root/arm
                    if smoke and not (path/'SHA256SUMS').exists():continue
                    a,base=item(path,host,row,seed,base)
                    if s and flavor=='v2':
                        assert manifest(W/'results'/name/str(seed)/arm,FILES)==a['manifest']
                    if arm=='L0_MG2':pairs.append((flavor,name,seed))
                    results.append(a)
                    expected.append(dict(name=name,seed=seed,arm=arm,path=a['path'],sha=a['manifest'],
                        **{k:a[k] for k in ('raw_sha','conf_sha','features_sha','tape_sha','trace_sha')}))
        if smoke:continue
        manifest(job,{'verified.json','host.json'})
        manifest(sent,{'checks.json'})
        report=read(job/'verified.json')
        assert report['verified_after']==4174 and report['src_sha']==host['src_sha']
        assert sorted(report['inventory'],key=lambda r:r['path'])==sorted(expected,key=lambda r:r['path'])
        assert len(expected)==(2 if flavor=='v1def' else 48)
        assert read(sent/'checks.json')==[r for r in expected if r['name']=='7EOI' and r['seed']==20270101]
        print(flavor,len(expected),'complete')
    print('trajectories',len(results),'complete pairs',len(pairs))
    if smoke:return
    assert len(results)==50 and len(set(pairs))==25
    for arm in ARMS:
        a,b=[r for r in results if r['name']=='7EOI' and r['arm']==arm and r['seed']==20270101]
        assert a['model']!=b['model']
        for k in ('input_sha','atom_order_sha','ref_pos','ref_mask','tape_sha'):
            assert a[k]==b[k],(arm,k)
        print(arm,'v2/v1 same input, atom order, reference feature positions, masks and tape',
            'all features equal',a['features_sha']==b['features_sha'])
    with (HERE/'matrix.tsv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(results)
if __name__=='__main__':main([s for s in sys.argv[1:] if s!='--smoke'],'--smoke' in sys.argv)
