"""Prediction-only integrity and ranking. Never reads CLI outputs or reference labels."""
from pathlib import Path as P
import csv,json,hashlib,sys,os
import numpy as np
D=P(__file__).resolve().parent
assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def verify(file):
    for line in file.read_text().splitlines():
        h,p=line.split('  ',1)
        assert sha(file.parent/p)==h,p
def write(p,rows):
    with p.open('x') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)

def check_gate(root,host):
    gate=root/'gate0'
    verify(gate/'SHA256SUMS');verify(root/'SHA256SUMS')
    c=load(gate/'gate.json');meta=load(root/'host.json')
    assert meta['sha256']==host
    assert meta['batch']==1 and meta['steps']==200 and meta['cycles']==10
    assert meta['dtype']=='fp32' and meta['math_sdpa']
    assert not any(meta[k] for k in ['template','msa','rna_msa','tf32'])
    assert c['verified_after']==meta['verified_before']==4174
    assert c['name']=='fb01' and c['seed']==20270201 and sha(gate/'tape.npz')==c['tape_sha']
    for mode,n in [('full',200),('window',66)]:
        q=c[mode]
        assert q['max_diff']==0 and q['vjps']==n and q['exact_steps']==200
        assert q['max_force_grad_dx']==[0.,0.,0.]
        assert q['input_sha256']==c['native_input_sha256'] and sha(gate/(mode+'.npy'))==sha(gate/'native.npy')
    print(root.name,'zero VJP pass',host,c['tape_sha'])
    return c

def check_output(folder,r,host):
    verify(folder/'SHA256SUMS')
    verify(folder/'predictions/SHA256SUMS')
    assert sha(folder/'SHA256SUMS')==r['sha']
    desc=inputs[r['name']]
    assert load(folder/'input.json')==[desc]
    m=load(folder/'meta.json')
    assert m['native_randn_verified']==401 and m['weights']==host
    assert not m['template_active'] or not any(m['template_active'].values())
    assert m['msa_rows']==1 and m['input_list_sha']==sha(D/'foldbench_inputs.json')
    assert m['name']==r['name'] and m['seed']==r['seed'] and m['sentinel']==r['sentinel']
    for name,prop in [('features.json','features_sha'),('input.json','input_sha'),('predictions/SHA256SUMS','official_sha'),
        ('raw.cif','cif_sha'),('tape.npz','tape_sha'),('raw.npz','raw_sha'),('raw_conf.json','conf_sha'),('steps.json','trace_sha')]:
        assert sha(folder/name)==m[prop]==r.get(prop,m[prop])
    assert m['cif_sha']==sha(folder/'predictions'/(m['name']+'_sample_0.cif'))
    steps=load(folder/'steps.json')
    assert len(steps)==len(set(steps))==200
    q=load(folder/'raw_conf.json')
    assert q['ranking_score']==m['ranking_score']==r['rank_score'] and np.isfinite(r['rank_score'])
    assert len(q['per_atom_plddt'])==m['atoms']
    with np.load(folder/'raw.npz',allow_pickle=False) as z:
        for k,h in m['atoms_sha'].items():
            assert hashlib.sha256(z[k].tobytes()).hexdigest()==h
        x=z['xyz'];pre=np.load(folder/'pre_cterm.npy',allow_pickle=False)
        assert x.dtype==pre.dtype==np.float32 and x.shape==pre.shape==(1,m['atoms'],3)
        assert np.isfinite(x).all() and np.isfinite(pre).all()
        changed=np.flatnonzero((pre!=x).any(2).ravel()).tolist()
        assert changed==m['cterm_atom_indices'] and len(changed)<=2
        assert all(z['atom_name'][j] in ('O','OXT') for j in changed)
        assert np.array_equal(np.unique(z['token']),np.arange(m['n_tokens']))
    with np.load(folder/'tape.npz',allow_pickle=False) as tape:
        assert set(tape)=={'eps','eps0','rotation','translation','schedule','sample_id'}
        assert tape['eps'].shape==(200,1,m['atoms'],3)
        assert all(tape[k].dtype==np.float32 and np.isfinite(tape[k]).all() for k in tape if k!='sample_id')
        assert tape['schedule'].shape==(201,)
        assert tape['rotation'].shape==(200,1,3,3)
    if m['sentinel']:
        assert steps==gate['native_input_sha256'] and m['tape_sha']==gate['tape_sha']
        assert pre.tobytes()==np.load(job/'gate0/native.npy').tobytes()
    return m

if __name__=='__main__':
    for f in ('engine.sha256','writer.sha256'):verify(D/f)
    inputs={r['name']:r for r in load(D/'foldbench_inputs.json')}
    rows=[];sent={}
    for run,flavor,h in zip(sys.argv[1:],['v1def','v2'],[
        '2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04',
        '8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599'],strict=True):
        job=D/run
        gate=check_gate(job,h)
        ver=load(job/'verified.json')
        assert ver['verified_after']==4174 and len(ver['inventory'])==(1 if flavor=='v1def' else 28)
        for r in ver['inventory']:
            folder=D/r['path'];m=check_output(folder,r,h)
            if r['sentinel']:
                assert folder==D/'sentinel_fb01'/flavor
                sent[flavor]=m
                continue
            name=r['name']
            assert folder==D/'results'/name/str(r['seed'])
            group='sensitivity' if name in ('fb03','fb09') else 'primary'
            row=dict(name=name,seed=m['seed'],group=group,kind='rna' if m['n_protein']==0 else 'rnp',
                atoms=m['atoms'],tokens=m['n_tokens'],rank_score=r['rank_score'],cterm=len(m['cterm_atom_indices']),
                cterm_max_component=m['cterm_max_abs'],sample_seconds=m['elapsed_s'])
            for k in ['input_sha','features_sha','cif_sha','tape_sha','raw_sha','conf_sha','trace_sha']:
                row[k]=m[k]
                if name=='fb01' and m['seed']==20270201:assert m[k]==sent['v2'][k]
            rows.append(row)
    for k in ('input_sha','tape_sha','atoms_sha'):
        assert sent['v1def'][k]==sent['v2'][k]
    assert len(rows)==len({r['tape_sha'] for r in rows})==27
    for name in inputs:
        byname=[r for r in rows if r['name']==name]
        assert sorted(r['seed'] for r in byname)==[20270201,20270202,20270203]
        for i,r in enumerate(sorted(byname,key=lambda q:(-q['rank_score'],q['seed'])),1):r['rank']=i
    write(D/'matrix.tsv',rows)
    print('PASS native generation and ranking',len(rows),sum(r['atoms'] for r in rows),sum(r['cterm'] for r in rows))
