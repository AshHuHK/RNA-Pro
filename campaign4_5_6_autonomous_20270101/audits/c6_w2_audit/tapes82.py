"""Compare full native draws and raw CIFs before looking at reference scores."""
from fold82 import *
import reproduce
from Bio import Align
def preflight():
    for fn in ('panel.lock','engine.sha256','writer.sha256'):
        for row in (F/fn).read_text().splitlines():
            h,s=row.split(maxsplit=1);check(F/s,h)
    verify(F/'src')
    r=meta();q=load(F/'fb_rnp_exp_inputs.json')
    assert q==[dict(name=t,sequences=[dict(proteinChain=dict(count=1,sequence=x['protein'])),dict(rnaSequence=dict(count=1,sequence=x['seq']))]) for t,x in r.items()]
    assert set([v['name'] for v in q])==set(f'rx{i:02}' for i in range(1,7))
    ids=read(F/'identity.tsv');assert len(ids)==51 and not any(row['same_annotation']!='False' or float(row['global_identity'])>.25 for row in ids)
def gate(base):
    config('RNP');run=F/('gpuv2' if base=='v2' else 'gpuv1');src=F/'sentinel_rx01'/base;first=new_path(base,'rx01',20270401);g0=run/'gate0'
    while not (first/'SHA256SUMS').exists():stop();time.sleep(5)
    for n in ['input.json','features.json','raw.npz','raw.cif','raw_conf.json','steps.json','pre_cterm.npy','tape.npz','predictions/SHA256SUMS']:
        assert sha(src/n)==sha(first/n)
    a,r=cif62.original(base,'rx01',20270401,src);g=load(g0/'gate.json');check(g0/'tape.npz',r['tape'])
    assert (g['batch'],g['cycles'],g['steps'],g['dtype'],g['c_z'])==(1,10,200,'fp32',256 if base=='v2' else 128)
    assert g['math_sdpa'] and not (g['msa'] or g['rna_msa'] or g['template'] or g['tf32'])
    assert g['verified_before']==g['verified_after']==4174 and g['sha256']==facts.WEIGHTS[base]
    assert g['seed']==20270401 and g['name']=='rx01' and g['weights']==facts.WEIGHTS[base]
    u=load(src/'steps.json');assert len(u)==200 and u==g['native_input_sha256']
    assert sha(src/'pre_cterm.npy')==sha(g0/'native.npy')
    for m,n in [('full',200),('window',66)]:
        k=g[m];assert k['input_sha256']==u and k['exact_steps']==k['updates']==200 and k['vjps']==n
        assert k['max_diff']==0 and not any(k['max_force_grad_dx']) and sha(g0/(m+'.npy'))==sha(g0/'native.npy')
    return dict(base=base,signature=verify(g0)['sha'],weight_tensors=4174,weights=g['weights'],gate_full=200,gate_window=66,exact=200,maximum=0.,**r)
def full():
    preflight();reproduce.folder=new_path
    gates=[]
    for b in ['v2','v1def']:
        gates.append(gate(b));print(stamp(),b,'passed')
    out=[]
    for b,k,s,u in products():
        if b!='v1def':continue
        p=new_path(b,k,s)
        while not (p/'SHA256SUMS').exists():stop();time.sleep(4)
        row=reproduce.paired(k,s);left=arr(p/'tape.npz');q=new_path('v2',k,s)
        right=arr(q/'tape.npz');assert all(eq(left[z],right[z]) for z in left)
        for x in [p,q]:
            z=load(x/'meta.json');assert z['native_rotations_verified']==200 and z['engine_sha']==sha(F/'engine.sha256')
            assert z['features_sha']==row['features'] and z['tape_sha']==row['tape']
        out.append(row);print(stamp(),k,s,len(out))
    assert len(set(v['tape'] for v in out))==len(out)==18
    for f in ['gpuv2','gpuv1']:
        while not (F/f/'SHA256SUMS').exists():stop();time.sleep(4)
        verify(F/f);v=load(F/f/'verified.json')
        assert v['verified_after']==4174 and len(v['inventory'])==19
        for r in v['inventory']:
            p=F/r['path'];check(p/'SHA256SUMS',r['sha']);check(p/'raw.cif',r['cif_sha'])
    preflight()
    tab(D/'gates.tsv',gates);tab(D/'tapes.tsv',out);print('PASS',stamp())
if __name__=='__main__':full()
