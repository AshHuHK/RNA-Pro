"""Independent CIF syntax/identity/replay audit. No reference structure or accuracy metrics."""
import argparse,csv,hashlib,io,json,statistics
from collections import Counter
from pathlib import Path
import numpy as np
import gemmi

D=Path(__file__).resolve().parent
T=D.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return list(csv.DictReader((D/p).open(),delimiter='\t'))
def put(p,b):
    if (D/p).exists(): assert (D/p).read_bytes()==b
    else:
        with (D/p).open('xb') as f:f.write(b)
def tsv(p,data):
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(data[0]),delimiter='\t',lineterminator='\n')
    w.writeheader();w.writerows(data)
    put(p,f.getvalue().encode())
def parse(path):
    doc=gemmi.cif.read_file(str(path))
    b=doc.sole_block()
    loop=b.find_loop('_atom_site.Cartn_x').get_loop()
    values=np.asarray(loop.values,dtype=object).reshape(loop.length(),loop.width())
    axes=[loop.tags.index('_atom_site.Cartn_'+q) for q in 'xyz']
    xyz=values[:,axes].astype(np.float32)
    assert np.isfinite(xyz).all()
    # Blank only the Cartesian columns and require equivalent entire-model serialization.
    for k in axes:
        for i in range(loop.length()):loop[i,k]='0'
    return xyz,doc.as_string()
def verify_rec(r,orig,meta):
    path=D/r['receipt']
    assert sha(path)==r['receipt_sha']
    q=json.loads(path.read_text())
    assert q['method_sha']==sha(D/'minimize.py')
    assert q['input_sha']==r['input_sha'] and q['status']==r['status']
    if q['status']=='crash':return None
    assert q['platform_requested']=='CPU' and set(q['allowed_platforms'])=={'Reference','CPU'}
    assert q['xyz32_sha']==hashlib.sha256(orig.tobytes()).hexdigest()
    assert q['n_heavy']==len(orig) and q['restraint_k_kj_mol_nm2']==4184.0
    assert q['max_iterations']==200 and q['tolerance_kj_mol_nm']==10.
    if q['status']=='param_fail':
        assert int(r['exitcode'])==2 and not r['output'] and not r['output_sha']
        return None
    assert q['status']=='success' and int(r['exitcode'])==0
    assert q['platform']=='CPU' and q['context_properties']=={'Threads':'1','DeterministicForces':'true'}
    assert q['output_sha']==r['output_sha']==sha(D/r['output'])
    arr,meta2=parse(D/r['output'])
    assert arr.shape==orig.shape and meta==meta2,r['case_id']
    assert q['output_xyz32_sha']==hashlib.sha256(arr.tobytes()).hexdigest()
    return arr

def summary(values):
    out=[]
    for key in ('rnp_v2','rnp_v1def','rnp','monomer','w0','all'):
        group=[r for r in values if key in ('all',r['panel'],r['panel']+'_'+r['base'])]
        n=len(group)
        count=Counter(r['status'] for r in group)
        assert n==sum(count[f] for f in ('success','param_fail','crash'))
        good=[r for r in group if r['status']=='success']
        def md(q,field):
            return statistics.median(float(r[field]) for r in q) if q else ''
        out.append(dict(group=key,n=n,success=count['success'],param_fail=count['param_fail'],crash=count['crash'],
                        cold_wall_median_s=md(group,'elapsed_s'),success_wall_median_s=md(good,'elapsed_s'),
                        worker_median_s=md(group,'process_s'),minimize_median_s=md(good,'minimize_s')))
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repeat',action='store_true')
    args=ap.parse_args()
    for line in (D/'method.sha256').read_text().splitlines():
        h,p=line.split('  ',1);assert sha(D/p)==h
    inp=rows('inputs.tsv');main=rows('manifest.tsv')
    assert len(inp)==len(main)==len({r['case_id'] for r in inp})==65
    assert Counter(r['panel'] for r in inp)=={'rnp':30,'monomer':27,'w0':8}
    if args.repeat:
        replay=rows('repeat.tsv')
        assert len(replay)==65
    verified=[];repeated=[]
    for i,(r,m) in enumerate(zip(inp,main,strict=True)):
        assert all(m[k]==v for k,v in r.items())
        assert sha(T/r['source'])==r['source_sha']
        assert sha(D/r['input'])==r['input_sha']
        a,meta=parse(D/r['input'])
        b=verify_rec(m,a,meta)
        verified.append(dict(case_id=r['case_id'],panel=r['panel'],base=r['base'],status=m['status'],
                             heavy_atoms=len(a),original_order='yes' if b is not None else 'NA',
                             metadata_match='yes' if b is not None else 'NA'))
        if args.repeat:
            rep=replay[i]
            assert all(rep[k]==v for k,v in r.items())
            c=verify_rec(rep,a,meta)
            comparable=b is not None and c is not None
            p,q=[json.loads((D/x['receipt']).read_text()) for x in (m,rep)]
            repeated.append(dict(case_id=r['case_id'],panel=r['panel'],base=r['base'],status=m['status'],
                repeat_status=rep['status'],status_same=int(m['status']==rep['status']),
                error_same=int(p.get('error')==q.get('error')),both_success=int(comparable),
                output_byte_identical=int(m['output_sha']==rep['output_sha']) if comparable else '',
                max_abs_A=float(np.max(np.abs(b-c))) if comparable else ''))
    tsv('integrity.tsv',verified)
    tsv('timings.tsv',summary(main))
    if args.repeat:
        tsv('reproducibility.tsv',repeated)
        tsv('timings_repeat.tsv',summary(replay))
    print('PASS 65 inputs, complete fail-inclusive denominators and output checks, replay',args.repeat)
if __name__=='__main__':main()
