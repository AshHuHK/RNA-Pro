"""Independent CPU integrity verification, no reference scores."""
import os,csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from input_xray import describe_xray
D=Path(__file__).resolve().parent
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def obj(p):return json.loads(p.read_bytes())
def check(s):
    for line in s.read_text().splitlines():
        h,p=line.split('  ',1)
        assert sha(s.parent/p)==h,p
def put(s,rows):
    with (D/s).open('x') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)
def main(run):
    for f in ('plan.sha256','physics.sha256','physics/SHA256SUMS','engine.sha256','upstream.sha256','polish.sha256','curation/SHA256SUMS','chem/SHA256SUMS'):
        check(D/f)
    assert sha(D/'hpolish_v3.py')==sha(D.parent/'lig_w1_d4_tfg/hpolish_v3.py')=='d80965479cbb43fdf54556b43aca85702af145bc6fb0cbafbdc19a5521707ee6'
    assert (D/'blind_chem.py').read_text()==(D.parent/'lig_w1_d4_tfg/blind_chem.py').read_text().replace("G=load(B/'graphs.json')","G=load(D/'graphs.json')")
    job=D/run;check(job/'SHA256SUMS');check(job/'gate0/SHA256SUMS')
    host=obj(job/'host.json')
    assert host['verified_before']==4174 and host['params']==464442431 and host['steps']==200 and host['cycles']==10
    assert host['dtype']=='fp32' and host['math_sdpa'] and not (host['msa'] or host['rna_msa'] or host['template'] or host['tf32'])
    v=obj(job/'verified.json');assert len(v['inventory'])==15 and v['verified_after']==4174
    inventory={r['path']:r for r in v['inventory']}
    meta=obj(job/'gate0/gate.json')
    assert meta['verified_after']==4174 and meta['name']=='8HB8' and meta['seed']==20270121
    for key,n in [('full',200),('window',66)]:
        q=meta[key]
        assert q['input_sha256']==meta['native_input_sha256'] and len(q['input_sha256'])==q['exact_steps']==200
        assert q['max_diff']==0 and q['vjps']==n and q['max_force_grad_dx']==[0.,0.,0.]
        assert sha(job/('gate0/'+key+'.npy'))==sha(job/'gate0/native.npy')
    print('Gate0 exact full/window, verified tensors',v['verified_after'])
    spec=obj(D/'chem/features.json')
    roster=list(csv.DictReader((D/'xray_confirm_inputs.tsv').open(),delimiter='\t'))
    report=[];polished=[]
    for t in roster:
        k,seq,c=t['id'],t['seq'].replace(',',''),t['ccd']
        group=[]
        for seed in range(20270121,20270124):
            root=D/'results'/k/str(seed)/'L0'
            check(root/'SHA256SUMS')
            item=inventory[str(root.relative_to(D))]
            assert item['sha']==sha(root/'SHA256SUMS')
            m=obj(root/'meta.json')
            assert m['n_mg']==0 and m['nucleotide_count']==len(seq) and m['ccd']==c and m['seed']==seed
            assert m['roster_sha']==sha(D/'xray_confirm_inputs.tsv') and m['weights']==host['sha256']
            ft=obj(root/'features.json')
            for a,b in [('input_sha','input.json'),('raw_sha','raw.npz'),('conf_sha','raw_conf.json'),('tape_sha','tape.npz'),('trace_sha','steps.json'),('features_sha','features.json')]:
                assert sha(root/b)==m[a] and item.get(a,m[a])==m[a]
            assert obj(root/'input.json')==[describe_xray(t)]
            assert m['atoms_sha']==spec[k]['atom_sha'] and m['atoms']==spec[k]['atoms']
            for a,b in zip(m['chain_layout'],spec[k]['chains'],strict=True):
                assert all(a[f]==b[f] for f in ('tokens','atoms','chain'))
            with np.load(root/'tape.npz',allow_pickle=False) as z:
                assert set(z)=={'schedule','eps0','eps','translation','rotation','sample_id'}
                assert z['schedule'].shape==(201,) and z['eps'].shape==(200,1,m['atoms'],3)
                assert z['sample_id'].dtype==np.int64 and z['sample_id'].shape==(1,)
                assert all(z[a].dtype==np.float32 and np.isfinite(z[a]).all() for a in z if a!='sample_id')
            with np.load(root/'raw.npz',allow_pickle=False) as z:
                assert all(hashlib.sha256(z[a].tobytes()).hexdigest()==h for a,h in m['atoms_sha'].items())
                assert z['xyz'].shape==(1,m['atoms'],3) and np.isfinite(z['xyz']).all() and z['xyz'].dtype==np.float32
                raw=z['xyz'].copy()
                assert m['n_rna']+m['n_lig']+m['n_protein']==m['atoms'] and m['copies']==int(t['n_lig'])
                assert all(seq[i]==a for i,a in zip(z['token'][:m['n_rna']],z['res_name'][:m['n_rna']]))
                if seed==20270121 and k=='8HB8':
                    assert np.array_equal(z['xyz'].view('i4'),np.load(job/'gate0/native.npy').view('i4'))
                    assert m['tape_sha']==meta['tape_sha'] and obj(root/'steps.json')==meta['native_input_sha256']
            conf=obj(root/'raw_conf.json')
            assert np.isfinite(conf['ranking_score']) and conf['ranking_score']==conf['summary_confidence']['ranking_score']
            assert len(obj(root/'steps.json'))==200 and m['vjps']==0 and m['updates']==200
            group.append(dict(id=k,seed=seed,ccd=c,n=len(seq),atoms=m['atoms'],rank_score=conf['ranking_score'],
                tape_sha=m['tape_sha'],features_sha=m['features_sha'],input_sha=m['input_sha'],atom_order_sha=m['atom_order_sha'],
                raw_sha=m['raw_sha'],trace_sha=m['trace_sha'],ref_mask=ft['ref_mask']['sha256'],ref_pos=ft['ref_pos']['sha256']))
            for ver in ('v31','v30'):
                p=D/'poses'/k/str(seed)/ver
                if ver=='v30' and (t['protein'] or ',' in t['seq']):
                    assert not p.exists()
                    continue
                note=obj(p/'polish.json')
                assert note['version']==ver and note['raw_sha']==m['raw_sha']
                assert note['code_sha']==sha(D/('hpolish_v3.py' if ver=='v30' else 'hpolish_v3_1.py'))
                for tag in ('fixed_budget','with_rollback'):
                    f=p/(tag+'.npz')
                    assert sha(f)==note[tag+'_sha']
                    with np.load(f,allow_pickle=False) as z:
                        v=z['xyz'];i=m['n_rna'];j=i+m['n_protein']
                        assert v.dtype==np.float32 and v.shape==raw.shape and np.isfinite(v).all()
                        assert v[:,i:j].tobytes()==raw[:,i:j].tobytes()
                        assert all(hashlib.sha256(z[a].tobytes()).hexdigest()==h for a,h in m['atoms_sha'].items())
                before=note['raw'];fixed=note['fixed_budget']
                assert note['skipped']==before['safe'] and note['rollback']==bool(note['why'])
                if note['skipped'] or note['rollback']:assert note['with_rollback_sha']==m['raw_sha']
                else:
                    assert fixed['safe'] and not fixed['narrow'] and fixed['lig_internal_delta_max']<=2.e-5
                    assert note['with_rollback_sha']==note['fixed_budget_sha']
                end=before if note['rollback'] else fixed
                assert not before['safe'] or end['safe']
                for a in [before,fixed]:
                    assert len(a['chem']['copies'])==int(t['n_lig'])
                    assert all(a['chem'][z]==all(q[z] for q in a['chem']['copies']) for z in ['pb_pass','stereo_ok','pb_complete'])
                polished.append(dict(id=k,seed=seed,version=ver,skip=note['skipped'],rollback=note['rollback'],why=','.join(note['why']),
                    max_move=fixed['max_move'],ligand_move=fixed['lig_move'],shape_error=fixed['lig_internal_delta_max'],
                    **{tag+'_'+q:item[q] for tag,item in [('raw',before),('fixed',fixed),('accepted',end)] for q in ('safe','nb15','nb20','narrow','bond_bad','flipped')},
                    **{tag+'_'+q:item['chem'][q] for tag,item in [('raw',before),('fixed',fixed),('accepted',end)] for q in ('pb_pass','pb_complete','stereo_ok')}))
        for i,row in enumerate(sorted(group,key=lambda q:(-q['rank_score'],q['seed'])),1):
            row['rank']=i
            report.append(row)
    assert len(report)==len({r['tape_sha'] for r in report})==15
    assert len(polished)==21 and len(list((D/'poses').glob('*/*/*/polish.json')))==21
    for r in polished:
        r['rank']=next(q['rank'] for q in report if (q['id'],q['seed'])==(r['id'],r['seed']))
        if r['version']=='v30':
            a=next(q for q in polished if q['id']==r['id'] and q['seed']==r['seed'] and q['version']=='v31')
            assert all(a[k]==v for k,v in r.items() if k.startswith('raw_'))
    for ver in ('v30','v31'):
        for code in ['all']+[t['id'] for t in roster]:
            for top in (1,3):
                rows=[q for q in polished if q['version']==ver and (q['id']==code or code=='all') and q['rank']<=top]
                if not rows:continue
                keys='raw_safe accepted_safe raw_nb20 accepted_nb20 raw_pb_pass accepted_pb_pass accepted_pb_complete rollback'.split()
                print(ver,code,top,len(rows),{k:sum(q[k] for q in rows) for k in keys})
    put('matrix.tsv',report);put('decisions.tsv',polished)
    print('PASS',len(report),len(polished))
if __name__=='__main__':main(sys.argv[1])
