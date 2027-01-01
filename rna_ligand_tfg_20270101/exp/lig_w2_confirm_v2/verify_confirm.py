"""Independent CPU integrity verification, no reference scores."""
import os,csv,json,hashlib,sys
from pathlib import Path
import numpy as np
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
    for f in ('panel.sha256','engine.sha256','upstream.sha256','polish.sha256','curation/SHA256SUMS','ccd_check/SHA256SUMS'):
        check(D/f)
    assert sha(D/'hpolish_v3.py')==sha(D.parent/'lig_w1_d4_tfg/hpolish_v3.py')=='d80965479cbb43fdf54556b43aca85702af145bc6fb0cbafbdc19a5521707ee6'
    assert (D/'blind_chem.py').read_text()==(D.parent/'lig_w1_d4_tfg/blind_chem.py').read_text().replace("G=load(B/'graphs.json')","G=load(D/'graphs.json')")
    job=D/run;check(job/'SHA256SUMS');check(job/'gate0/SHA256SUMS')
    host=obj(job/'host.json')
    assert host['verified_before']==4174 and host['params']==464442431 and host['steps']==200 and host['cycles']==10
    assert host['dtype']=='fp32' and host['math_sdpa'] and not (host['msa'] or host['rna_msa'] or host['template'] or host['tf32'])
    v=obj(job/'verified.json');assert len(v['inventory'])==12 and v['verified_after']==4174
    inventory={r['path']:r for r in v['inventory']}
    meta=obj(job/'gate0/gate.json')
    assert meta['verified_after']==4174 and meta['name']=='7FHI' and meta['seed']==20270111
    for key,n in [('full',200),('window',66)]:
        q=meta[key]
        assert q['input_sha256']==meta['native_input_sha256'] and len(q['input_sha256'])==q['exact_steps']==200
        assert q['max_diff']==0 and q['vjps']==n and q['max_force_grad_dx']==[0.,0.,0.]
        assert sha(job/('gate0/'+key+'.npy'))==sha(job/'gate0/native.npy')
    print('Gate0 exact full/window, verified tensors',v['verified_after'])
    spec=obj(D/'ccd_check/features.json')
    roster=list(csv.DictReader((D/'confirm_inputs.tsv').open(),delimiter='\t'))
    report=[];polished=[]
    for t in roster:
        k,seq,c=t['id'],t['seq'],t['ccd']
        group=[]
        for seed in range(20270111,20270114):
            root=D/'results'/k/str(seed)/'L0'
            p=D/'poses/v2'/k/str(seed)/'NoForce'
            check(root/'SHA256SUMS')
            item=inventory[str(root.relative_to(D))]
            assert item['sha']==sha(root/'SHA256SUMS')
            m=obj(root/'meta.json')
            assert m['n_mg']==0 and m['nucleotide_count']==len(seq) and m['ccd']==c and m['seed']==seed
            assert m['roster_sha']==sha(D/'confirm_inputs.tsv') and m['weights']==host['sha256']
            ft=obj(root/'features.json')
            for a,b in [('input_sha','input.json'),('raw_sha','raw.npz'),('conf_sha','raw_conf.json'),('tape_sha','tape.npz'),('trace_sha','steps.json'),('features_sha','features.json')]:
                assert sha(root/b)==m[a] and item.get(a,m[a])==m[a]
            assert obj(root/'input.json')==[dict(name='rna_ligand',sequences=[
                dict(rnaSequence=dict(sequence=seq,count=1)),dict(ligand=dict(ligand='CCD_'+c,count=1))])]
            with np.load(root/'tape.npz',allow_pickle=False) as z:
                assert set(z)=={'schedule','eps0','eps','translation','rotation','sample_id'}
                assert z['schedule'].shape==(201,) and z['eps'].shape==(200,1,m['atoms'],3)
                assert z['sample_id'].dtype==np.int64 and z['sample_id'].shape==(1,)
                assert all(z[a].dtype==np.float32 and np.isfinite(z[a]).all() for a in z if a!='sample_id')
            with np.load(root/'raw.npz',allow_pickle=False) as z:
                assert all(hashlib.sha256(z[a].tobytes()).hexdigest()==h for a,h in m['atoms_sha'].items())
                assert z['xyz'].shape==(1,m['atoms'],3) and np.isfinite(z['xyz']).all() and z['xyz'].dtype==np.float32
                assert m['n_rna']==spec[c]['n_rna'] and m['atoms']==spec[c]['n_atoms']
                assert list(z['atom_name'][m['n_rna']:])==spec[c]['names']
                assert all(seq[i]==a for i,a in zip(z['token'][:m['n_rna']],z['res_name'][:m['n_rna']]))
                if seed==20270111 and k=='7FHI':
                    assert np.array_equal(z['xyz'].view('i4'),np.load(job/'gate0/native.npy').view('i4'))
                    assert m['tape_sha']==meta['tape_sha'] and obj(root/'steps.json')==meta['native_input_sha256']
            conf=obj(root/'raw_conf.json')
            assert np.isfinite(conf['ranking_score']) and conf['ranking_score']==conf['summary_confidence']['ranking_score']
            assert len(obj(root/'steps.json'))==200 and m['vjps']==0 and m['updates']==200
            group.append(dict(id=k,seed=seed,ccd=c,n=len(seq),atoms=m['atoms'],rank_score=conf['ranking_score'],
                tape_sha=m['tape_sha'],features_sha=m['features_sha'],input_sha=m['input_sha'],atom_order_sha=m['atom_order_sha'],
                raw_sha=m['raw_sha'],trace_sha=m['trace_sha'],ref_mask=ft['ref_mask']['sha256'],ref_pos=ft['ref_pos']['sha256']))
            note=obj(p/'polish.json')
            for tag in ('raw','fixed_budget','with_rollback'):
                assert sha(p/(tag+'.npz'))==note[tag+'_sha']
            assert m['raw_sha']==note['raw_sha']
            before=note['raw'];fixed=note['fixed_budget']
            assert note['skipped']==before['safe'] and note['rollback']==bool(note['why'])
            if note['skipped'] or note['rollback']:assert note['with_rollback_sha']==m['raw_sha']
            else:
                assert fixed['safe'] and not fixed['narrow']
                assert note['with_rollback_sha']==note['fixed_budget_sha']
            end=before if note['rollback'] else fixed
            assert not before['safe'] or end['safe']
            polished.append(dict(id=k,seed=seed,skip=note['skipped'],rollback=note['rollback'],why=','.join(note['why']),
                  max_move=fixed['max_move'],ligand_move=fixed['lig_move'],shape_error=fixed['lig_internal_delta_max'],
                  **{tag+'_'+q:item[q] for tag,item in [('raw',before),('fixed',fixed),('accepted',end)] for q in ('safe','nb15','nb20','narrow','bond_bad','flipped')},
                  **{tag+'_'+q:item['chem'][q] for tag,item in [('raw',before),('fixed',fixed),('accepted',end)] for q in ('pb_pass','pb_complete','lig_chiral_fail','lig_ez_fail')}))
        assert len({r['atom_order_sha'] for r in group})==1 and len({r['tape_sha'] for r in group})==3
        for j,r in enumerate(sorted(group,key=lambda q:(-q['rank_score'],q['seed'])),1):r['rank']=j
        report.extend(group)
    assert len(report)==len(polished)==12
    print('skip',sum(q['skip'] for q in polished),'rollback',sum(q['rollback'] for q in polished))
    print('PB/safety only',sum(q['raw_safe'] for q in polished),sum(q['accepted_safe'] for q in polished))
    print('Verified',len(report),'shared inputs, tapes and outputs, no reference scoring')
    put('matrix.tsv',report);put('decisions.tsv',polished)
if __name__=='__main__':main(sys.argv[1])
