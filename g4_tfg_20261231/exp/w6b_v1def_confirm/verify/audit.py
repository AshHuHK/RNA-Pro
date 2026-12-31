"""Verify no-force v1-default outputs, historical noise and geometry. No reference structures."""
from pathlib import Path
import csv, json, os, sys, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
W=HERE.parent
E=W.parent
D=E.parent
sys.path.insert(0,str(W/'cpu'))
from checks import evaluate
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
JOB=W/sys.argv[1]
assert JOB.parent==W and JOB.name.startswith('v1run') and JOB.name.isalnum()
POST_NEG={'9L6X_B','8K30_A','6XJQ_A'}
NEG=POST_NEG|{'2HW8_B','1I6U_C','6D12_C','1YKV_B','2D6F_E','1J2B_C','3AM1_B','3ADD_C','4L81_A','4OQU_A'}
SHA='2b7d5a8b30494514fc47fd2271a16260528cdba170ba09cc112fdecd8f85ec04'
FILES={'meta.json','step_stats.json','tail.json','raw.npz','polished.npz','raw_conf.json','polished_conf.json'}
with_ions=FILES|{'raw_ions.npz','polished_ions.npz'}
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def match(x,y):
    return x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
def manifest(d,names):
    lines=(d/'SHA256SUMS').read_text().splitlines()
    assert {p.name for p in d.iterdir() if p.is_file()}==names|{'SHA256SUMS'},d
    assert len(lines)==len(names)>0 and set(lines)=={digest(d/n)+'  '+n for n in names},d
    return digest(d/'SHA256SUMS')
def historical(n,seed,ent):
    if n not in NEG:
        assert seed in (20261240,20261241)
        return '',''
    assert seed==20261231
    root=E/'w2_w3_controls'
    rel=Path('negative')/n/str(seed)/(ent+'_tape.npz')
    assert digest(root/'SHA256SUMS')=='0ede0b39b7d220f16ec28d38818f39aaa70076c57031843c87acb424f09b497e'
    assert read(root/rel.parent/(ent+'_input.json'))==read(W/'results'/n/str(seed)/(ent+'_input.json'))
    p=root/rel
    h=digest(p)
    assert any(line in {f'{h}  {rel}',f'{h}  ./{rel}'} for line in (root/'SHA256SUMS').read_text().splitlines()),p
    return str(p.relative_to(D)),h
def load_sequences():
    seqs={}
    for path,h in (('b03_panel_audit/runlist_Post21.tsv','36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343'),
                   ('b18_w2_w3_audit/w3_sequences.tsv','638f0926d7aaea93ff0c2d8effa5c747e7e1f2bfe557607d28504c3022571600')):
        p=D/'audits'/path
        assert digest(p)==h
        with p.open() as f:
            for r in csv.DictReader(f,delimiter='\t'):
                n=r['id']
                assert path.startswith('b18')==(n in NEG)
                assert n not in seqs and hashlib.sha256(r['sequence'].encode()).hexdigest()==r['sha256']
                seqs[n]=r['sequence']
    assert len(seqs)==25 and len(NEG)==len({seqs[n] for n in NEG})==13 and NEG<=seqs.keys()
    return seqs
def check_gate():
    host=read(JOB/'host.json')
    assert host['sha256']==SHA and host['model']=='protenix_base_default_v1.0.0' and host['params']==368484735
    assert host['c_z']==128 and host['verified_before']==4174 and host['template_blocks']==2
    assert not any(host['scale_up'].values()) and host['c_m']==64 and host['diffusion_batch_size']==48
    assert set(host['model_dims'].values())=={128}
    assert (host['batch'],host['steps'],host['cycles'])==(1,200,10)
    assert host['math_sdpa'] and host['dtype']=='fp32' and all(host['skip_amp'].values())
    assert not any(host[k] for k in ('tf32','msa','rna_msa','template'))
    for case in ('gate_native','gate_shared'):
        d=JOB/case
        manifest(d,{'native.npy','full.npy','window.npy','gate.json','K2_tape.npz'})
        j=read(d/'gate.json')
        assert (j['name'],j['entity'],j['seed'])==('7Q48','K2',20261240)
        assert j['tape_sha']==digest(d/'K2_tape.npz') and j['sha256']==SHA
        assert j['verified_after']==j['verified_before']==host['verified_before']
        assert j['paired_noise']==(case=='gate_shared') and j['randn_replay_calls']==(401 if j['paired_noise'] else 0)
        native=np.load(d/'native.npy',allow_pickle=False)
        assert native.dtype==np.float32 and np.isfinite(native).all()
        for k,steps in [('full',list(range(200))),('window',list(range(94,160)))]:
            u=j[k]
            assert u['max_diff']==0 and u['updates']==u['exact_steps']==200 and u['max_force_grad_dx']==[0.,0.,0.]
            assert u['input_sha256']==j['native_input_sha256'] and len(set(u['input_sha256']))==200
            assert u['vjps']==len(steps) and [s['i'] for s in u['steps']]==steps
            assert all(s['vjp_rms']==s['actual_rms']==0 and not s['pass2'] for s in u['steps'])
            assert match(native,np.load(d/(k+'.npy'),allow_pickle=False))
            assert digest(d/'native.npy')==digest(d/(k+'.npy'))
            print(case,k,'VJP',len(steps),'exact inputs',u['exact_steps'],'max_diff',u['max_diff'],'SHA256',digest(d/'native.npy'))
    assert digest(JOB/'gate_native/K2_tape.npz')!=digest(JOB/'gate_shared/K2_tape.npz')
    return native
def expected(seqs):
    return [(n,s,e) for n in sorted(seqs) for s in ([20261231] if n in NEG else [20261240,20261241])
            for e in (['RNA','K2','LI2'] if n not in NEG else ['RNA','K2'])]
def check_one(item):
    n,s,e,seq,src,sentry=item
    group='negative' if n in NEG else 'panel'
    r=W/'results'/n/str(s)
    o=r/(e+'_NoForceV2')
    h=manifest(o,FILES if e=='RNA' else with_ions)
    q=dict(name=n,sequences=[dict(rnaSequence=dict(sequence=seq,count=1))])
    if e!='RNA':q['sequences'].append(dict(ion=dict(ion=e[:-1],count=2)))
    assert read(r/(e+'_input.json'))==[q]
    m=read(o/'meta.json')
    assert (m['name'],m['seed'],m['entity'])==(n,s,e)
    assert m['src_sha']==src and m['weights']==SHA and m['model']=='protenix_base_default_v1.0.0' and m['c_z']==128
    assert m['arm']=='NoForceV2' and not m['oracle'] and m['vjps']==m['eff_amp']==m['budget']==0
    assert m['msa_rows']==1 and not any(m['template_active'].values()) and m['updates']==200
    assert m['tail_slots']==40 and read(o/'step_stats.json')==[] and m['max_force_grad_dx']==[0.,0.,0.]
    assert m['seq_sha']==hashlib.sha256(seq.encode()).hexdigest()
    tape=r/(e+'_tape.npz')
    assert m['tape_sha']==digest(tape) and m['rna_tape_sha']==digest(r/'RNA_tape.npz')
    if e=='LI2':assert digest(tape)==digest(r/'K2_tape.npz')
    prev,oldhash=historical(n,s,e)
    if n in NEG:assert oldhash==digest(tape),(tape,prev,oldhash,digest(tape))
    with np.load(r/'RNA_tape.npz',allow_pickle=False) as rna,np.load(tape,allow_pickle=False) as cur:
        assert set(rna)==set(cur)=={'eps0','eps','sample_id','translation','rotation','schedule'}
        for k in cur:
            v=cur[k]
            assert v.dtype==(np.int64 if k=='sample_id' else np.float32) and np.isfinite(v).all()
            if k in ('eps','eps0'):
                assert v.shape[-2:]==(m['atoms'],3)
                if e!='RNA':v=v[...,:-2,:]
            assert match(v,rna[k])
    inv=dict(name=n,seed=s,entity=e,path=str(o.relative_to(W)),tape_sha=digest(tape),sha=h)
    provenance=dict(**inv,old_tape=prev,old_sha256=oldhash,rna_tape=m['rna_tape_sha'])
    tail=read(o/'tail.json')
    assert [z['i'] for z in tail]==list(range(160,200))
    assert all(z['microsteps']==len(z['backtracks'])==4 and z['max_atom_move']<=0.1001 for z in tail)
    rows=[]
    for label in ('raw','polished'):
        x,ion,gates,probe=evaluate(o,label,seq,e)
        assert len(x)+len(ion)==m['atoms']
        if (n,s,e,label)==('7Q48',20261240,'K2','raw'):
            assert digest(tape)==digest(JOB/'gate_shared/K2_tape.npz')
            assert match(np.concatenate((np.stack(list(x.values())),ion))[None],sentry)
        c=read(o/(label+'_conf.json'))
        summary={k:c[k] for k in ('ranking_score','plddt','pde','pae','gpde')}
        assert all(np.isfinite(v) for v in summary.values()) and c['summary_confidence']['ranking_score']==summary['ranking_score']
        assert len(c['per_atom_plddt'])==len(c['atom_to_token_idx'])==m['atoms']
        for key in ('pair_pae','pair_pde'):
            a=np.asarray(c[key],dtype=np.float32)
            assert a.shape==(len(seq)+len(ion),)*2 and np.isfinite(a).all()
        delta={k:[v,m[label][k]] for k,v in gates.items() if k not in ('ccd_min','ccd_max') and v!=m[label][k]}
        rows.append(dict(id=n,group=group,seed=s,entity=e,state=label,**gates,**probe,**summary,
             final_bad_end=tail[-1]['bad_end'] if label=='polished' else '',gpu_differences=json.dumps(delta)))
    return inv,provenance,rows
def table(name,rows):
    with (HERE/name).open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
def main(smoke=False):
    seqs=load_sequences()
    src=manifest(W/'src',{'host_v2.py','roster.py','engine_v2.py','loop_c.py','run_v1.py','confidence_v2.py'})
    sentry=check_gate()
    tasks=expected(seqs)
    assert len(set(tasks))==98
    if smoke:
        tasks=[(n,s,e) for n,s,e in tasks if (W/'results'/n/str(s)/(e+'_NoForceV2')/'SHA256SUMS').exists()]
        assert tasks
    args=[(n,s,e,seqs[n],src,sentry) for n,s,e in tasks]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(check_one,args))
    inventory,provenance,pairs=zip(*results)
    rows=[z for pair in pairs for z in pair]
    print('arms',len(inventory),'Wave 3 byte-identical negative tapes',sum(bool(r['old_tape']) for r in provenance),'endpoints',len(rows))
    if smoke:return
    manifest(JOB,{'K2_input.json','host.json','verified.json'})
    report=read(JOB/'verified.json')
    assert report['verified_after']==4174 and report['src_sha']==src
    assert set(report['external_data'])=={'audits/b03_panel_audit/runlist_Post21.tsv','audits/b18_w2_w3_audit/w3_sequences.tsv',
             'audits/b06_p0_and_kernel_audit/ccd.json','exp/w1b_g4_v2/src/ccd_targets.json'}
    assert all(digest(D/n)==h for n,h in report['external_data'].items())
    assert sorted(inventory,key=lambda r:r['path'])==sorted(report['inventory'],key=lambda r:r['path'])
    assert len(rows)==196 and len(list((W/'results').glob('*/*/*_NoForceV2')))==98
    assert sum(bool(r['old_tape']) for r in provenance)==26
    assert len({(r['name'],r['seed']) for r in inventory})==37
    for n in set(seqs)-NEG:
        for e in ('RNA','K2','LI2'):
            f=[W/'results'/n/str(s)/(e+'_tape.npz') for s in (20261240,20261241)]
            assert digest(f[0])!=digest(f[1])
            with np.load(f[0],allow_pickle=False) as a,np.load(f[1],allow_pickle=False) as b:
                assert match(a['schedule'],b['schedule'])
                assert all(not match(a[k],b[k]) for k in ('eps0','eps','rotation','translation'))
    table('safety_confidence.tsv',rows)
    table('tapes.tsv',provenance)
    summary=[]
    groups={'20261240':lambda r:r['seed']==20261240,'20261241':lambda r:r['seed']==20261241,
            'panel':lambda r:r['group']=='panel','negative_Post21':lambda r:r['id'] in POST_NEG,
            'negative_Pre21':lambda r:r['id'] in NEG-POST_NEG,'negative':lambda r:r['group']=='negative','all':lambda r:True}
    for group,include in groups.items():
        for state in ('raw','polished'):
            a=[r for r in rows if include(r) and r['state']==state]
            counts={k:sum(r[k] for r in a) for k in ['all_safety_ok','all_clash_lt15','all_clash_lt20','ion_clash_lt15',
                  'ion_clash_lt20','ccd_bond_outliers','c1_chirality_nonpos','o3p_missing','o3p_lt13','o3p_gt2','probe_clashes']}
            c=np.array([r['clashscore'] for r in a],dtype=np.float32)
            row=dict(group=group,state=state,n=len(a),**counts,mean_probe_clashscore=float(c.mean()),
                nonzero_probe=int((c>0).sum()),cpu_gpu_discrepancies=sum(r['gpu_differences']!='{}' for r in a),
                bad_end_nonzero=sum(r['final_bad_end']!=0 for r in a) if state=='polished' else '')
            summary.append(row)
            print(row)
            if state=='polished' and group=='all':
                print('polished failures',[(r['id'],r['seed'],r['entity'],r['final_bad_end'],r['all_clash_lt20'],
                       r['ion_clash_lt20'],r['c1_chirality_nonpos']) for r in a if not r['all_safety_ok']])
    table('summary.tsv',summary)
    details=[]
    for group,include in groups.items():
        for e in ('RNA','K2','LI2'):
            for label in ('raw','polished'):
                a=[r for r in rows if include(r) and r['entity']==e and r['state']==label]
                if not a:continue
                c=np.array([r['clashscore'] for r in a],dtype=np.float32)
                details.append(dict(group=group,entity=e,state=label,n=len(a),
                    passed=sum(r['all_safety_ok'] for r in a),all_clash_lt20=sum(r['all_clash_lt20'] for r in a),
                    ion_clash_lt20=sum(r['ion_clash_lt20'] for r in a),mean_probe_clashscore=float(c.mean()),
                    failed=','.join(r['id']+'@'+str(r['seed']) for r in a if not r['all_safety_ok'])))
    table('by_entity.tsv',details)
    assert not any(r['cpu_gpu_discrepancies'] for r in summary)
if __name__=='__main__':main('--smoke' in sys.argv[2:])
