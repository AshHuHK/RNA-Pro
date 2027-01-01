"""Verify actual OpenMM receipts and compare every case with its archived raw prediction."""
from score import *
import time
METHOD='4651a2964ca1ef1ec932299b3134b3c9a4517ad50e22006efb3032dd839d95c8'
checked(C/'minimize.py',METHOD)
checked(C/'inputs.tsv','4d9d7210c296d54d0b23ccdfbaea119ebb868fcdf7061aa93dfaaf7c04af86de')
INPUT={r['case_id']:r for r in roster()}
def validate(r):
    guard()
    cid=r['case_id']
    assert all(r[k]==v for k,v in INPUT[cid].items())
    p=C/'results'/cid
    assert r['receipt']==f'results/{cid}/receipt.json'
    receipt=load(checked(p/'receipt.json',r['receipt_sha']))
    assert receipt['method_sha']==METHOD and receipt['input_sha']==r['input_sha']
    assert receipt['status']==r['status'] and receipt['stage']==r['stage']
    assert float(r['elapsed_s'])>0 and float(r['process_s'])==receipt['elapsed_s']
    if r['status']=='success':
        assert r['output']==f'results/{cid}/out.cif' and r['output_sha']==receipt['output_sha']
        checked(p/'out.cif',r['output_sha'])
        assert receipt['platform']=='CPU' and receipt['context_properties']=={'Threads':'1','DeterministicForces':'true'}
        assert receipt['max_iterations']==200 and receipt['restraint_k_kcal_mol_A2']==10.
        assert int(r['exitcode'])==0
    else:
        assert r['status'] in ('param_fail','crash')
        assert not r['output'] and not r['output_sha']
    return receipt

def post_job(r):
    receipt=validate(r)
    k=key(r);cid=r['case_id']
    entry=dict(case_id=cid,receipt_sha=r['receipt_sha'],output_sha=r['output_sha'],status=r['status'])
    if r['status']=='success':
        raw=(C/r['input']).read_bytes();post=(C/r['output']).read_bytes()
        for b,name in [(raw,'xyz32_sha'),(post,'output_xyz32_sha')]:
            block=gemmi.cif.read_string(b).sole_block()
            coords=np.asarray(list(unpack(block,'Cartn_x Cartn_y Cartn_z')),dtype=np.float32)
            assert coords.shape==(receipt['n_heavy'],3) and digest(coords.tobytes())==receipt[name]
        m,det=measure(k,post,read_cif(raw,k))
        entry.update(metrics=m,details=det)
    else:
        entry.update(error_type=receipt.get('error_type',''),error=receipt.get('error',''))
    return entry

COUNTS='safe rna_safe safe_plus_pp safe_narrow rr15 rp15 pp15 rr20 rp20 pp20 nb20 flipped sugar1 sugar2 sugar3 sugar4 link_count link_bad link_short link_break link_missing narrow bond_bad probe_clashes probe_atoms rl20 ll20 pb_pass valid'.split()
SEP='r30 r15 i15 p15 p30 ca fnat contact_f1 c1 dock_c1 clashscore pli lrms'.split()
MOVES='protein_move backbone_move sidechain_move rna_move ligand_move'.split()
def summaryrows(g):
    ok=[r for r in g if r['status']=='success']
    bad=Counter(r['status'] for r in g)
    assert len(ok)+bad['param_fail']+bad['crash']==len(g)
    z=dict(n=len(g),success=len(ok),param_fail=bad['param_fail'],crash=bad['crash'],
           success_fraction=len(ok)/len(g),param_fail_fraction=bad['param_fail']/len(g),crash_fraction=bad['crash']/len(g),
           wall_median_s=median(float(r['elapsed_s']) for r in g),
           process_median_s=median(float(r['process_s']) for r in g),
           success_wall_median_s=median(float(r['elapsed_s']) for r in ok) if ok else None,
           minimize_median_s=median(float(r['minimize_s']) for r in ok) if ok else None)
    for k in COUNTS+SEP:
        if any(r.get('raw_'+k) is None for r in g): continue
        fn=sum if k in COUNTS else mean
        z['raw_all_'+k]=fn(r['raw_'+k] for r in g)
        if ok:
            z['raw_paired_'+k]=fn(r['raw_'+k] for r in ok)
            z['out_'+k]=fn(r['out_'+k] for r in ok)
            z['delta_'+k]=z['out_'+k]-z['raw_paired_'+k]
    for k in ('safe','safe_plus_pp','valid'):
        if 'raw_all_'+k in z:
            n=sum(r['out_'+k] for r in ok)
            z[k+'_yield']=n
            z[k+'_full_fraction']=n/len(g)
            z[k+'_success_fraction']=n/len(ok) if ok else None
    for k in ('probe_clashes','clashscore','pp20','rp20','rr20','link_bad','flipped','i15','fnat','r30','c1'):
        if ok and 'out_'+k in z:
            z['inc_'+k]=sum(r['out_'+k]>r['raw_'+k] for r in ok)
            z['dec_'+k]=sum(r['out_'+k]<r['raw_'+k] for r in ok)
    for k in MOVES:
        if ok and all('out_'+k in r for r in ok):
            z['max_'+k]=max(r['out_'+k] for r in ok)
            z['mean_'+k]=mean(r['out_'+k] for r in ok)
    if ok:
        z['safety_loss']=sum(r['raw_safe'] and not r['out_safe'] for r in ok)
        z['safety_gain']=sum(r['out_safe'] and not r['raw_safe'] for r in ok)
        z['new_pp_pairs']=sum(r['pp_added'] for r in ok)
        z['lost_pp_pairs']=sum(r['pp_removed'] for r in ok)
        z['new_pp_cases']=sum(r['pp_added']>0 for r in ok)
    return z
def group(rows,fields):
    d={}
    for r in rows:d.setdefault(tuple(r[k] for k in fields),[]).append(r)
    return [dict(zip(fields,kk),**summaryrows(d[kk])) for kk in sorted(d)]
def combine(raw,post,r):
    assert raw['case_id']==post['case_id']==r['case_id'] and r['status']==post['status']
    assert r['receipt_sha']==post['receipt_sha'] and r['output_sha']==post['output_sha']
    row=dict(**r,rank=raw['rank'])
    row.update({'raw_'+k:v for k,v in raw['metrics'].items()})
    if r['status']=='success':
        row.update({'out_'+k:v for k,v in post['metrics'].items()})
        for k in SEP+COUNTS:
            if k in post['metrics']:row['delta_'+k]=post['metrics'][k]-raw['metrics'][k]
        for cat in ('pp','rp','rr'):
            def edges(q):return {(tuple(a),tuple(b)) for typ,a,b,d in q['details']['pairs'] if typ==cat}
            x,y=edges(raw),edges(post)
            row[cat+'_added']=len(y-x);row[cat+'_removed']=len(x-y)
            assert len(x)==row['raw_'+cat+'20'] and len(y)==row['out_'+cat+'20']
    else:row['error']=post['error']
    return row

def baseline_check():
    records=[json.loads(line) for line in (D/'raw.jsonl').read_text().splitlines()]
    assert len(records)==len(INPUT)
    raw={r['case_id']:r for r in records}
    assert set(raw)==set(INPUT)
    for r in records:
        c=r['check']
        assert not c['changed'] and c['delta_clashscore']==0.
        assert all(abs(v)<.001 for k,v in c.items() if k.startswith('delta_'))
    return raw

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--baseline',action='store_true')
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    guard()
    if args.baseline:baseline()
    raw=baseline_check()
    processed={}
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('fork')) as pool:
        while True:
            guard()
            final=(C/'manifest.tsv').is_file()
            if not final and not args.wait:raise RuntimeError('manifest.tsv is not complete')
            p=C/('manifest.tsv' if final else 'manifest.partial.tsv')
            if p.is_file():
                rows=read(p)
                assert len(rows)==len({r['case_id'] for r in rows})
                fresh=[r for r in rows if r['case_id'] not in processed]
                for entry in pool.map(post_job,fresh):
                    processed[entry['case_id']]=entry
                if fresh:print('Receipt checks completed',len(processed),'/',len(INPUT),flush=True)
                if final:break
            time.sleep(6)
    assert set(processed)==set(INPUT) and len(rows)==len(INPUT)
    for r in rows:validate(r)
    out=[combine(raw[r['case_id']],processed[r['case_id']],r) for r in rows]
    write(D/'out.jsonl',''.join(dump(processed[r['case_id']])+'\n' for r in rows))
    save(D/'pairs.tsv',out)
    groups=group(out,['panel','base'])
    groups.append(dict(base='combined',panel='rnp',**summaryrows([r for r in out if r['panel']=='rnp'])))
    save(D/'summary.tsv',groups)
    save(D/'targets.tsv',group(out,['panel','base','target']))
    failures=[{k:r[k] for k in ('case_id','panel','base','target','seed','elapsed_s','status','stage','exitcode','error_type','error','receipt_sha')} for r in out if r['status']!='success']
    save(D/'failures.tsv',failures)
    write(D/'summary.json',dump(groups)+'\n')
    print('Complete',len(out),'cases')
if __name__=='__main__':main()
