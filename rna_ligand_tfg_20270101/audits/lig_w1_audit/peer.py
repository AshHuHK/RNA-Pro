"""Verify the §48 release and cross-compare the independent CPU output with the peer's post-freeze tables."""
from audit_pose import *
def main():
    stop();assert not (X/'SHA256SUMS').exists()
    a=verify(A/'SHA256SUMS')
    files={str(Path(v.split('  ',1)[1])) for v in (A/'SHA256SUMS').read_text().splitlines()}
    print('A',a,len(files),'files')
    b=verify(B/'SHA256SUMS')
    check=check_code();assert check==load(X/'audit_code.json')
    rows=load(X/'poses.json');idx={(r['base'],r['target'],r['seed'],r['arm'],r['state']):r for r in rows}
    assert len(idx)==279
    for key,(p,h,k) in paths():assert idx[key]['pose_sha']==h
    ctrl=controls(load(A/'block_labels.json'))
    assert L.dump(tape(load(A/'block_labels.json')))==L.dump([dict(r,target=r['target'],seed=int(r['seed']),rate=float(r['rate']),
       request=float(r['request']),applied=float(r['applied']),dose=float(r['dose']),steps=int(r['steps']),prefix=int(r['prefix']),
       max_lig_force=float(r['max_lig_force'])) for r in L.read(X/'budget.tsv')])
    matches=partner(rows)
    print(len(matches['fields']),'metrics per pose',matches['n'],'comparisons',len(matches['differences']),'differences',matches['differences'][:3])
    ranks=L.read(A/'ranks.tsv');count=0
    for t in ranks:
        q=idx['v2',t['target'],int(t['seed']),t['arm'],'raw']
        assert (q['rank'],q['w0_rank'],q['pose_sha'])==(int(t['rank']),int(t['w0_rank']),t['raw_sha'])
        count+=1
    assert count==54
    package=dict(reference_evaluator=b,A_archive=a,A_files=len(files),blind=blind,frozen=frozen,core_sha=sha(B/'lig_eval_core.py'),
        peer=matches,controls=ctrl,rank_rows=count,poses=len(idx),unique_poses=len({r['pose_sha'] for r in rows}),annotated=len(list(LW.glob('*.json'))),
        probe=sum(r['probe_ok'] for r in rows),complete_pb=sum(r['pb_complete'] for r in rows),horn_max=max(r['horn_delta'] for r in rows))
    write(X/'verification.json',package)
if __name__=='__main__':main()
