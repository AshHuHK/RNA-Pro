"""Read-only checks of manifests, support, step order, labels, raw slices and replay equivalence."""
import csv,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from decimal import Decimal as Q
D=Path(__file__).resolve().parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(m):
    for row in (D/m).read_text().splitlines():
        s,p=row.split('  ',1);assert sha(D/p)==s,p
def read(p):
    with p.open() as f:yield from csv.DictReader(f,delimiter='\t')
def main():
    for file in ['inputs.sha256','frozen.sha256']:verify(file)
    runs=[D/'diagnostic',D/'replay']
    a,b=runs
    for base in runs:
        for k in 'ab':
            verify(base/('phase_'+k+'.sha256'));verify(base/(k+'.inputs'))
    todo=[p for p in a.rglob('*') if p.is_file() and p.suffix!='.sha256']
    for p in todo:
        assert sha(p)==sha(b/p.relative_to(a)),p
    print('PASS repeated raw tables, component rows, RNG records, inputs, logs and gate outputs',len(todo))
    approved=[l.split() for l in (D/'inputs.log').read_text().splitlines()]
    roster={r[0] for r in approved}
    assert len(approved)==48 and len(roster)==8
    for i,name in enumerate(sorted(roster),1):
        key=f'w{i:02d}'
        rows=[json.loads(s) for s in (a/f'a{key}.jsonl').read_text().splitlines()]
        rows_b=[json.loads(s) for s in (a/f'b{key}.jsonl').read_text().splitlines()]
        for r in rows+rows_b:
            assert r['id']==key and r['key']==name
            assert any(x[:5]==[name,'v2',str(r['seed']),str(r['rank']),r['raw_sha']] for x in approved)
        for dom in ['ref','pred']:
            g=[r for r in rows if r['domain']==dom]
            assert {r['kind'] for r in g}==({'rigid','real','crystal'}|({'flex'} if rows[0]['nrot'] else set()))
            for item in g:
                if 'tape' in item:
                    seed=int(sha_string('|'.join(['IF4-P0-v1',key,dom,item['kind']]))[:16],16)
                    assert seed==item['seed64']
                    if dom=='pred':
                        twin=next(x for x in rows_b if x['kind']==item['kind'])
                        assert twin['tape']==item['tape']
    print('PASS input hashes and repeated proposal tapes across P0a/b')
    signatures=[]
    for phase in 'ab':
        n=0;observed=defaultdict(set)
        for r in read(a/f'p0{phase}.tsv'):
            n+=1
            if r['arm']!='TrueForce':continue
            scope=(r['id'],r['domain'],r['kind'],r['idx'])
            observed[scope].add(r['arm'])
            if phase=='b':
                assert Q(r['D'])<=Q('.10') and Q(r['rna_move'])==0
                assert abs(Q(r['lrms'])+Q(r['dl'])-Q(r['after_lrms']))<Q('.000002')
            if r['kind']=='real' and r['domain']=='pred' and r['idx']=='1':
                if phase=='a':signatures.append((r['id'],Q(r['lrms']),Q(r['E'])))
                else:assert (r['id'],Q(r['lrms']),Q(r['E'])) in signatures
        assert n==len(observed)*(6 if phase=='a' else 8)
        status=json.loads((a/phase/'summary.json').read_bytes())
        assert not status['pass']
        print('P0'+phase,len(observed),'cases',n,'rows, registered pass',status['pass'],sha(a/f'p0{phase}.tsv'))
    print('PASS step cap, RNA immobility, paired real anchors and no change to prelock')
def sha_string(s):return hashlib.sha256(s.encode()).hexdigest()
if __name__=='__main__':main()
