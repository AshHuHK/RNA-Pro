from pathlib import Path as P
import sys,csv,json
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'pkg_hpolish_rna_v020')
from hpolish_rna.cif_io import read_cif
from hpolish_rna.safety import assess_probe
tools=next(P(line.split('  ')[1]).parent for line in P('../../audits/lig_w0_triage/deps_eval.sha256').read_text().splitlines() if line.endswith('validation_tools/probe'))
def one(r):
    def measure(p):
        s=read_cif(p)
        return assess_probe(s,s.xyz,'on',tools=tools)['clashes']
    path=P(r['base'])/r['target']/r['seed']
    q=P(sys.argv[1])/'poses'/sys.argv[2]/path
    rc=json.loads((q/'receipt.json').read_text())
    raw=measure(P('../..')/r['raw'])
    prev=measure(P('poses/v4_allh')/path/'polished.cif')
    new=measure(q/'polished.cif')
    return [str(path),int(r['rank']),raw,prev,new,int(new>raw),int(rc['after']['safe']),sum(st['oh_changed'] for st in rc.get('stages',[]))]
if __name__=='__main__':
    todo=[r for r in csv.DictReader(open('manifest.tsv'),delimiter='\t') if r['panel']==sys.argv[3] and (len(sys.argv)<5 or r['rank']=='1')]
    print('case','rank','raw','v4','new','raised','safe','oh',sep='\t')
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(one,todo): print(*row,sep='\t')
