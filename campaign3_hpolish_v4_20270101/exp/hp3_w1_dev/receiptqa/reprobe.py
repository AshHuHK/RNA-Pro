from common import *
sys.path[:0]=[str(P),str(A/'runtime/pb'),str(A)]
from hpolish_rna.cif_io import parse_cif
from hpolish_rna.safety import assess_probe,_pdb
from allatom import TOOLS
import torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
torch.backends.cuda.enable_cudnn_sdp(False)
def one(job):
    check()
    r,v=job
    f=folder(r,'v4_a')/('raw.cif' if v=='raw' else 'polished.cif')
    s=parse_cif(f.read_bytes())
    m=scores[r['id'],v]
    h=hashlib.sha256(_pdb(s,s.xyz).encode()).hexdigest()
    q=assess_probe(s,s.xyz,policy='on',tools=TOOLS)
    assert q['status']=='checked'
    out=dict(**base(r),version=v,cif_sha=sha(f),pdb_match=h==m['pdb_sha'])
    pairs=[('atoms','probe_atoms'),('added_H','added_H'),('clashes','probe_clashes'),('clashscore','clashscore'),('worst','probe_worst')]
    for k,j in pairs:
        out[j]=q[k]
        out['w0_'+j]=float(m[j])
    out['all_equal']=out['pdb_match'] and all(out[j]==out['w0_'+j] for k,j in pairs)
    return out
if __name__=='__main__':
    expected={s[66:]:s[:64] for s in (A/'deps_eval.sha256').read_text().splitlines()}
    assert sha(A/'allatom.py')=='ef247a26e44ffd021872a226b61069fa307ccdf84e28ed5d15751b1dbdbebb97'
    tools=[TOOLS/n for n in ('probe','reduce','reduce_wwPDB_het_dict.txt')]
    for p in tools:assert sha(p)==expected[str(p)]
    sources=[A/'allatom.py',A/'deps_eval.sha256',P/'hpolish_rna/safety.py',P/'hpolish_rna/cif_io.py',P/'hpolish_rna/data/rna.json',P/'hpolish_rna/polish.py',*tools]
    manifest=''.join(sha(p)+'  '+os.path.relpath(p,D)+'\n' for p in sources)
    with ProcessPoolExecutor(5) as ex:
        data=list(ex.map(one,[(r,v) for r in rows for v in ('raw','v4_a')]))
    assert manifest==''.join(sha(p)+'  '+os.path.relpath(p,D)+'\n' for p in sources)
    (D/'probe_inputs.sha256').write_text(manifest)
    tsv(D/'probe.tsv',data)
    print('Probe matches',sum(a['all_equal'] for a in data),len(data))
    for v in ('raw','v4_a'):
        for b in ('v2','v1def'):
            part=[m for m in data if m['version']==v and m['base']==b]
            print(v,b,sum(m['probe_clashes'] for m in part),sum(m['probe_clashes'] for m in part if m['top1']))
