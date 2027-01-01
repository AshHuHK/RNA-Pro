"""Post hoc sensitivity only. Three decimals for the single near-threshold counterexample."""
import launch59
from source59 import *
sys.path.insert(0,str(U/'b03_panel_audit'))
import geom
from hpolish_rna.polish import polish_bytes,encode_json
def inspect():
    r,=[u for u in load(D/'inventory.json') if u['slug']=='p0132']
    z,n=together(T/r['path'])
    s=check(D/'inputs/p0132.cif',r['cif_sha']).read_bytes();parts=[]
    for line in s.splitlines(keepends=True):
        if line.startswith((b'ATOM ',b'HETATM ')):
            elements=line.split(b' ')
            elements[10:13]=[f'{float(v):.3f}'.encode() for v in elements[10:13]]
            line=b' '.join(elements)
        parts.append(line)
    rounded=b''.join(parts);h,xyz=metadata(rounded)
    assert h==r['meta'] and np.max(abs(xyz-z['xyz'][0]))<.00051
    assert sha(U/'b03_panel_audit/geom.py')=='d6df02c944cbcc0c78424e4797edea5bab714df93aa31870565809d73e2dc9c5'
    results=[]
    for mode in ['v31','v4_allh']:
        stop()
        out,rec=polish_bytes(rounded,mode=mode,device='cpu',ccd_path=D/'inputs/graphs.json',pb='on',probe='off')
        assert rec['input_sha256']==hashb(rounded) and rec['output_sha256']==hashb(out)
        for name,buf in [('input.cif',rounded),(mode+'.cif',out),(mode+'.json',encode_json(rec))]:
            p=D/'round3'/name
            if p.exists():assert p.read_bytes()==buf
            else:
                writable(p)
                with p.open('xb') as f:f.write(buf)
    pri=json.loads(next(t for t in read(U/'b03_panel_audit/Post21.tsv') if t['id']==r['target'])['rings0'])
    for mode in ['input','v31','v4_allh']:
        b=(D/'round3'/(mode+'.cif')).read_bytes()
        mh,xx=metadata(b);assert mh==h
        x={(int(i),str(a)):v.astype(float) for i,a,v in zip(z['token'][:n],z['atom_name'][:n],xx[:n])}
        q=geom.rings(x,pri);ss,=q['stacks']
        results.append(dict(mode=mode,heights=ss['heights'],path=q['path_ok'],valid=q['valid'],hits=q['hits']))
    table(D/'round3.tsv',results);print(results)
if __name__=='__main__':inspect()
