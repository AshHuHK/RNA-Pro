"""Counterfactual replay from the signed-off wheel. Change header and B factors only."""
from base82 import *
import re
WHEEL=check(A/'dist/hpolish_rna-0.2.0-py3-none-any.whl','17bf69b37adf508137d1e1cccd773be2e00266157acae5d121599838edf4c286')
def relabel(raw,k):
    data=re.sub(rb'^data_\S+',b'data_8U5J',raw,count=1)
    data=re.sub(rb'(?m)^_entry.id[ \t]+\S+',b'_entry.id 8U5J',data,count=1)
    assert data!=raw
    parts=data.splitlines(keepends=True)
    tags=[s.strip() for s in parts if s.startswith(b'_atom_site.')]
    i=tags.index(b'_atom_site.B_iso_or_equiv')
    changed=0
    for j,s in enumerate(parts):
        if not s.startswith((b'ATOM ',b'HETATM ')):continue
        f=list(re.finditer(rb'\S+',s))
        assert len(f)==len(tags),(k,len(f),len(tags))
        pos=f[i]
        parts[j]=s[:pos.start()]+(b'0.00' if j%2 else b'99.99')+s[pos.end():];changed+=1
    assert changed
    return b''.join(parts)
def main():
    sys.path[:0]=[str(WHEEL),str(C/'runtime/pb')]
    from hpolish_rna.polish import polish_bytes
    import hpolish_rna,torch
    assert str(WHEEL) in hpolish_rna.__file__
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    rows=[]
    for k in ['m32','o13','p0001','p0025','p0054','p0091','p0128','p0132','n011','n021','n031','n041','n051','n061']:
        while not ready(k):stop();time.sleep(4)
        raw=pinned(k).read_bytes();new=relabel(raw,k)
        for mode in ['v42_allh']+(['v42_rnp'] if k[0]=='n' else []):
            stop();o=dst(k,mode)
            while not (o/'entry.json').exists():stop();time.sleep(4)
            a=load(o/'entry.json');old=load(check(o/'receipt.json',a['receipt']));pose=check(o/'final.cif',a['output']).read_bytes()
            y,b=polish_bytes(new,mode=mode,device='cpu',ccd_path=INPUT/'graphs.json',pb='on',probe='off')
            h=hashlib.sha256(y).hexdigest()
            assert b['input_sha256']==hashlib.sha256(new).hexdigest() and b['output_sha256']==h
            same=y==relabel(pose,k)
            matches={v:u for v,u in old.items() if not v.endswith('_sha256')}=={v:u for v,u in b.items() if not v.endswith('_sha256')}
            rows.append(dict(key=k,mode=mode,pred_identical=same,receipt_identical=matches,status=b['status'],input_sha=b['input_sha256'],out_sha=h))
            print(stamp(),k,mode,same,matches)
    tab(D/'labels82.tsv',rows)
if __name__=='__main__':main()
