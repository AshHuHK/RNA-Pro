"""ViennaRNA Turner 2004 partition functions. No native or legacy pairing arrays."""
import os,sys,json,math,hashlib,struct,base64
from pathlib import Path
from offline import W,deny_network,guard
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
deny_network()
import RNA
assert RNA.__version__=='2.7.2' and RNA.params_load_RNA_Turner2004()
def fold(seq):
    md=RNA.md();md.temperature=37.;md.dangles=2;md.noLP=0;md.compute_bpp=1
    fc=RNA.fold_compound(seq,md,RNA.OPTION_PF)
    q=fc.pf_dimer() if '&' in seq else fc.pf()
    n=len(seq.replace('&',''));p=fc.bpp()
    assert len(p)==n+1 and all(math.isfinite(t) for t in q[1:])
    return p
def prepare(seqs):
    n=sum(map(len,seqs));a=[[0.0]*n for _ in range(n)]
    offset=[sum(map(len,seqs[:i])) for i in range(len(seqs))]
    def put(i,j,p):
        assert math.isfinite(p) and -1.e-6<=p<=1.00001,p
        a[i][j]=a[j][i]=max(0.,min(1.,p))
    for m,s in enumerate(seqs):
        if len(s)>=5:
            b=fold(s)
            for i in range(len(s)):
                for j in range(i+1,len(s)):put(i+offset[m],j+offset[m],b[i+1][j+1])
        for z in range(m):
            t=seqs[z]
            if min(len(t),len(s))<2:continue
            b=fold(t+'&'+s)
            for i in range(len(t)):
                for j in range(len(s)):put(i+offset[z],j+offset[m],b[i+1][len(t)+j+1])
    return b''.join(struct.pack('<'+str(n)+'f',*row) for row in a)
if __name__=='__main__':
    assert sys.argv[1] in ['train','blind','test']
    guard([])
    print('ViennaRNA',RNA.__version__,'Turner2004','37C noLP=0 dangles=2, network seccomp EPERM')
    for seqs in [['GACGAUUUCGUC'],['GGGAUGUG','CACAUCCC'],['NNNNGUGCGGGGUGUACC']]:
        z=prepare(seqs);assert z==prepare(seqs)
        print('deterministic',len(z),hashlib.sha256(z).hexdigest())
    if sys.argv[1]=='test':sys.exit(0)
    if sys.argv[1]=='train':
        path=W/'prep/ids.jsonl';dest=W/'prep/bpp.jsonl'
    else:
        assert (W/'frozen/SHA256SUMS').is_file()
        path=W/'blind_preds_w0/input.jsonl'; dest=path.with_name('bpp.jsonl')
    series=list(map(json.loads,path.open()))
    with dest.open('x') as f:
        for n,r in enumerate(series,1):
            z=prepare(r['seq']);assert z==prepare(r['seq']),r['id']
            print(json.dumps(dict(id=r['id'],sha=hashlib.sha256(z).hexdigest(),data=base64.b64encode(z).decode())),file=f)
            if n%100==0:print('validated two passes',n)
    print('complete',n,hashlib.sha256(dest.read_bytes()).hexdigest())
