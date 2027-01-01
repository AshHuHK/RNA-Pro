"""Read-only frozen inputs to retrospective B66."""
import sys,hashlib,json,os
from pathlib import Path
D=Path(__file__).resolve().parent
assert __debug__ and D.name=='if4_b66_review' and os.environ['CUDA_VISIBLE_DEVICES']==''
B=D.parent/'hp3_w1_audit'
pin='95d5214d91273095cadf1642ac420c9d4068430784cbe2a0746c14936fb22ee3'
assert hashlib.sha256((B/'SHA256SUMS').read_bytes()).hexdigest()==pin
for line in (B/'SHA256SUMS').read_text().splitlines():
    sha,fn=line.split('  ',1)
    if fn.endswith('.py'):assert hashlib.sha256((B/fn).read_bytes()).hexdigest()==sha
sys.path.insert(0,str(B))
import score59 as z
assert z.D==B and 'hpolish_rna' not in sys.modules
L=z.L
X=z.xray
M=z.U/'lig_b43_review'
POSE=z.check(z.A/'score/reports/a48/poses.json','2ec4a057ee662c9c91371fc2e91b95f387e156b33f290ae00c4b61858a1bf193')
def confirm():
    locks={M:'a725a0a28000ae02716fb5635a529a651ad8c25872b2ad7339bbac0a59a2b9ed',
           z.B46:'b2a7813ab12ee88686365d7ebbb0d7d34ae54b02df90f9256cac0d981e0231a4',
           z.W0['v2']:'3e6f1cc1d0901d219cab9b6b510d50be2bad467b06b76a83c651f48ff15a1b0c',
           z.W0['v1def']:'88cfccbfb5901ff65058ea112446fd374752151b99a8680f9aff05617b5a42c2',
           B:pin}
    out={str(p.relative_to(z.T)):z.verify(p,h) for p,h in locks.items()}
    out[str(POSE.relative_to(z.T))]=dict(sha=z.sha(POSE),n=1)
    return out
def write(q,data):
    z.stop()
    assert (D/q).resolve().parent==D and not (D/'SHA256SUMS').exists()
    with (D/q).open('x') as f:f.write(data)
if __name__=='__main__':
    v=confirm()
    print(v)
    write('before.json',z.dump(v)+'\n')
