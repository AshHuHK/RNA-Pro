from tools55 import *
import shutil,datetime
assert verify(P,'physics.sha256')
assert verify(P/'physics')
assert verify(B,'inputs.sha256')=='2a2ca2c5af2d5d15e410e761665fc9cbb524623b28c690e606ff6a0943e1184e'
assert verify(B/'src')=='7bb9e68fc3b3383dcd98cab3169a44bfa7482dcb9cd5f1ed037245e5a1933fec'
assert sha(P/'graphs.json')==sha(B/'graphs.json')=='d9c24e04d1b2c235ad6fe992f8199e79b4d50fa7139f2e46d927bebcb1d00504'
assert sha(P/'xray_confirm_inputs.tsv')==sha(B/'xray_confirm_inputs.tsv')==sha(D/'eligible.tsv')
assert sha(P/'hpolish_v3.py')==sha(A48/'hpolish_v3.py')
f=P/'hpolish_v3_1.py';assert sha(f)==sha(P/'physics'/f.name)=='77ad0d8eb5dbe93f439cf6b31dfa21f3227d714da389db3b3c6d00b0cdf6c9cc'
g=ast.parse(f.read_text())
banned='open exec eval __import__ read_text read_bytes load system popen execfile fromfile loadtxt save savez urlopen run'.split()
ids=list(IDS)+[r['id'] for p in (B43/'w0_inputs.tsv',C/'confirm_inputs.tsv',I/'ion_inputs.tsv') for r in read(p)]
strings=[n.value.upper() for n in ast.walk(g) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
assert not [s for s in strings if any(k in s for k in ids)]
assert not set(banned)&({n.id for n in ast.walk(g) if isinstance(n,ast.Name)}|{n.attr for n in ast.walk(g) if isinstance(n,ast.Attribute)})
assert {n.name for n in ast.walk(g) if isinstance(n,ast.alias)}=={'os','torch','numpy','Chem'}
roster=read(D/'eligible.tsv')
for a,b in itertools.combinations(roster,2):
    words=lambda x:{s[i:i+20] for s in x['seq'].split(',') for i in range(len(s)-19)}
    assert not words(a)&words(b)
assert not (B/'results').exists() and not (D/'history').exists() and not (P/'results').exists()
for d in [B,D]:
    for name in ('hpolish_v3.py','hpolish_v3_1.py'):
        assert not (d/name).exists();shutil.copyfile(P/name,d/name)
out=dict(freeze=(P/'frozen_utc.txt').read_text().strip(),checked=datetime.datetime.now(datetime.timezone.utc).isoformat(),
   predecessor=sha(P/'hpolish_v3.py'),kernel=sha(f),seen_before_inference=True,roster=sha(D/'eligible.tsv'),physics=sha(P/'physics.sha256'),
   targets_or_io=0,graphs=sha(P/'graphs.json'),generator=sha(B/'src/SHA256SUMS'))
put(D/'preflight.json',out)
print(out)
