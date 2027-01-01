"""Clone only the five agreed inference sources into an independent GPU 1 tree. Never copy a prediction into a result."""
import sys,hashlib,subprocess,json
from pathlib import Path
B=Path(__file__).resolve().parent
A=B.parent/'lig_w0_v2'
assert __debug__ and not (B/'SHA256SUMS').exists()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guard(folder):
    for row in (folder/'SHA256SUMS').read_text().splitlines():
        h,s=row.split('  ',1)
        p=(folder/s).resolve()
        assert p.is_relative_to(folder) and sha(p)==h,p
    return sha(folder/'SHA256SUMS')
def replace(txt,src,dst):
    assert txt.count(src)==1,src
    return txt.replace(src,dst)
assert guard(A/'src')=='368dc17e11a62321e40c6a08851378820192988f1351d404697ccbf66bedccd9'
if sys.argv[1]=='src':
    dst=B/'src';dst.mkdir()
    for name in ('host_v1.py','host_v2.py','confidence.py','loop_c.py','run_lig.py'):
        s=(A/'src'/name).read_text()
        if name.startswith('host'):
            s=replace(s,"CUDA_VISIBLE_DEVICES='0'","CUDA_VISIBLE_DEVICES='1'").replace('gpu0.sh','gpu1.sh')
        if name=='run_lig.py':
            for src,new in [("RESULTS=SENT if SINGLE else W/'results'","RESULTS=W/'results' if SINGLE else SENT"),
                            ("TEAM/'work/a02_preflight/runtime'","W/'runtime'"),
                            ("p==INPUT or any","p in (INPUT,W/'expected.json') or any"),
                            ("rows[:1] if SINGLE","rows[:1] if not SINGLE"),
                            ("[FIRST] if SINGLE","[FIRST] if not SINGLE"),
                            ("if sentinel and not SINGLE:","if sentinel and SINGLE:"),
                            ("(2 if SINGLE else 48)","(48 if SINGLE else 2)"),
                            ("                seal(SENT)",'''                seal(SENT)
                cross=json.loads((W/'expected.json').read_text())[FLAVOR]
                actual={arm:{file:file_sha(SENT/arm/file) for file in
                           ('input.json','raw.npz','features.json','steps.json','tape.npz','raw_conf.json')}
                        for arm in ('L0','L0_MG2')}
                assert cross==actual,[(a,k) for a,u in actual.items() for k,v in u.items() if cross[a][k]!=v]
                write(JOB/'cross_card.json',actual)
                print('CROSS_CARD',FLAVOR,'2 x 6 SHA256 match',flush=True)''')]:
                s=replace(s,src,new)
        compile(s,name,'exec')
        with (dst/name).open('x') as f:f.write(s)
    with (dst/'SHA256SUMS').open('x') as f:
        for p in sorted(dst.glob('*.py')):print(sha(p),p.name,sep='  ',file=f)
    print('src',guard(dst))
elif sys.argv[1]=='expected':
    print('A manifest',guard(A))
    expected={}
    for flavor,s in [('v2','sentinel_7eoi'),('v1def','sentinel_7eoi_v1def')]:
        expected[flavor]={}
        for arm in ('L0','L0_MG2'):
            p=A/s/arm
            guard(p)
            m=json.loads((p/'meta.json').read_bytes())
            assert (m['seed'],m['arm'],m['name'])==(20270101,arm,'7EOI')
            expected[flavor][arm]={file:sha(p/file) for file in
                            ('input.json','raw.npz','features.json','steps.json','tape.npz','raw_conf.json')}
    with (B/'expected.json').open('x') as f:json.dump(expected,f,sort_keys=True)
    print('Sentinel manifest',sha(B/'expected.json'))
