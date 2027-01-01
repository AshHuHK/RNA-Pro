from common import *
assert sys.argv[1] in ('monomer','tts')
z=F if sys.argv[1]=='monomer' else D
def files():
    for p in sorted(z.rglob('*')):
        if p.is_relative_to(z/'runtime') or p==z/'SHA256SUMS':continue
        assert not p.is_symlink() and p.resolve().is_relative_to(z),p
        if p.is_file():yield p
if z==F:
    assert len(load(F/'gpu1a/verified.json')['inventory'])==28 and len(load(F/'geometry.json'))==54
    assert len(load(F/'native.json'))==27 and len(list((F/'lw_calls').glob('*.json')))==63
    assert len(read(F/'crosscheck.tsv'))==9 and not load(F/'wave2.json')['eligible']
    for p in [F/'src',F/'gpu1a',F/'gpu1a/gate0',F/'blind',F/'J_2D_shuf']:verify(p)
else:
    assert len(load(D/'scores.json'))==240 and len(load(D/'pairs.json'))==480
    assert len(load(D/'tapes.json'))==40 and len(load(D/'native.json'))==120
    assert sha(A/'SHA256SUMS')==load(D/'peer.json')['archive']['sha']
for p in files():
    if p.name.endswith('.lock') or p.name in ['engine.sha256','writer.sha256','deps.sha256']:
        for line in p.read_text().splitlines():
            h,r=line.split('  ',1);check(p.parent/r,h)
stop()
assert not (z/'SHA256SUMS').exists()
data=''.join(sha(p)+'  '+str(p.relative_to(z))+'\n' for p in files())
with (z/'SHA256SUMS').open('x') as o:o.write(data)
assert len(list(files()))==len(data.splitlines())
print(z,verify(z))
