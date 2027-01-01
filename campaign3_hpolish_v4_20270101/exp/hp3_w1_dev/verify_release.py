"""Independent consistency checks on already computed, W0-only artifacts."""
import csv,hashlib,json,zipfile
from pathlib import Path
D=Path(__file__).resolve().parent
read=lambda p:json.loads((D/p).read_bytes())
def verify(p):
    p=D/p
    for z in p.read_text().splitlines():
        h,s=z.split('  ',1)
        assert hashlib.sha256((p.parent/s).read_bytes()).hexdigest()==h,s
def rows(p):
    with open(D/p) as f:return list(csv.DictReader(f,delimiter='\t'))
for s in ['baseline.sha256','candidate_a.sha256','physics_frozen.sha256','chemqa/SHA256SUMS','ioqa/SHA256SUMS',
          'integration_original.sha256','score/reports/a48/inputs.sha256','score/reports/a48/outputs.sha256']:
    verify(s)
assert read('score/reports/a48/gates.json')['v4_a']['all_reported']
assert '27 passed' in (D/'pytest2.log').read_text()
assert 'PASS installed wheel' in (D/'build.log').read_text()
assert read('installed_cli/z.json')['reasons']==['PROBE_REGRESSION']
for f in ['v31','v4_allh']:
    assert f+' cuda_exact_twice' in (D/'gpucheck1.log').read_text()
results=rows('score/reports/a48/poses.tsv')
assert len(results)==144
for version in ('v31','v4_a'):
    assert len(list((D/'poses'/version).glob('*/*/*/polish.json')))==48
assert (D/'integration.tsv').read_bytes()==(D/'repeat.tsv').read_bytes()
out=(D/'integration.tsv').read_text().splitlines()
assert len(out)==96
for s in out:
    k,status,reasons,ok,delta,digest=s.split('\t')
    assert ok=='True' and float(delta)==0
    for f in ['raw.cif','receipt.json','polished.cif']:
        assert (D/'integration'/k/f).read_bytes()==(D/'repeat'/k/f).read_bytes()
    j=read('integration/'+k+'/receipt.json')
    assert j['output_sha256']==digest
    if status!='accepted':assert j['input_sha256']==digest
print('96/96 package outputs bitwise identical to archived optimizer coordinates. Two independent passes.')
wheel,=list((D/'dist').glob('*.whl'))
pkg=D/'pkg_hpolish_rna'
with zipfile.ZipFile(wheel) as whl:
    for p in (pkg/'hpolish_rna').rglob('*'):
        if p.is_file():
            assert whl.read(p.relative_to(pkg).as_posix())==p.read_bytes()
print('PASS all release checks')
