"""Interface tests and independent integrity checks on known panel keys."""
import csv, json, hashlib
from pathlib import Path
from input_xray import describe_xray
D=Path(__file__).resolve().parent
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert digest(D/'input_xray.py')=='d3a2b5775aeece614c28b3b5939a645b80d1250aa5843b985c44edbd78b34a00'
assert digest(D/'panel.tsv')=='1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec'
features=json.loads((D/'features.json').read_text())
graphs=json.loads((D/'graphs.json').read_text())
with (D/'panel.tsv').open() as f:panel=list(csv.DictReader(f,delimiter='\t'))
assert set(graphs)=={r['ccd'] for r in panel} and set(features)=={r['id'] for r in panel}
for row in panel:
    desc=describe_xray(row)
    assert desc==describe_xray(dict(row,id=None,coordinates='unused',n_lig=int(row['n_lig'])))
    assert set(desc)=={'name','sequences'} and desc['name']=='xray'
    labels=[]
    for item in desc['sequences']:
        [(kind,cfg)]=item.items()
        if kind=='ligand':
            assert set(cfg)=={'ligand','count'} and cfg['ligand']=='CCD_'+row['ccd']
            labels.extend([('ligand',len(graphs[row['ccd']]['names']))]*cfg['count'])
        else:
            assert set(cfg)=={'sequence','count'}
            labels.extend([({'rnaSequence':'RNA','proteinChain':'protein'}[kind],len(cfg['sequence']))]*cfg['count'])
    assert labels==[(c['kind'],c['tokens'][1]-c['tokens'][0]) for c in features[row['id']]['chains']]
    print(row['id'],labels)
custom={'seq':'AG,AG,UU,AG','protein':'MN,MN','ccd':'XYZ','n_lig':2}
assert [next(iter(v.values()))['count'] for v in describe_xray(custom)['sequences']]==[2,1,1,2,2]
invalid=[dict(seq=''),dict(seq='GU,'),dict(seq='A(GTP)'),dict(protein='BZW'),dict(ccd='CCD_ATP'),dict(n_lig=0),dict(n_lig='-1'),dict(n_lig='2.0')]
for x in invalid:
    try:describe_xray(dict(custom,**x))
    except ValueError:continue
    raise AssertionError(x)
print('PASS',len(panel),'panel inputs, order-preserving counts and',len(invalid),'invalid-input rejections')
