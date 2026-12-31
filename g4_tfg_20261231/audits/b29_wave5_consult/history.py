"""Offline diagnostic from Waves 1C and 2 only. No Wave 5 inputs."""
import csv, json, os, sys, hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
T=D.parents[1]; B=T/'audits/b03_panel_audit'; H=T/'audits/b18_w2_w3_audit'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):return csv.DictReader(f.read_text().splitlines(),delimiter='\t')
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
assert sha(H/'endpoints.tsv')=='665cae15c19f06f0d7298c7904c7fb0e7b4c551df6e02ccda2b6a9dcc4be5674'
assert sha(B/'geom.py')=='d6df02c944cbcc0c78424e4797edea5bab714df93aa31870565809d73e2dc9c5'
assert sha(B/'oracle_decoys.json')=='287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20'
sys.path.insert(0,str(B))
import geom
truth=json.loads((B/'oracle_decoys.json').read_text())
ext={r['id']:json.loads(r['Q']) for r in rows(B/'extended_reference.tsv')}
def norm(q):return frozenset(geom.edges(q))
def contains(C,Y):
    c=list(map(norm,C)); y=list(map(norm,Y))
    return any(c[i:i+len(y)]==y or c[i:i+len(y)]==y[::-1] for i in range(1+len(c)-len(y)))
out=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
out.writerow('phase target seed slot arm m safe covers_main self_hits self_rings self_path self_nonmain_rings main_hits main_rings main_path covers_ext self_nonext_rings ext_rings ext_path'.split())
for row in rows(H/'endpoints.tsv'):
    if row['stage']!='polished' or row['variant'] not in ('Q','Jrev','Jswap'):continue
    p=T/row['source']; k=row['id']; f=p.parent/'SHA256SUMS'; meta=p.parent/'meta.json'
    assert sha(f)==row['output_manifest'] and sha(p)==row['pred_sha']
    assert sha(meta)+'  meta.json' in f.read_text().splitlines()
    cmd=json.loads(meta.read_text())['rings']; y=truth[k]['Q']
    with np.load(p,allow_pickle=False) as z: x=geom.atoms(z)
    g=geom.rings(x,cmd); h=geom.rings(x,y)
    assert h['hits']==int(row['hits']) and h['valid']==int(row['valid']) and str(h['path_ok'])==row['path_ok']
    off=sum(geom.rings(x,[q])['valid'] for q in cmd if norm(q) not in set(map(norm,y)))
    z=ext.get(k,y)
    u=geom.rings(x,z)
    off_ext=sum(geom.rings(x,[q])['valid'] for q in cmd if norm(q) not in set(map(norm,z)))
    assert u['valid']==int(row['ext_valid'])
    out.writerow([row['phase'],k,row['seed'],row['slot'],row['variant'],len(cmd),int(row['safe7_full']=='True'),
                  int(contains(cmd,y)),g['hits'],g['valid'],int(g['path_ok']),off,h['hits'],h['valid'],int(h['path_ok']),int(contains(cmd,z)),off_ext,u['valid'],int(u['path_ok'])])
q=[r for r in rows(T/'audits/b15_w1c_audit/decoy_detail.tsv') if r['id']=='7Q48' and r['stage']=='polished' and r['arm']=='CoordTwoStage']
assert len(q)==16 and max(int(r['J_Jhits']) for r in q)==1
assert [int(r['Q_hits']) for r in sorted(q,key=lambda x:x['seed']) if r['J']=='Jrev']==[8,0,2,8,8,8,7,6]
