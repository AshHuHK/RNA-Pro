"""Offline only. Resolve failed paths into missing contacts, plane errors and bad layer pairs."""
import sys,csv,json
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'offline'))
from score import geom,Q,EXT,SEQ,coord,ROOT,digest
def output(tag,rows):
    with (D/(tag+'.tsv')).open('w') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def cyclekey(c):
    return min(tuple(c[i:]+c[:i]) for i in range(len(c)))
layers=[]
pairs=[]
paths=[]
with (D.parent/'offline/rows.tsv').open() as f:
    rows=list(csv.DictReader(f,delimiter='\t'))
for r in rows:
    key={k:r[k] for k in ['id','seed','entity','arm','eff_amp','label']}
    n=key['id']
    folder='{entity}_{arm}_a'.format(**key)+f"{round(100*float(key['eff_amp'])):02d}"
    file=ROOT/n/key['seed']/folder/(key['label']+'.npz')
    assert digest(file)==r['sha']
    x=coord(file,SEQ[n])
    cycles=geom.cycles(x,[j for j,b in enumerate(SEQ[n]) if b=='G'])
    observed={cyclekey(c) for c in cycles if geom.plane(x,c)[2]<=.65}
    for reg,qset in [('primary',Q[n])]+([('extended',EXT[n])] if n in EXT else []):
        rec={**key,'reg':reg}
        z=geom.rings(x,qset)
        field='' if reg=='primary' else 'ext_'
        got={cyclekey(q) for q in qset}
        assert len(got & observed)==z['valid']==int(r[field+'valid'])
        assert int(r[field+'hits'])==z['hits']
        for k,q in enumerate(qset):
            contacts=z['dist'][4*k:4*k+4]
            rev=geom.rev(q)
            src={**rec,'layer':k,'cycle_0based':','.join(map(str,q))}
            hits=sum(geom.hg(x,i,j) for i,j in geom.edges(q))
            layers.append(dict(src,hits=hits,reverse_hits=sum(geom.hg(x,i,j) for i,j in geom.edges(rev)),
                        complete=int(hits==4),plane=z['plane'][k],valid=int(cyclekey(q) in observed),
                        too_short=sum(v<2.4 for d in contacts for v in d),too_long=sum(v>3.6 for d in contacts for v in d),
                        **{f'edge{j}_{nm}':v for j,d in enumerate(contacts) for nm,v in zip(('N1O6','N2N7'),d)}))
        for k,st in enumerate(z['stacks']):
            pairs.append(dict(rec,layer=k,next_layer=k+1,stack_ok=int(st['ok']),h1=st['heights'][0],h2=st['heights'][1],
                              of1=st['offset'][0],of2=st['offset'][1],tilt=st['tilt']))
        paths.append(dict(rec,all_safety=r['safe'],valid=z['valid'],complete=z['complete'],failed_contacts=len(qset)-z['complete'],
                         failed_plane_after_completion=z['complete']-z['valid'],stacks_ok=sum(st['ok'] for st in z['stacks']),
                         stacks=len(z['stacks']),path=int(z['path_ok']),other_planar_cycles=len(observed-got),
                         other_cycles_0based=json.dumps(sorted(observed-got))))
if '--final' in sys.argv:assert len(rows)==184
output('layers',layers)
output('stacks',pairs)
output('paths',paths)
print('endpoints',len(rows),'including separate extended labels',len(paths),'layer rows',len(layers),'stack rows',len(pairs))
print('extra planar cycles against primary, including unlabeled cycles',sum(r['other_planar_cycles'] for r in paths if r['reg']=='primary'))
