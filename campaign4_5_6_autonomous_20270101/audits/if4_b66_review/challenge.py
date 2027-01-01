"""Post-turn comparison with A and counterexample for the proposed orthogonal control."""
from diagnose import *
a=z.E/'if4_a65'
check=z.verify(a,'37d9bdc0a9d778ea9a32b3fbf9b3975a620bab671f87bcf6bbe65622b98d3b15')
def lookup(rows):
    return {(t['target'],t['seed']):t for t in rows}
b=lookup([r for r in z.read(D/'diagnosis.tsv') if (r['base'],r['panel'])==('v2','W0')])
m=lookup(z.read(a/'decomp/poses.tsv'))
e=lookup(z.read(a/'crosscheck.tsv'))
assert len(b)==24 and b.keys()==m.keys()==e.keys()
summary={}
for x,y in [('lrms','fixed'),('pocket','pocket_c1'),('centered','translated'),('shift','center'),('shape_lb','rigid'),('trans22_lb','fixed_frame_translation_floor_022'),('transplant15','cross_15'),('transplant20','cross_20'),('ref20','ref_20')]:
    diff=max(abs(float(t[x])-float((m if y in m[j] else e)[j][y])) for j,t in b.items())
    assert diff<1.e-4,(x,diff)
    summary[x]=diff
# Direct numerical checks for limiting cases, including mirror reflection.
u=np.array([[0.,0.,0.],[1,0,0],[0,2,0],[0,0,3]])
for d in (0.,.2,2.,4.,9.):
    r,_=decomp(u+[d,0,0],u,np.arange(4)[None])
    assert r['shape']<1.e-8 and abs(r['rigid2']-max(0,d-2))<1.e-8 and abs(r['trans22']-max(0,d-.22))<1.e-8
mirror=decomp(u*[-1,1,1],u,np.arange(4)[None])[0]['shape']
assert mirror>.1
# For perpendicular normals the mean lateral displacement is >= mean face height (eps -> 0).
hopt=3.5*1.8**2/(.35**2+1.8**2)
upper=math.exp(-.5*3.5**2/(.35**2+1.8**2))
assert abs(math.exp(-.5*((hopt-3.5)/.35)**2-.5*(hopt/1.8)**2)-upper)<1.e-12
assert max(math.exp(-.5*((d-3.5)/.35)**2-.5*(d/1.8)**2) for d in np.linspace(0.,8.,2001))<=upper+1.e-12
s=b['7E9I','20270103']
minshift=float(s['shift'])-math.sqrt(4.-float(s['centered'])**2)
results=dict(section65=check,n_w0=24,max_abs_delta=summary,mirror_rms=mirror,
             orthogonal_pair_bound=upper,orthogonal_hopt=hopt,translation_to_reach_2=minshift)
print(z.dump(results))
write('challenge.json',z.dump(results)+'\n')
