from lig_eval_core import *
# A single synthetic nucleotide with canonical naming. No experimental coordinates.
q='A'
r=sorted({a for pair in BOND[q] for a in pair})
p=np.random.default_rng(313).normal(size=(len(r),3))
print(dump(dict(id='synthetic',seq=q,xyz=[[1,a,list(v)] for a,v in zip(r,p)])))
