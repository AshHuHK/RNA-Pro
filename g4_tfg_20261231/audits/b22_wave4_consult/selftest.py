"""Synthetic input checks. Do not call build_a1.main here."""
import random
import build_a1
from wrong_set import jmax
rng=random.Random(2357)
n=0
for ng in range(8,26):
    seq='AGUC'*ng
    G=[k for k,v in enumerate(seq) if v=='G']
    for size in (8,12):
        if size>ng:continue
        for _ in range(32):
            S=rng.sample(G,size)
            J=jmax(seq,S)
            rng.shuffle(S)
            assert jmax(seq,S)==J
            if ng==size:assert J is None
            else:
                assert J==sorted(set(J)) and len(J)==size and set(J)<=set(G)
                assert len(set(S)-set(J))==min(size,ng-size)
            n+=1
print('max replacement and permutation',n)
for bad in ([0]*8,[0,1,2,3,4,5,6,-1],range(9),[0,1,2,3,4,5,6,11],[False,1,2,3,4,5,6,7],[0,1,2,3,4,5,6,7.0]):
    try:jmax('GGGGGGGGA',bad)
    except ValueError:continue
    raise AssertionError(bad)
print('reject malformed 6')
