"""Wave 4 proposal. Pure function of the sequence and the tested set, no I/O."""
from hashlib import sha256

def checked_set(seq,S):
    if not isinstance(seq,str) or not seq or set(seq)-set('AUGC'):
        raise ValueError('expected canonical RNA')
    G={i for i,n in enumerate(seq) if n=='G'}
    v=list(S)
    if len(v) not in (8,12) or any(type(i)!=int for i in v) or len(set(v))!=len(v) or not set(v)<=G:
        raise ValueError('expected 8 or 12 distinct zero-based G indices')
    return G,set(v)

def jmax(seq,S):
    """Return None if no equal-size wrong set exists, else a new ascending list."""
    G,s=checked_set(seq,S)
    k=min(len(G-s),len(s))
    if k==0:return None
    def rank(i):
        return (sha256(f'W4J.v1|{seq}|{i}'.encode('ascii')).digest(),i)
    keep=sorted(s,key=rank)[:len(s)-k]
    add=sorted(G-s,key=rank)[:k]
    ans=sorted(keep+add)
    assert len(set(ans))==len(s) and len(s-set(ans))==k
    return ans
