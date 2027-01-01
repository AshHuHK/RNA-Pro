"""Compare mathematically equivalent autograd schedules against locked d05 on a fixed rigid batch."""
import score76 as sc
from score76 import *
def swapped(state,z):
    empty,idx,a,b,feat,w=z
    emb=fn.embedding(a,state['left.weight'])*fn.embedding(b,state['right.weight'])
    v=t.cat([emb,feat],1)
    for i in ('0','2','4'):
        v=fn.linear(v,state['mix.'+i+'.weight'],state['mix.'+i+'.bias'])
        if i!='4':v=fn.silu(v)
    num=empty.flatten().index_add(0,idx,w*v.squeeze(-1))
    denom=empty.flatten().index_add(0,idx,w)+1.
    return (num/denom).view_as(empty).sum(-1)
def native(state,z):
    m=nn.Net()
    m.load_state_dict(state);m.eval().requires_grad_(False)
    return m(z)
if __name__=='__main__':
    name='d05'
    a=read_tensors(A/'data/d05_ref.npz')
    fr=frame(name);p=phys.Physics(fr['chains'],fr['mol'],fr['anchor'])
    ctx=nn.Context(fr['chains'],fr['mol']);states=layer_weights('main')
    expected=read_tensors(A/'scores/main_d05.npz')
    orig=read_tensors(WORK/'main_d05.npz')
    ii=t.where(a['bin']==1)[0];err=orig['delta_full'][ii]!=expected['delta_full'][ii]
    l=int(t.where(err)[0][0])//32*32;ix=ii[l:l+32];x=a['x'][ix]
    n=t.randn(a['x'].shape,generator=tape_rng('D2-step-v1',name,'ref'))[ix]
    print('diagnostic',l,ix.tolist())
    for my in [forward,swapped,native]:
        sc.forward=my
        out,force=sc.pieces(fr,p,ctx,states,x,True)
        out.update(sc.step(fr,p,x,force,False,n,a['L'][ix]))
        print(my.__name__,[(k,int((expected[k][ix]!=v).sum())) for k,v in out.items() if not t.equal(v,expected[k][ix])][:12])
