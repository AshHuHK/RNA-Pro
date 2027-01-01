"""Post hoc support check. Only count learned roles absent from Train, never change a weight or prediction."""
from score76 import *
def analyze():
    out=[]
    for r in read(D/'control_support.tsv'):
        stop();l=r['layer'];n=r['name'];k=groups[n]['key']
        no=set(json.loads(r['new_lig_types']))
        if not no:continue
        fr=frame(n);ctx=nn.Context(fr['chains'],fr['mol'])
        ids=[i for i,v in enumerate(ctx.lig.tolist()) if v in no]
        assert len(ids)==int(r['new_lig_atoms'])
        a=read_tensors(check(A/f'data/{n}_ref.npz',rows[n,'ref']['sha256']))
        pts=a['x'][:,:,ids].flatten(1,2)
        closest=t.cat([cd(z,ctx.xyz).amin((1,2)) for z in pts.split(128)])
        for b in (0,1):
            select=(a['bin']==b)&(~a['hard'])
            out.append(dict(layer=l,name=n,target=k,role=no,bin=b,n=int(select.sum()),atoms=len(ctx.lig),
                unseen=len(ids),in_65=int((closest[select]<6.5).sum()),in_45=int((closest[select]<4.5).sum())))
    return out
if __name__=='__main__':
    out=analyze()
    s=[r for r in out if r['name'][0]=='w']
    print({k:sum(r[k] for r in s) for k in ('n','in_65','in_45')})
    table(D/'unseen_roles.tsv',out)
