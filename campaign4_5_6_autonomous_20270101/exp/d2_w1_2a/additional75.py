"""Descriptive audit of the joint-dose criterion by nested comparator sets."""
from base75 import *
def main():
    c=collections.Counter(r['block'] for r in rows('groups.tsv') if r['split']=='train')
    print('Train',c,'entry-weighted inverse concentration',sum(c.values())**2/sum(n*n for n in c.values()))
    v=rows('scored.tsv');out=[]
    for layer,s in [('main','d'),('main','w'),('joint','d')]:
        a=[fetch(r['file']) for r in v if r['layer']==layer and r['name'].startswith(s)]
        controls=['type','geo','dist','TrueForce','J_perm_DA','J_shift_stack','NonSpec_Compress','J_ortho_stack']
        for mask in ('clean','all'):
            def merged(key):
                return t.cat([g[key][g['moved_mask']&(~g['hard'] if mask=='clean' else True)] for g in a])
            def valid(u,v):
                return (u>1.e-7)&(v>1.e-7)&(u>=.95*v)&(u<=1.05*v)
            def passed(k):
                x,y=merged('step_full'),merged('att_full')
                return valid(merged('step_'+k),x)&valid(merged('att_'+k),y)&(merged('gap_'+k)>=.1*y)
            z=t.stack([passed(k) for k in controls])
            out.append(dict(layer=layer,split=s,mask=mask,n=z.shape[1],
                max_step=float(merged('step_full').max()),neural_3=int(z[:3].all(0).sum()),primary_active_4=int(z[:4].all(0).sum()),
                extended_active_7=int(z[:7].all(0).sum()),all_active_8=int(z.all(0).sum()),
                **{k:int(p.sum()) for k,p in zip(controls,z)}))
    table=list(out)
    dump('additional.tsv',table)
if __name__=='__main__':guard();main()
