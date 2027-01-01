"""Parameter support and permutation audit. Preserve absent roles instead of silently calling this a capacity match."""
from score76 import *
def analyze():
    invariant_inputs();seen=defaultdict(set);frames={}
    for n,r in groups.items():
        fr=frame(n);ctx=nn.Context(fr['chains'],fr['mol'])
        frames[n]=ctx
        if r['split']=='train':
            for l in ['main']+(['joint'] if r['joint']=='True' else []):
                for i in ['rna','lig']:seen[l,i].update(getattr(ctx,i).tolist())
    report=[]
    for r in read(A/'scored.tsv'):
        n,l=r['name'],r['layer'];ctx=frames[n]
        for perm in (ctx.geo_perm,ctx.rna_perm,ctx.lig_perm):
            assert t.equal(t.sort(perm).values,t.arange(len(perm)))
        assert not (ctx.geo_perm==t.arange(len(ctx.geo_perm))).any()
        typed=ctx.left*32+ctx.right;shuf=ctx.shuf_left*32+ctx.shuf_right
        assert t.equal(typed.sort().values,shuf.sort().values)
        geog=typed[ctx.geo_perm]
        counts=dict(type_pair_changed=int((typed!=shuf).sum()),geo_pair_changed=int((typed!=geog).sum()),geo_moved=len(typed),
            ligand_changed=int((ctx.lig!=ctx.lig[ctx.lig_perm]).sum()),rna_changed=int((ctx.rna!=ctx.rna[ctx.rna_perm]).sum()))
        assert all(counts[k]==int(r[k]) for k in counts)
        assert all(v>0 for v in counts.values())
        unknown={k:sorted(set(getattr(ctx,k).tolist())-seen[l,k]) for k in ['rna','lig']}
        report.append(dict(layer=l,name=n,block=groups[n]['block'],edges=len(typed),**counts,
            train_RNA_types=len(seen[l,'rna']),train_lig_types=len(seen[l,'lig']),
            new_RNA_types=unknown['rna'],new_lig_types=unknown['lig'],new_lig_atoms=sum(k in unknown['lig'] for k in ctx.lig.tolist())))
    return report
if __name__=='__main__':
    out=analyze();table(D/'control_support.tsv',out)
    print([(r['layer'],r['name'],r['new_lig_types'],r['new_lig_atoms']) for r in out if r['new_lig_atoms']])
    print('changed min',min(r['type_pair_changed']/r['edges'] for r in out),min(r['geo_pair_changed']/r['edges'] for r in out))
