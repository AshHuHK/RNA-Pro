"""Post-lock graph coverage ceiling only, never select or simulate extra commands."""
from panels import *
def family(s,m):
    for bits in product([0,1],repeat=3):
        columns=[s[a*m:(a+1)*m][::(-1 if b else 1)] for a,b in enumerate((0,)+bits)]
        orders=list(permutations((1,2,3)))
        for perm in orders:
            yield [[columns[a][j] for a in (0,)+perm] for j in range(m)]
def check():
    for k in PANELS['Folded11']:
        g=[qcmd(k,i) for i in candidates('P6plus2',k)]
        m=len(g[0]);s=sorted(sum(g[0],[]))
        full=list(family(s,m));assert len(full)==48 and all(x in full for x in g) and full[:6]==g[:6]
        for view,y in [('main',primary(k)),('extended',extended(k))]:
            def unordered(q):return [sorted(cyc) for cyc in q]
            enough=all(i in s for i in sum(y,[]))
            def possible_partition(q):
                a,b=unordered(q),unordered(y)
                return any(a[i:i+len(b)] in (b,b[::-1]) for i in range(1+len(a)-len(b)))
            avail=any(possible_partition(q) for q in full)
            counts=[sum(covers(q,y) for q in pool) for pool in [full[:6],g,full]]
            assert not counts[2] or avail
            assert not avail or enough
            why=('in_P6' if counts[0] else 'in_added_two' if counts[1] else 'outside_top_two' if counts[2]
                else 'missing_members' if not enough else 'no_partition' if not avail else 'uniform_order_incompatible')
            yield dict(id=k,view=view,m=m,clean18=k in CLEAN,members_cover=enough,unordered_layer_path_in_8=avail,
                       n_P6=counts[0],n_P6plus2=counts[1],n_full48=counts[2],reason=why)
if __name__=='__main__':
    table=list(check());out('coverage48',table)
    for view in VIEWS:print(view,Counter(r['reason'] for r in table if r['view']==view))
