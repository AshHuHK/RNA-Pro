"""Recreate the proposed partition, compare every sequence/chemical edge and quantify effective denominators."""
from peer73 import *
ar={r['id']:r for r in read(A/'classified.tsv')}
tr={r['id'] for r in read(A/'train.tsv')};dv={r['id'] for r in read(A/'internal_dev.tsv')}
rec=peerrec();post=set(rec)-set(q)
grp={g:{k for k in post if rec[k]['group']==g} for g in ('W0','C4','X4','R4')}
p0={k for k in q if ar[k]['stream']=='RNA'}
assert set(ar)==set(q) and len(tr|dv)==len(tr)+len(dv)
def compute():
    fields={'exact':'seq','k20':'w','global80':'global80','infix80':'local80'}
    aedges={(t['first'],t['second']):t for fn in ['links.tsv','panel_pairs.tsv'] for t in read(A/fn)}
    assert all(r['id'] in post and set(r['seq'].split(','))==rec[r['id']]['seq'] and {r['ccd']}==rec[r['id']]['ccd'] for r in read(A/'holdout/panels.tsv'))
    for k,r in ar.items():
        for key,val in q[k].items():assert r[key]==val
        assert r['generic']==chem[r['ccd']]['generic'] and r['murcko']==chem[r['ccd']]['scaffold']
    internal=defaultdict(set);recalc={};missing=Counter();nd=0;nall=0
    for k,h in itertools.chain(combinations(sorted(q),2),product(sorted(q),sorted(post))):
        t=aedges.get((k,h),{});tags=set(t.get('edge','').split(','))-{''};v=edge(rec[k],rec[h])
        own=v&RNA-{'fam'}
        assert own=={fields[z] for z in tags&set(fields)},(k,h,own,t)
        assert len(rec[k]['w']&rec[h]['w'])==int(t.get('n20',0))
        if h in post:
            for key,field in [('ccd','ccd'),('murcko','scaffold'),('generic','ring')]:assert int(t[key])==int(field in v)
        else:
            assert ('family' in tags)==(ar[k]['family']==ar[h]['family'])
            assert ('doi' in tags)==bool(ar[k]['doi'] and ar[k]['doi'].lower().strip()==ar[h]['doi'].lower().strip())
        if 'family' in tags:v.add('A_family')
        if 'doi' in tags:v.add('doi')
        if 'fam' in v and 'family' not in tags:missing['B_only']+=1
        if 'family' in tags and 'fam' not in v:missing['A_only']+=1
        if v:recalc[k,h]=v
        nall+=1;nd+=int(h in post)
    afields=(RNA-{'fam'})|{'A_family','doi'}
    blocks=parts(set(q),recalc,afields)
    ext={k:{z for (i,z),v in recalc.items() if v&afields and i in t and z in post} for k,t in blocks.items()}
    for head,items in blocks.items():
        assert {ar[k]['block'] for k in items}=={head}
        for k in items:
            assert set(ar[k]['veto_panel'].split(','))-{''}==ext[head]
            expected='caution' if ar[k]['caution'] else 'panel' if ext[head] else 'internal_dev' if any(ar[h]['family'] in {'THF','glutamine','telomeric_G4','DIR2s'} for h in items) else 'train'
            assert ar[k]['partition']==expected and ((k in tr)==(expected=='train')) and ((k in dv)==(expected=='internal_dev'))
    for key in ('train','internal_dev'):
        for r in read(A/(key+'.tsv')):assert all(ar[r['id']][x]==y for x,y in r.items())
    print('all',nall,'to external',nd,'family flags',missing,'components',len(blocks))
    return recalc,afields,dict(n_pairs=nall,n_post=nd,n_labels_disagree=missing,n_A_components=len(blocks))
def metrics(edges,F):
    allF=F|RNA
    bins={'Train':tr,'Dev':dv,**grp,'Post':post}
    out=[];sample=[];detail=[];U=tr|dv
    clean={k for k in q if obs[k].get('strict') and not set(caution)&rec[k]['ccd']}
    for left,right in [('Train','Dev')]+list(product(['Train','Dev'],list(grp)+['Post'])):
        for mode,mask in [('both',U),('pure',p0),('rnp',set(q)-p0)]:
            x=bins[left]&mask;y=bins[right]&(mask|post)
            seen=defaultdict(set);pairs=Counter();extra=0
            for k,h in product(sorted(x),sorted(y)):
                u=edge(rec[k],rec[h]);a=edges.get((k,h),edges.get((h,k),set()))
                if a&allF:u.add('union_rna')
                for e in u:seen[e].add(k);pairs[e]+=1
                if mode=='both' and right!='Post' and u:detail.append(dict(left=left,right=right,k=k,h=h,tags=u))
            out.append(dict(left=left,right=right,stream=mode,n=len(x),m=len(y),**{key:len(seen[key]) for key in sorted(RNA|LIG|{'scaffold','union_rna'})},edges=dict(pairs)))
    for label,mask in [('both',U),('pure',p0),('rnp',set(q)-p0)]:
        for g,base in [('Train',tr),('Dev',dv)]:
            sel=base&mask
            modes=[('as_given',sel),('clean',sel&clean)]
            for mode,ex in [('no_direct',LIG),('W0_joint',allF|LIG),('old16_joint',allF|LIG),('post20_joint',allF|LIG),('post20_joint_clean',allF|LIG),('all207_bridge',allF|LIG)]:
                panels=grp['W0'] if mode=='W0_joint' else post-grp['R4'] if mode=='old16_joint' else post
                comp=parts((set(q) if mode=='all207_bridge' else U)|panels,edges,ex)
                blocked=set().union(*(s for s in comp.values() if s&panels))
                subset=sel-blocked
                if mode=='post20_joint_clean':subset&=clean
                modes.append((mode,subset))
            for mode,sub in modes:
                b=parts(sub,edges,allF);c=parts(sub,edges,allF|LIG)
                sample.append(dict(stream=label,partition=g,stage=mode,**size(b),joint_blocks=len(c),joint_eff=size(c)['n_eff'],
                  ccd=len(set().union(*(rec[k]['ccd'] for k in sub))),generic=len(set().union(*(rec[k]['ring'] for k in sub))),
                  short_only=sum(not rec[k]['w'] for k in sub),members=sorted(sub)))
    for v in sample:
        if v['stream']=='pure':print(*(v[key] for key in list(v)[:8]))
    for v in out:
        if v['stream']=='both':print(*(v[key] for key in ['left','right','n','union_rna','ring','ccd']))
    return out,sample,detail
if __name__=='__main__':
    es,fields,s=compute()
    m,sz,de=metrics(es,fields)
    put(D/'edge_checks.json',s)
    table(D/'partition_cross.tsv',m);table(D/'partition_capacity.tsv',sz);table(D/'partition_flags.tsv',de)
