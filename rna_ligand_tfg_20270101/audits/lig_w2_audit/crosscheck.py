"""Independent field-level and complete manifest checks. No edits to source workspaces."""
from summary import *
def ground(r):
    return (r['base'],r['arm'],r['target'],r['seed'],r['state'])
def compare(a,b):
    x={ground(r):r for r in a};y={ground(r):r for r in b}
    assert len(x)==len(a)==len(b)==len(y) and x.keys()==y.keys()
    same=set.intersection(*(set(r) for r in a+b))-{'base','target','arm','seed','state'}
    assert {'pose_sha','lrms','pli','c1','lddt30','valid','safe','pb_pass','probe_clashes','full15','full20','tetra_fail','break_link','cww_f1','nc17_f1'}<=same
    diffs=[]
    for k in x:
        for tag in sorted(same):
            if x[k][tag]!=y[k][tag]:diffs.append((k,tag,x[k][tag],y[k][tag]))
    return dict(rows=len(x),fields=sorted(same),cells=len(x)*len(same),n_diff=len(diffs),diffs=diffs)
def blind():
    a=load(X/'blind_scores.json')
    p=A/'eval/all/poses.json'
    out=compare(a,load(p))
    assert len(a)==144 and sha(B49/'poses.json')=='207fb865568f0b50784d9b41a4d126263f36fcb7cfa09786b1c29f5365f5be81'
    def wanted(z):return [r for r in z if r['base']=='v2' and r['target'] in W0 and r['arm']==NO]
    old=compare(wanted(a),wanted(load(B49/'poses.json')))
    assert old['rows']==36
    return dict(a51=out,b49=old)
def confirm():
    z=load(X/'v2_scores.json')
    m={(r['id'],int(r['seed'])):r for r in read(U/'matrix.tsv')}
    d={(r['id'],int(r['seed'])):r for r in read(U/'decisions.tsv')}
    assert len(m)==len(d)==len(read(X/'crosscard.tsv'))==12 and len(z)==36
    n=0
    for r in z:
        key=r['target'],r['seed'];x=m[key];w=d[key]
        if r['state']=='raw':
            for col,src in [('atom_order_sha','order'),('features_sha','features'),('input_sha','input_sha'),('rank','rank'),('rank_score','score'),('tape_sha','tape_sha'),('raw_sha','raw_sha')]:
                assert x[col]==str(r[src]),(key,col,x[col],r[src])
                n+=1
            for col in ['skip','rollback']:assert w[col]==str(r[col]);n+=1
            assert w['why']==','.join(r['why']);n+=1
        which=dict(raw='raw',fixed_budget='fixed',with_rollback='accepted')[r['state']]
        for col in ['safe','nb15','nb20','narrow','bond_bad','flipped','pb_pass','pb_complete','lig_chiral_fail','lig_ez_fail']:
            src=dict(nb15='full15',nb20='full20',narrow='outside_narrow',flipped='tetra_fail').get(col,col)
            assert w[which+'_'+col]==str(r[src]),(key,which,col,w[which+'_'+col],r[src])
            n+=1
    return dict(rows=len(z),cells=n,n_diff=0)
def check_all(p):
    root=verify(p)
    paths=set()
    for line in (p/'SHA256SUMS').read_text().splitlines():
        _,f=line.split('  ',1);q=(p/f).resolve();assert q not in paths;paths.add(q)
    extra=[str(q.relative_to(p)) for q in p.rglob('*') if q.is_file() and q!=p/'SHA256SUMS' and q.resolve() not in paths and not (set(q.relative_to(p).parts)&{'runtime','__pycache__'})]
    external={U/'curation/sources.sha256':'e8de398456d4c7c779de81fbf7fdbbd7620b2683155f906a22cadf37b49157ca',
              U/'ccd_check/host.sha256':'00246060121e20030f12bfad1dafe322434a7f4a03b9645095de113997f28217',
              U/'ccd_check/structure.sha256':'5dafbb6db8f023f9d11a59277f00b83756b71d423e2f1f8746c6ee0e68a471ca'}
    sub=[]
    safe=[A,U,C,I,B46,B49,W,A48,B43,NATIVE,E/'lig_w0_v1def',X.parent/'b06_p0_and_kernel_audit',X.parent/'b12_w1b_audit']
    for q in sorted(paths):
        if q.name=='SHA256SUMS' or q.suffix=='.sha256':
            # Pinned lists cover the 8 nominated structures, release calendar, CCD and host code.
            if q in external:assert sha(q)==external[q]
            lines=q.read_text().splitlines()
            for item in lines:
                h,f=item.split('  ',1)
                dest=((T.parent if f.startswith(T.name+'/') else q.parent)/f).resolve()
                assert (q in external or any(dest.is_relative_to(x) for x in safe)) and sha(dest)==h,(q,dest)
            sub.append(dict(name=str(q.relative_to(p)),n=len(lines)))
    assert root==sha(p/'SHA256SUMS')
    return dict(name=p.name,sha=root,n=len(paths),extra=extra,checked_nested=sub)
def inventory():
    assert verify(C)=='c7d6a2e3274266d87233da3be28e80e72c14a813434f8ad3b4c0d74d7f431bce'
    assert verify(I)=='746d9881e0517755206f98d854792a667920c75df21909ebba10af3526fdac9b'
    for p in (U,C,A,A48):assert sha(p/'hpolish_v3.py')==H
    assert sha(U/'graphs.json')==sha(C/'graphs.json') and sha(U/'confirm_inputs.tsv')==sha(C/'confirm_inputs.tsv')==CONF
    return [check_all(p) for p in [I,C,U,A]]
def main():
    out=dict(**blind(),v2=confirm())
    for k,v in out.items():
        print(k,v['rows'],v['cells'],v['n_diff'])
        assert v['n_diff']==0,v.get('diffs',[])[:4]
    out['artifacts']=inventory()
    for r in out['artifacts']:print(r['name'],r['sha'],r['n'],len(r['checked_nested']),r['extra'][:8])
    out['freeze']={k:verify(X,k) for k in ('adapter.sha256','protocol.sha256')}
    put(X/'checked.json',out)
if __name__=='__main__':main()
