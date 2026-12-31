"""Diagnostic contrasts after locks. No branch uses a reference label to select a model output."""
from panels import *
from scaling import coordinates
def compare(a,b,p):
    if a is None or b is None:return dict(valid_pair=False)
    if a['entity']==b['entity']:assert a['tape']==b['tape']
    assert a['ref_tape']==b['ref_tape']
    return dict(valid_pair=True,lead=a['tag'],control=b['tag'],safe=a['safe7_full'],safe_ctrl=b['safe7_full'],
        lead_rings=rings(a,p),control_rings=rings(b,p),lead_path=paths(a,p),control_path=paths(b,p),
        dR=rings(a,p)-rings(b,p),dP=paths(a,p)-paths(b,p),dE=a[p+'hits']-b[p+'hits'],
        d_core_A=a[p+'rms_core_AA']-b[p+'rms_core_AA'],d_probe=a['clashscore']-b['clashscore'],
        ratio_rg=a['rg']/b['rg'],ratio_rg_core=a['rg_core']/b['rg_core'],
        ctrl_shrink_upper=b[p+'compress_upper'],ctrl_scale_upper=b[p+'scale_upper'],
        beats_shrink=rings(a,p)>b[p+'compress_upper'],beats_scale=rings(a,p)>b[p+'scale_upper'])
def baseline(s):
    for pool in s.pools:
        for k,rule,view,st in product(participants(pool),RULES,VIEWS,STAGES):
            p=VIEWS[view];t=chosen(pool,k,rule)
            for b in (['A0','RNA'] if 'RNA_F' in s.baselines else ['A0']):
                a=s.row(k,t,st)
                yield dict(id=k,pool=pool,rule=rule,view=view,stage=st,
                       **compare(a,s.row(k,b,st),p))
def test_swap(s):
    for rec in pre['controls']:
        k=rec['id'];n=rec['slot'];case='A'+str(n)
        cmd=qcmd(k,case);good=edge(cmd)
        which=[p for p in POOLS[:2] if chosen(p,k,RULES[0])==case]
        assert which
        for j in ['Jrev','Jswap']:
            donor=rec['Jrev_in_pool'] if j=='Jrev' else []
            other=('A'+str(donor[0]) if donor else ('R' if j=='Jrev' else 'S')+str(n))
            bad=edge(qcmd(k,other))
            assert bad==edge(rec[j])
            assert len(good-bad)==len(bad-good)==(len(good) if j=='Jrev' else 4)
            for st in STAGES:
                x=s.row(k,case,st);y=s.row(k,other,st)
                def edgeinfo(r):
                    z,_=coordinates(r)
                    return {a:sum(frozen.hg(z,i,j) for i,j in subset)
                            for a,subset in [('shared',good&bad),('deleted',good-bad),('inserted',bad-good)]}
                xp=edgeinfo(x);yp=edgeinfo(y)
                assert xp['shared']+xp['deleted']==x['self_edges']
                assert yp['shared']+yp['inserted']==y['self_edges']
                for view,p in VIEWS.items():
                    yield dict(id=k,pools=which,kind=j,stage=st,view=view,matched_tape=x['tape'],
                        shared_n=len(good&bad),changed_n=len(good-bad),
                        **{'lead_'+a:h for a,h in xp.items()},**{'ctrl_'+a:h for a,h in yp.items()},
                        self_edges=x['self_edges'],ctrl_self_edges=y['self_edges'],
                        self_rings=x['self_rings'],ctrl_self_rings=y['self_rings'],
                        self_path=x['self_path'],ctrl_self_path=y['self_path'],
                        hits=x[p+'hits'],ctrl_hits=y[p+'hits'],ion_contacts=x['coord_contacts'],ctrl_ion_contacts=y['coord_contacts'],
                        core=x[p+'rms_core_AA'],ctrl_core=y[p+'rms_core_AA'],probe=x['clashscore'],ctrl_probe=y['clashscore'],
                        **compare(x,y,p))
def members(s):
    for k in IDS:
        if k=='8FYH':
            yield dict(id=k,applies=False,reason='no_fold')
            continue
        original=set(sum(qcmd(k,'A1'),[]));truth=set(sum(extended(k),[]))
        seq=IDX[k]['seq'];G={i for i,b in enumerate(seq) if b=='G'}
        assert original<=G and len(original)==len(truth)
        extra=G-original;z=min(len(extra),len(original))
        base=dict(id=k,m=len(original)//4,nG=len(G),S=sorted(original),actual_match=len(original&truth))
        if not z:
            assert k not in pre['wrong']
            yield dict(**base,applies=False,reason='all_G_required')
            continue
        def priority(i):return hashlib.sha256(f'W4J.v1|{seq}|{i}'.encode('ascii')).hexdigest(),i
        expected=set(sorted(extra,key=priority)[:z]+sorted(original,key=priority)[:len(original)-z])
        swap=set(pre['wrong'][k]['S'])
        assert expected==swap and len(original-swap)==z
        for n in range(1,7):
            a=qcmd(k,'A'+str(n));b=qcmd(k,'W'+str(n))
            assert original==set(sum(a,[])) and swap==set(sum(b,[]))
            assert [[sorted(swap)[sorted(original).index(pos)] for pos in row] for row in a]==b
        yield dict(**base,applies=True,reason='maximal_replacement',J=sorted(swap),replaced=z,kept=len(swap&original),
                   true_members_J=len(truth&swap),true_members_removed=len((original-swap)&truth),
                   true_members_added=len((swap-original)&truth),J_exact=swap==truth)
def matched(s):
    for k,st,view in product(PANELS['replaceable7'],STAGES,VIEWS):
        p=VIEWS[view]
        for rule in list(RULES)+[f'paired_slot_{i}' for i in range(1,7)]:
            if rule in RULES:
                main,wrong=[chosen(pool,k,rule) for pool in ['P6','P6_Jmax']]
            else:main='A'+rule[-1];wrong='W'+rule[-1]
            x=s.row(k,main,st);y=s.row(k,wrong,st)
            f=s.row(k,'A0',st)
            yield dict(id=k,stage=st,view=view,rule=rule,F_rings=rings(f,p),F_path=paths(f,p),
                       specific_gain=bool(paths(x,p)>max(paths(f,p),paths(y,p))),
                       **compare(x,y,p))
def duplicates(s):
    groups=defaultdict(list)
    for k,t in mainjobs()+ctrl():
        r=s.row(k,t)
        groups[k,r['entity'],r['tape'],dumps(r['q'])].append(t)
    for (k,e,tape,q),tags in groups.items():
        if len(tags)==1:continue
        hashes=[]
        for t in tags:
            p=path(k,t)
            hashes.append({f:sha(p/f) for f in ('raw.npz','polished.npz','raw_ions.npz','polished_ions.npz','force.npy')})
        assert all(z==hashes[0] for z in hashes)
        yield dict(id=k,entity=e,tape=tape,command=q,tags=tags,hashes=hashes[0])
if __name__=='__main__':
    s=Scores()
    out('paired_baselines',baseline(s));out('matched_decoys',test_swap(s));out('member_controls',members(s))
    out('wrong_set_matched',matched(s));out('duplicate_runs',duplicates(s))
