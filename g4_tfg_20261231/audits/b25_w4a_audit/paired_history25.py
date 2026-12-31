"""Post hoc paired context only. Excludes historical trajectories from the primary tests."""
from shared import *
wave=load(D/'main_endpoints.json')
archive=load(B15/'endpoints.json')
old=load(B12/'endpoints.json')
def select(rs,k,st,a):
    b,=[r for r in rs if r['seed']==Z and r['entity']=='K2' and r['id']==k and r['stage']==st and r['arm']==a]
    assert sha(T/b['source'])==b['pred_sha'] and b['tape']==sha(data(k))
    return b
def recent(uid,st,a):
    x,=[r for r in wave if r['uid']==uid and r['stage']==st and r['run']=='S' and r['arm']==a]
    assert sha(T/x['source'])==x['pred_sha']
    return x
def main():
    records=[]
    for uid in ('u01','u02','u25','u19'):
        k=R[uid]['id'];s=R[uid]['S']
        for st in STAGES:
            prev=select(archive,k,st,'CoordTwoStage')
            a=recent(uid,st,'T');b=recent(uid,st,'C')
            assert a['tape']==b['tape']==prev['tape']
            m=load((T/prev['source']).parent/'meta.json')
            same_set=sorted(sum(m['rings'],[]))==s
            row=dict(id=k,uid=uid,stage=st,set_size=len(s),same_membership=same_set,tape=prev['tape'])
            for tag,r in [('prior_oracle',prev),('C',b),('T',a)]:
                row.update({tag+'_'+key:r[key] for key in ('safe7_full','safe_valid_full','safe_path_full','hits','rms_core_AA','pred_sha')})
            records.append(row)
    out('historical_oracle',records)
    # The 7Q48 8G single-cavity energy is mathematically the same in the older kernel, but the graphs differ.
    k='7Q48'
    p=(T/select(old,k,'polished','ExplicitCoord')['source']).parent
    q=(T/recent('u02','polished','C')['source']).parent
    a,b=[load(f/'meta.json') for f in [p,q]]
    assert sorted(sum(a['rings'],[]))==b['S_input'] and a['tape_sha']==b['tape_sha']
    off=[]
    for i,(r,v,x,y) in enumerate(zip(*(load(f/'forces.json') for f in (p,q)),*(load(f/'step_stats.json') for f in (p,q)))):
        assert v['t']==r['t']==x['t']==y['t'] and x['i']==y['i']==i+94
        off.append(dict(i=i+94,t=x['t'],prev_loss=min(r['assignment_costs']),new_loss=v['coord']['loss'],
                  prev_ion=r['ion_assignment'][0],new_ion=v['coord']['ion'],previous_vjp_rms=x['vjp_rms'],
                  current_vjp_rms=y['vjp_rms'],abs_delta_vjp=abs(y['vjp_rms']-x['vjp_rms'])))
    assert len(off)==66
    out('historical_8G_steps',off)
if __name__=='__main__':main()
