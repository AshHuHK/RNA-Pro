from shared import *
from grade import inputs
from statistics import mean
X='safe_path_full';Y='safe_valid_full';U='ext_safe_path_full';V='ext_safe_valid_full'
sums=('safe7_full full_lt15 full_lt20 ion_lt15 ion_lt20 lt15 lt20 break_gt2 short_lt13 missing_link out152_170 c1_wrong outliers '
      'n_edge hits n_ring valid path_ok safe_valid_full safe_path_full ext_n_edge ext_hits ext_n_ring ext_valid ext_safe_valid_full '
      'ext_safe_path_full n_cww cww_tp cww_gold rollbacks rejected tail_bad probe_clashes').split()
means='rms_core_AA rms_C1 lddt30 tm_C3_fixed cww_f1 rg rg_core ion_pair min_ion_RNA clashscore ranking_score'.split()
MAPP={'A1_ext':'A1_DMS_ext','A1_7Q48_8':'A1_7Q48_8','A2_RFM_m':'A2_RFM_m','A2_RFM_Slot1':'A2_RFM_Slot1'}
clean=[k for k in IDS if IDX[k]['clean18']]
nontrivial=[k for k in IDS if IDX[k]['seq'].count('G')>len(bases(k))]
panels={'All12':list(IDS),'Folded11':[k for k in IDS if k!='8FYH'],'clean18':clean,'nontrivial7':nontrivial,
        'clean18_no_8U5R':[k for k in clean if k!='8U5R_A']}
assert list(map(len,panels.values()))==[12,11,7,7,6]
def avg(rs,k):
    z=[r[k] for r in rs if r.get(k)!=None];return mean(z) if z else None
def agg(rows):
    z=dict(n=len(rows),n_applied=sum(r['run']!='F' for r in rows),n_families=len({r['family'] for r in rows}))
    if not rows:return dict(z,status='NA')
    return dict(z,status='measured',**{k:sum(int(r[k]) for r in rows) for k in sums},
          **{k:avg(rows,k) for k in means},probe_positive=sum(r['clashscore']>0 for r in rows),
          path_ids=[r['id'] for r in rows if r[X]],ext_path_ids=[r['id'] for r in rows if r[U]],
          failed=[r['trajectory'] for r in rows if not r['safe7_full']])
def delta(r,b):
    return {'delta_'+k:float(r[k])-float(b[k]) for k in [Y,X,V,U,'rms_core_AA','rms_C1','hits','lddt30','clashscore','full_lt20','rg','rg_core']}
def gettable(rr):
    back={(r['stage'],r['uid'],r['id'],r['run'],r['arm'],r['entity']):r for r in rr}
    assert len(back)==len(rr)
    def get(st,k,uid,var):
        if var=='F' or uid=='F' and var in ('C','T'):
            tag,arm,e='F','F','K2';uid='F'
        elif var=='LI2_F':tag,arm,e='F','F','LI2';uid='F'
        elif var=='LI2_T':tag,arm,e='ion','T','LI2'
        elif var in ('C','T'):tag,arm,e='S',var,'K2'
        elif var in ('CJ','TJ'):tag,arm,e='J',var[0],'K2'
        else:raise ValueError(var)
        return back.get((st,uid,k,tag,arm,e))
    return get
def summarize(rr,whole=True):
    get=gettable(rr);members={r['uid']:r for r in inputs()}
    groups=[];gates=[];decisions=[];detail=[];overlap=[];pairs=[]
    for key,mm in M.items():
        branch=MAPP[key]
        sets=[members[v] for v in mm.values() if v!='F']
        for panel,ks in panels.items():
            names=[k for k in ks if k in mm]
            applied=[k for k in names if mm[k]!='F']
            ss=[members[mm[k]] for k in applied]
            js=[r['id'] for r in ss if r['J'] is not None]
            hdr=dict(branch=branch,panel=panel,n_panel=len(ks),n_covered=len(names),n_guided=len(applied),n_legal_J=len(js))
            overlap.append(dict(hdr,n_ext=sum(v['n_ext'] for v in ss),n_input=sum(v['n'] for v in ss),
                sum_tp=sum(v['ext_tp'] for v in ss),n_exact=sum(v['ext_exact'] for v in ss),
                n8=sum(v['n']==8 for v in ss),n12=sum(v['n']==12 for v in ss),
                fallback=[k for k in names if k not in applied]))
            for st in STAGES:
                base=dict(hdr,stage=st)
                for subset,kk,variants in [('whole',names,['F','C','T']),('J_matched',js,['F','C','T','TJ'])]:
                    if not whole and subset=='J_matched':continue
                    if key=='A1_ext' and subset=='J_matched':variants=variants+['CJ']
                    runs={v:[get(st,k,mm[k],v) for k in kk] for v in variants}
                    for v,rs in runs.items():
                        assert all(r is not None for r in rs)
                        groups.append(dict(base,subset=subset,variant=v,**agg(rs)))
                    if not kk:continue
                    tt=runs['T'];ff=runs['F'];cc=runs['C']
                    new=[t['id'] for t,b in zip(tt,ff) if t[X] and not b[X]]
                    lost=[t['id'] for t,b in zip(tt,ff) if b[X] and not t[X]]
                    good=[k for k in new if k in nontrivial]
                    def count(a,col):return sum(r[col] for r in a)
                    decision=dict(base,subset=subset,n_eval=len(kk),new_vs_F=new,lost_vs_F=lost,
                          new_nontrivial=good,T_paths=count(tt,X),T_rings=count(tt,Y),T_ext_paths=count(tt,U),
                          F_paths=count(ff,X),F_rings=count(ff,Y),C_paths=count(cc,X),C_rings=count(cc,Y))
                    for v,rs in runs.items():
                        if v=='T':continue
                        decision.update({v+'_delta_'+k:count(tt,k)-count(rs,k) for k in [X,Y,U,V]})
                    fpass=count(tt,X)>count(ff,X) and count(tt,Y)>=count(ff,Y)
                    cpass=count(tt,X)>count(cc,X);cr=count(tt,Y)>count(cc,Y)
                    if subset=='whole':
                        decision.update(beats_F=fpass,beats_C_paths=cpass,beats_C_rings=cr,
                            pass_primary=fpass and cpass and cr,pass_path_only=fpass and cpass)
                    else:
                        jj=runs['TJ']
                        decision.update(J_paths=count(jj,X),J_rings=count(jj,Y),
                            pass_specificity=bool(good) and all(count(tt,v)>max(count(ff,v),count(jj,v)) for v in (X,Y)))
                    gates.append(decision)
                    if panel!='All12' or subset!='whole':continue
                    for k,t in zip(kk,tt):
                        uid=mm[k];eligible=k in js
                        simple=dict(branch=branch,id=k,stage=st,uid=uid,applied=k in applied,nontrivial=k in nontrivial,
                              J_eligible=eligible,clean18=k in clean)
                        for v in ('F','C','T','TJ','CJ'):
                            if v.endswith('J') and (not whole or not eligible or v=='CJ' and key!='A1_ext'):continue
                            b=get(st,k,uid,v)
                            detail.append(dict(simple,variant=v,trajectory=b['trajectory'],**{a:b[a] for a in
                              ['safe7_full',Y,X,V,U,'hits','ext_hits','rms_core_AA','rg_core','clashscore','ranking_score','S','valid','path_ok']}))
                            if v in ('T','CJ'):continue
                            pairs.append(dict(simple,control=v,T=t['trajectory'],compare=b['trajectory'],T_rings=t[Y],T_path=t[X],
                                ctrl_rings=b[Y],ctrl_path=b[X],ctrl_safe=b['safe7_full'],**delta(t,b),
                                compress_upper=b['compress_upper'],scale_upper=b['scale_upper'],ext_scale_upper=b['ext_scale_upper'],
                                exceeds_scaling=t[Y]>b['scale_upper'],ext_exceeds_scaling=t[V]>b['ext_scale_upper'],
                                ratio_rg=t['rg']/b['rg'],ratio_rg_core=t['rg_core']/b['rg_core']))
        if key=='A1_7Q48_8':continue
        for st in STAGES:
            h={g['panel']:g for g in gates if g['branch']==branch and g['stage']==st and g['subset']=='whole'}
            z=[h[t] for t in ('All12','clean18')]
            jc=[g for g in gates if g['branch']==branch and g['stage']==st and g['subset']=='J_matched' and g['panel']=='All12']
            decisions.append(dict(branch=branch,stage=st,pass_gain=all(g['pass_primary'] for g in z),
                pass_sensitive=all(g['pass_path_only'] for g in z),pass_membership=jc[0]['pass_specificity'] if jc else None))
    if whole:
        for name,r in [('groups',groups),('panel_gates',gates),('decisions',decisions),('by_target',detail),
                      ('paired_scale',pairs),('membership_groups',overlap)]:out(name,r)
    return groups,gates

def promotions(rr):
    get=gettable(rr);dec=[];ion=[]
    eligible={'7Q48':(8,12),'8U5R_A':(12,)}
    labels=[(uid,z['id']) for uid,z in R.items() if len(z['S']) in eligible.get(z['id'],())]
    assert labels==[('u01','7Q48'),('u02','7Q48'),('u03','7Q48'),('u25','8U5R_A')]
    for st in STAGES:
        for uid,k in labels:
            f,c,t,j=[get(st,k,uid,v) for v in ('F','C','T','TJ')]
            assert (j is None)==(uid=='u01')
            row=dict(id=k,uid=uid,stage=st,branches=[b for b,mm in M.items() if mm.get(k)==uid],
                     size=len(R[uid]['S']),legal_J=bool(j),
                     pass_count=bool(t[X] and not f[X] and (not j or not j[X])),
                     pass_extended=bool(t[U] and not f[U] and (not j or not j[U])))
            for v,a in [('F',f),('C',c),('T',t),('J',j)]:
                for key in [X,Y,U,V,'hits','ext_hits','rms_core_AA','safe7_full']:
                    row[v+'_'+key]=a[key] if a else None
            dec.append(row)
            if len(R[uid]['S'])!=12:continue
            lf,lt=get(st,k,uid,'LI2_F'),get(st,k,uid,'LI2_T')
            assert len({r['tape'] for r in (lf,lt,t,f)})==1
            for col in [X,Y,U,V,'hits','ext_hits','rms_core_AA','rms_C1','lddt30','clashscore','ion_pair','min_ion_RNA','full_lt20','full_lt15','break_gt2']:
                a,b,v,u=(r[col] for r in (f,t,lf,lt))
                ion.append(dict(id=k,uid=uid,stage=st,field=col,K2_F=a,K2_T=b,LI2_F=v,LI2_T=u,d_K2=b-a,d_LI2=u-v,
                                interaction=(b-a)-(u-v),k_t_safe=t['safe7_full'],li_t_safe=lt['safe7_full']))
    out('promotion',dec);out('ion',ion)
def endpoints(rr):
    grouped=[];bads=[]
    for stage in STAGES:
        z=[r for r in rr if r['stage']==stage]
        assert len(z)==95
        for q,a,e in [('S','C',None),('S','T',None),('S',None,None),('F',None,'K2'),('F',None,'LI2'),
                      ('J','C',None),('J','T',None),('J',None,None),('ion','T',None),('replica','T',None)]:
            g=[r for r in z if r['run']==q and (not a or r['arm']==a) and (not e or r['entity']==e)]
            grouped.append(dict(stage=stage,run=q,arm=a,entity=e,**agg(g)))
        new=[r for r in z if r['run'] in ('S','J','ion')]
        unique={}
        for r in new:
            unit=(r['id'],r['entity'],r['arm'],tuple(r['S']))
            if unit in unique:assert r['pred_sha']==unique[unit]['pred_sha'] and r['id']=='7QA2'
            unique.setdefault(unit,r)
        assert len(new)==79 and len(unique)==78
        grouped.append(dict(stage=stage,run='new_executions',arm=None,entity=None,**agg(new)))
        grouped.append(dict(stage=stage,run='distinct_inputs',arm=None,entity=None,**agg(list(unique.values()))))
        if stage=='polished':
            for r in z:
                if r['safe7_full']:continue
                bads.append({k:r[k] for k in ('trajectory','S','full_lt15','full_lt20','ion_lt20','break_gt2',
                           'short_lt13','missing_link','c1_wrong','outliers','clashscore','probe_clashes','last_bad',
                           'rejected','rollbacks','tail_bad','pairs','pred_sha')})
    out('safety',grouped);out('failures',bads)
    out('endpoints',rr,('trajectory run id uid entity arm stage size S family clean18 safe7_full full_lt15 full_lt20 '
       'lt15 lt20 ion_lt15 ion_lt20 break_gt2 short_lt13 missing_link out152_170 c1_wrong outliers bond_min bond_max '
       'min_link max_link ion_pair min_ion_RNA hits n_edge valid n_ring path_ok safe_valid_full safe_path_full '
       'ext_hits ext_n_edge ext_valid ext_n_ring ext_safe_valid_full ext_safe_path_full recovered ext_recovered '
       'missing_input_recovered ext_missing_input_recovered rms_core_AA rms_C1 lddt30 cww_tp n_cww cww_gold cww_f1 tm_C3_fixed rms_core_C1 '
       'rg rg_core ranking_score clashscore added_H probe_clashes probe_worst rollbacks rejected tail_bad last_bad '
       'compress_upper scale_upper ext_compress_upper ext_scale_upper tape ref_tape pred_sha source source_sha').split())
def supplement(rr):
    # No G mask. All directed contacts, not just the known G sites. Diagnostic only.
    sys.path.insert(0,str(D.parent/'b18_w2_w3_audit'))
    from negatives import scan
    rows=[]
    for r in rr:
        k=r['id'];seq=IDX[k]['seq']
        with np.load(T/r['source']) as z:x=frozen.atoms(z,0,seq)
        a=scan(x,seq);q=ex(k)
        def canon(z):
            i=z.index(min(z));return tuple(z[i:]+z[:i])
        gold={canon(z) for z in q}
        valid={canon(z) for z,p in zip(a['oriented_cycles'],a['planes']) if p<=.65}
        novel=sorted(valid-gold)
        extra=[v for v in a['stacks'] if any(canon(z) not in gold for z in v)]
        assert len(valid&gold)==r['ext_valid']
        rows.append(dict(trajectory=r['trajectory'],stage=r['stage'],safe7_full=r['safe7_full'],gg_contacts=a['gg'],
            cycles=a['cycles'],valid=a['valid_rings'],pairs=a['paths'],extra_valid=len(novel),
            extra_pairs=len(extra),other_cycles=novel,other_stacks=extra))
    out('unmasked_scan',rows)
if __name__=='__main__':
    rr=load(D/'main_endpoints.json')+load(D/'controls_endpoints.json')
    assert len(rr)==190
    summarize(rr);promotions(rr);endpoints(rr);supplement(rr)
    print('All 190 endpoints tabulated.')
