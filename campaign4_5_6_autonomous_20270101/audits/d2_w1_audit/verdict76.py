"""Recalculate secondary tables, including finite family sign tests, from independently measured fields."""
import metrics76 as met
from metrics76 import *
def verify(summary):
    checks=defaultdict(int);errors=defaultdict(list);counts=Counter()
    def run(file,r,vals):
        counts[file]+=1
        for key,val in vals.items():
            truth=r[key];checks[file]+=1
            if isinstance(val,str):ok=truth==val
            elif file.startswith('rank/'):ok=truth==format(float(val),'.12g')
            else:ok=float(truth)==val
            if not ok:errors[file].append([counts[file],key,str(val),truth])
    fields=['full']+core+other+['infer_type','infer_geo','J_ortho_stack']
    for_layer=defaultdict(list)
    for l,k in cases():
        sc,p=inp(l,k)
        for v in ('clean','all','clean_noI','clean_contact'):
            h,c=partition(p,sc,v)
            rec={arm[2:]:rank(h,sc['E0_'+arm[2:] if v=='clean_noI' else arm]) if c['eligible'] else Fraction(1,2)
                for arm in sc if arm.startswith('E_')}
            for_layer[l,roster[k]['split'],v].append((roster[k]['block'],rec,c['eligible']))
    def fix(vals):
        # Closed form maximum of smaller ranks' multiplicity-weighted p-values.
        ordered=sorted(vals,key=lambda key:vals[key]);z={}
        for i,key in enumerate(ordered):z[key]=min(Fraction(1),max(vals[ordered[j]]*(len(vals)-j) for j in range(i+1)))
        return z
    expected={};tests={}
    for key,rr in for_layer.items():
        lay,s,v=key
        families=sorted({g for g,r,e in rr})
        n=len(families)
        votes={a:[mean(r[a] for g,r,e in rr if g==b) for b in families] for a in rr[0][1]}
        hit={a:sum(x>=Fraction(13,20) for x in y) for a,y in votes.items()}
        med={a:median(y) for a,y in votes.items()};leaves=[]
        for i,g in enumerate(families):
            kept={a:median(y[:i]+y[i+1:]) for a,y in votes.items()}
            delta={a:kept['full']-kept[a] for a in fields[1:]}
            leaves.append(delta)
            expected['rank/leaveout.tsv',key,g]=dict(remaining_units=n-1,full_median=kept['full'],**delta)
        gate=lay=='main' and v=='clean'
        need=(3*n+3)//4
        mini=dict(n_units=n,covered_targets=sum(e for g,r,e in rr),n_targets=len(rr),full_votes=hit['full'],required=need if gate else '',full_median=med['full'])
        for a in fields:
            diff=[x-y for x,y in zip(votes['full'],votes[a])]
            w=sum(x>0 for x in diff);f=sum(x<0 for x in diff)
            p=Fraction(sum(math.comb(w+f,j) for j in range(w,w+f+1)),2**(w+f))
            formal=gate and a in core+other
            expected['rank/effects.tsv',key,a]=dict(n=n,votes=hit[a],median=med[a],full_minus_arm=med['full']-med[a],
                  mean_block_delta=mean(diff),min_leaveout_delta=min(y[a] for y in leaves) if a!='full' else '',
                  wins=w,losses=f,ties=n-w-f,p_one_sided=p if formal else '')
            if formal:tests[s,a]=p
        for a in ['full','geo','type','dist']:
            ar=[a+'_'+str(i) for i in (7501,7502,7503)]
            worst=min(ar,key=lambda q:(med[q],hit[q],q))
            expected['rank/seeds.tsv',key,a]=dict(ensemble_median=med[a],ensemble_votes=hit[a],worst_by_median=worst,
              worst_median=med[worst],fewest_votes=min(hit[q] for q in ar),
              **{'median_'+q[-4:]:med[q] for q in ar},**{'votes_'+q[-4:]:hit[q] for q in ar})
        for arms in [core,core+other]:
            suffix=str(len(arms));minimum=med['full']-max(med[a] for a in arms);leave=min(x[a] for a in arms for x in leaves)>0
            mini.update({'min_gap'+suffix:minimum,'leaveout_positive'+suffix:int(leave),
                 'rank_gate'+suffix:int(hit['full']>=need and minimum>=Fraction(1,20) and (s!='dev' or leave)) if gate else ''})
        expected['rank/summary.tsv',key,'']=mini
    for arms in [core,core+other]:
        both=fix({k:v for k,v in tests.items() if k[1] in arms})
        for s in ['dev','w0']:
            split=fix({k:tests[k] for k in both if k[0]==s})
            for k in split:
                vals=expected['rank/effects.tsv',('main',s,'clean'),k[1]]
                vals['holm_split'+str(len(arms))]=split[k];vals['holm_both'+str(len(arms))]=both[k]
    for file in ('rank/effects.tsv','rank/seeds.tsv','rank/summary.tsv','rank/leaveout.tsv'):
        for r in read(A/file):
            key=(r['layer'],r['split'],r['view'])
            vals=expected.pop((file,key,r.get('arm',r.get('omitted_block',''))))
            run(file,r,vals)
    assert not expected
    for r in read(A/'direction_gate.tsv'):
        l,s,m=r['layer'],r['split'],r['mask']
        def select(rows):return [v for v in rows if (v['layer'],v['split'],v['mask'])==(l,s,m)]
        rates={z['arm']:z for z in select(summary['step_summary'])}
        def val(a):return rates[a]['macro']
        strong=max(core+other+['J_ortho_stack','Reverse','Random'],key=val)
        f=rates['full'];margin=val('full')-val(strong)
        totals=select(summary['increments']);joint=sum(t['all_active'] for t in totals)
        run('direction_gate.tsv',r,dict(passed=f['pass_groups'],groups=f['groups'],macro=val('full'),worst_seed=min(val(f'full_{i}') for i in (7501,7502,7503)),
             rep=val('RepulsionOnly'),hand=val('TrueForce'),strongest=strong,max_control=val(strong),min_delta_pp=100*margin,
             min_primary_pp=100*(val('full')-max(val(a) for a in core)),jointly_identifiable=joint,n=f['n'],
             local_pass=int(l=='main' and margin>=.05 and f['pass_groups']*4>=f['groups']*3 and joint==f['n']>0)))
        extra=next(g for g in read(A/'additional.tsv') if (g['layer'],g['split'],g['mask'])==(l,s[0],m))
        mx=[]
        for z in totals:
            score,p=inp(l,z['name'])
            keep=score['moved_mask']&((~score['hard']) if m=='clean' else True)
            mx.append(float(score['step_full'][keep].max()))
        run('additional.tsv',extra,dict(n=f['n'],max_step=max(mx),neural_3=sum(t['all_models'] for t in totals),
            primary_active_4=sum(t['models_hand'] for t in totals),extended_active_7=sum(t['primary_active'] for t in totals),
            all_active_8=joint,**{a:rates[a]['identified'] for a in active}))
    return [dict(file=f,n=counts[f],fields=checks[f],ndiff=len(errors[f]),sample=errors[f][:3]) for f in checks]
if __name__=='__main__':
    a=verify(met.calc());print(a)
    assert not any(z['ndiff'] for z in a)
    table(D/'gate_audit.tsv',a)
