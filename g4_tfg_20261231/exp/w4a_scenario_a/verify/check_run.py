#!/usr/bin/env python3
"""CPU engineering verification for the 25 paired sets and two repeats.

Partial snapshots are printed only. A complete audit atomically publishes arms.tsv
and summary.json in verify/. Run before sealing the wave. Uses only the local
plan, frozen digest index, source manifests, entity inputs and outputs.
"""
from pathlib import Path
import os,sys
HERE = Path(__file__).resolve().parent
WAVE = HERE.parent
RESULTS = WAVE/'results'
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='', HOME=str(HERE), TMPDIR=str(HERE),
                  XDG_CACHE_HOME=str(HERE), OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
import argparse
import csv, hashlib, io, itertools, json, math, random, tempfile
import numpy as np

F = np.float32
SEED = 20261231
ARMS = {'C':'SetCoordOnly','T':'SetAssemblyV1','T_shuffle':'SetAssemblyV1'}
PLAN = '3822628b10f3f71fdf3172eebdbf7c07702230cadadb130d37db69ac63547cd5'
FROZEN = 'c9c3fe104b546041a307cbb546bcde6e1a1f37a049fd69535eb686dc0dc2ef57'
FILES = {'meta.json','step_stats.json','tail.json','forces.json','force.npy',
         'diagnostics.json','raw.npz','raw_ions.npz','raw_conf.json',
         'polished.npz','polished_ions.npz','polished_conf.json'}


def check(ok,why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    def finite(x):
        v=float(x)
        check(math.isfinite(v), f'nonfinite JSON {p.name}')
        return v
    return json.loads(p.read_bytes(),parse_constant=finite,parse_float=finite)


def checksum(folder, *, partial=False, source=False):
    path=folder/'SHA256SUMS'
    if not path.is_file() and partial:
        return None
    check(not path.is_symlink(),path)
    raw=path.read_bytes()
    rows=[r.split('  ',1) for r in raw.decode().splitlines()]
    if not raw.endswith(b'\n') or not all(len(r)==2 for r in rows) or (not source and len(rows)<len(FILES)):
        if partial:
            return None
        raise ValueError(f'incomplete manifest {path}')
    items={k:v for v,k in rows}
    check(len(items)==len(rows),f'duplicate manifest row {path}')
    if not source:
        check(set(items)==FILES=={p.name for p in folder.iterdir() if p.name!='SHA256SUMS'},
              f'file set differs {folder}')
    for k,h in items.items():
        check(Path(k).name==k and not (folder/k).is_symlink() and sha(folder/k)==h, folder/k)
    check(raw==path.read_bytes(),f'changed manifest {folder}')
    return hashlib.sha256(raw).hexdigest(),items


def plan():
    pin=WAVE/'unique_sets.json'
    lock=HERE/'frozen.json'
    check(sha(pin)==PLAN and sha(lock)==FROZEN,'frozen input digests')
    src,_=checksum(WAVE/'src',source=True)
    check(src=='0fbc6eb4dbf26f8c3451ac783039ca7e0e1b0b840c907c0f637c4d0c32fc82b1','frozen GPU code')
    plan,refs=read(pin),read(lock)
    rows={e['uid']:e for e in plan['entries']}
    check(len(rows)==len(plan['entries'])==25 and list(rows)==[f'u{i:02}' for i in range(1,26)],
          'UID sequence')
    check(len(refs)==12 and set(refs)=={e['id'] for e in rows.values()},'panel')
    seen=set()
    jobs={}
    for uid,e in rows.items():
        name,S=e['id'],e['S']
        check(e['seed']==SEED and e['entity']=='K2' and e['tape_sha']==refs[name]['tape_sha'],
              f'entry identity {uid}')
        check(len(S) in (8,12) and S==sorted(set(S)) and all(type(i) is int and i>=0 for i in S),uid)
        key=(name,tuple(S))
        check(key not in seen, f'duplicate {uid}')
        seen.add(key)
        folder=RESULTS/name/str(SEED)/uid
        for arm in ARMS:
            if arm!='T_shuffle' or uid in plan['sentinels']:
                jobs[folder/arm]=(e,arm)
    check(len(jobs)==52 and {(rows[u]['id'],len(rows[u]['S'])) for u in plan['sentinels']}
          =={('8K7W_A',8),('8U5R_A',12)},'sentinel selection')
    return src,jobs


def sequence(root,name,S):
    p=root/'K2_input.json'
    doc=read(p)
    seq=doc[0]['sequences'][0]['rnaSequence']['sequence']
    check(doc==[dict(name=name,sequences=[dict(rnaSequence=dict(sequence=seq,count=1)),
          dict(ion=dict(ion='K',count=2))])], f'entity input {name}')
    check(set(seq)<=set('AGCU') and all(i<len(seq) and seq[i]=='G' for i in S),f'G members {name}')
    return seq


def monomer(base,has_op3):
    # Independent canonical heavy-atom connectivity of standard ribonucleotides.
    chains=["OP1 P OP2","P O5' C5' C4' O4' C1' C2' C3' C4'","C2' O2'","C3' O3'"]
    if has_op3:
        chains.append('P OP3')
    if base in 'AG':
        chains+=["C1' N9 C8 N7 C5 C6 N1 C2 N3 C4 C5","C4 N9"]
        chains+=['C6 N6'] if base=='A' else ['C6 O6','C2 N2']
    else:
        chains+=["C1' N1 C2 N3 C4 C5 C6 N1","C2 O2","C4 N4" if base=='C' else "C4 O4"]
    for chain in chains:
        v=chain.split()
        yield from zip(v,v[1:])


def norm(d):
    return np.sqrt((d*d).sum(axis=-1,dtype=F))


def endpoint(folder,label,seq,m):
    with np.load(folder/(label+'.npz'),allow_pickle=False) as f:
        x=f['xyz']
        tok=f['token']
        names=f['atom_name']
        check(set(tok.tolist())==set(range(len(seq))) and len(set(f['chain_id']))==1
              and all(seq[i]==v for i,v in zip(tok,f['res_name'])),f'{label} RNA sequence')
    with np.load(folder/(label+'_ions.npz'),allow_pickle=False) as f:
        ions=f['xyz']
        check([str(e).upper() for e in f['element']]==['K','K'],f'{label} ion elements')
    check(x.shape==(1,len(tok),3) and ions.shape==(1,2,3) and len(tok)+2==m['atoms']
          and x.dtype==ions.dtype==F and np.isfinite(x).all() and np.isfinite(ions).all(),
          f'{label} coordinate arrays')
    x=x[0]
    at={(i,str(k)):p for p,(i,k) in enumerate(zip(tok,names))}
    bonds=[]; chiral=[]
    for i,b in enumerate(seq):
        for a,c in monomer(b,(i,'OP3') in at):
            bonds.append((at[i,a],at[i,c]))
        chiral.append([at[i,k] for k in ("C1'","O4'","C2'",'N9' if b in 'AG' else 'N1')])
    check(len(at)==len(x)==len(set(itertools.chain.from_iterable(bonds))), 'RNA heavy atom table')
    i,j=np.asarray(bonds).T
    d=norm(x[i]-x[j])
    q=x[chiral]
    v=q[:,1:]-q[:,:1]
    sign=(np.cross(v[:,0],v[:,1])*v[:,2]).sum(axis=-1,dtype=F)
    i,j=np.array([(at[k,"O3'"],at[k+1,'P']) for k in range(len(seq)-1)]).T
    links=norm(x[i]-x[j])
    valid=np.triu(tok[:,None]!=tok[None,:],1)
    valid[i,j]=valid[j,i]=False
    i,j=np.nonzero(valid)
    nonbond=norm(x[i]-x[j])
    ion=np.concatenate((norm(x-ions[0,0]),norm(x-ions[0,1]),norm(ions[0,0:1]-ions[0,1])))
    out=dict(clash_lt15=int((nonbond<1.5).sum()),clash_lt20=int((nonbond<2.).sum()),
             ccd_bond_outliers=int(((d<1.)|(d>2.)).sum()),c1_chirality_nonpos=int((sign<=0).sum()),
             o3p_missing=0,o3p_lt13=int((links<1.3).sum()),o3p_gt2=int((links>2.).sum()))
    out['safety_ok']=not any(out.values())
    for key,threshold in [('clash_lt15',1.5),('clash_lt20',2.)]:
        out['ion_'+key]=int((ion<threshold).sum())
        out['all_'+key]=out['ion_'+key]+out[key]
    out.update(all_safety_ok=out['safety_ok'] and not out['ion_clash_lt20'],ccd_bonds=len(d),
               o3p_out_152_170=int(((links<1.52)|(links>1.70)).sum()))
    for key,value in out.items():
        check(m[label][key]==value,f'{label} {key}: logged {m[label][key]}, measured {value}')
    for key,value in [('ccd_min',d.min()),('ccd_max',d.max())]:
        check(abs(m[label][key]-float(value))<2e-6,f'{label} {key}')
    return out


def matching(log,n,prev=None,endpoint=False):
    # Membership and local assignment consistency, independent of any crystal.
    coord,hog=log['coord'],log['hog']
    for term,count in [('coord',2 if n==8 else 34650),('hog',(35 if n==8 else 5775)*6**(n//4))]:
        sub=log[term]
        check(sub['candidates']==count and 0<=sub['best_idx']<count and sub['loss']>=0
              and 1<=sub['ties']<=count and sub['gap']>=0
              and ((sub['ties']>1)==(sub['gap']==0)),f'{term} minimum')
        if not endpoint:
            expected=None if prev is None else sub['best_idx']!=prev[term]['best_idx']
            check(sub['changed'] is expected,f'{term} switch')
    rings=hog['rings']
    check(len(rings)==n//4 and sorted(itertools.chain.from_iterable(rings))==list(range(n))
          and all(len(row)==4 and min(row)==row[0] for row in rings),'directed coverage')
    check(hog['edges']==[[i,j] for r in rings for i,j in zip(r,r[1:]+r[:1])],'directed edge order')
    groups=coord['groups']
    if n==8:
        check(not groups and coord['ion']==coord['best_idx'] and coord['indices']==[list(range(8))]
              and log['groups_matched'] is None and log['best_intersection'] is None,'8G assignment')
    else:
        check(len(groups)==3 and sorted(itertools.chain.from_iterable(groups))==list(range(12))
              and all(len(g)==4 for g in groups)
              and coord['indices']==[sorted(groups[0]+g) for g in groups[1:]],'12G assignment')
        sets=[set(r) for r in rings]
        best=max(sum(len(set(g)&s) for g,s in zip(groups,p)) for p in itertools.permutations(sets))
        check(log['best_intersection']==best and log['groups_matched']==sum(set(g) in sets for g in groups),
              '12G overlap')
    for d,k,hi in [(hog,2*n,3.3),(coord,8 if n==8 else 16,3.2)]:
        dist=np.asarray(d['contacts'],dtype=F)
        check(dist.size==d['total']==k and (dist>=0).all()
              and d['in_window']==int(((dist>=F(2.5))&(dist<=F(hi))).sum()),'contact log')
    check(coord['kk']>=0 and sum(coord['by_ion'])==coord['in_window'],'ion contacts')


def envelope(t):
    if t>60:
        return .75+.25*math.cos(math.pi*math.log(t/60)/math.log(140/60))
    if t<6:
        return .75-.25*math.cos(math.pi*math.log(t/1.2)/math.log(6/1.2))
    return 1.


def trace(folder,m,arm):
    n=len(m['S_input'])
    stats,forces,tail=[read(folder/k) for k in ('step_stats.json','forces.json','tail.json')]
    check(m['updates']==200 and len(stats)==len(forces)==m['vjps']==66 and
          len(tail)==m['tail_slots']==40,'step count')
    check([s['i'] for s in stats]==list(range(94,160)) and [s['i'] for s in tail]==list(range(160,200)),
          'step order')
    times=[s['t'] for s in stats]
    check(all(a>b for a,b in zip(times,times[1:])) and 140>=times[0] and times[-1]>=1.2
          and times[30]>=25>times[31], 'window boundary')
    arr=np.load(folder/'force.npy',allow_pickle=False)
    check(arr.shape==(66,1,m['atoms'],3) and arr.dtype==F and np.isfinite(arr).all(), 'force array')
    nonzero=np.any(arr!=0,axis=(1,2,3))
    check(float(np.max(np.abs(arr)))==m['max_force_grad_dx'][0], 'force maximum')
    check(all(x>0 for x in m['max_force_grad_dx']), 'inactive trajectory')
    for j,(s,f) in enumerate(zip(stats,forces)):
        t=s['t']
        active=arm!='C' and t<25
        check(f['arm']==m['arm'] and f['t']==t and s['pass2'] is False and
              f['hog_active'] is active and s['eff_amp']==.12,'arm/window')
        weights={'set_coord':1.}
        if arm!='C':
            weights['set_hog']=float(active)
        check(f['weights']==weights and set(f['terms'])=={k for k,v in weights.items() if v==1.},
              f'channels at {s["i"]}')
        matching(f,n,forces[j-1] if j else None)
        for term,record in f['terms'].items():
            check(record['raw_rms'][0]>=0 and record['info']['loss']==f[term[4:]]['loss'],'term report')
        env=envelope(t)
        req=.12*env*t
        g,actual=s['vjp_rms'],s['actual_rms']
        check(math.isclose(env,s['env'],rel_tol=1e-12) and math.isclose(req,s['requested_rms'],rel_tol=1e-12)
              and 0<=g<=m['max_force_grad_dx'][1]+1e-6 and 0<=actual<=req*min(1.,g/.01)*1.000005+1e-9
              and (g==0)==(actual==0) and (nonzero[j] or g==0),'gain')
    for r in tail:
        bt=r['backtracks']
        check(len(bt)==r['microsteps']==4 and r['rollbacks']==sum(bt) and all(0<=k<=5 for k in bt)
              and r['rejected']==bt.count(5) and r['bad_end']>=0
              and 0<=r['max_atom_move']<=.025*sum(.5**v for v in bt if v<5)+1e-4,'tail log')
    diag=read(folder/'diagnostics.json')
    result=dict(vjps=66,hog_active=sum(f['hog_active'] for f in forces),tail_slots=40,
                force_nonzero=int(nonzero.sum()),zero_force_steps=[94+j for j in np.flatnonzero(~nonzero).tolist()],
                zero_vjp_steps=sum(s['vjp_rms']==0 for s in stats),
                max_force=m['max_force_grad_dx'][0],max_grad=m['max_force_grad_dx'][1],
                max_dx=m['max_force_grad_dx'][2],rollbacks=sum(r['rollbacks'] for r in tail),
                rejected=sum(r['rejected'] for r in tail),bad_tail_slots=sum(r['bad_end']>0 for r in tail))
    for label in ('raw','polished'):
        matching(diag[label],n,endpoint=True)
    for key in ['coord','hog']:
        result[key+'_switches']=sum(f[key]['changed'] is True for f in forces)
        result[key+'_tie_steps']=sum(f[key]['ties']>1 for f in forces)
    check(tail[-1]['bad_end']==sum(m['polished'][k] for k in
          ('o3p_gt2','o3p_lt13','ccd_bond_outliers','c1_chirality_nonpos')), 'last microstep and endpoint')
    return result,times


def arm_row(folder,entry,arm,src,manifest):
    uid,name,S=entry['uid'],entry['id'],entry['S']
    order=S.copy()
    if arm=='T_shuffle':
        random.Random(SEED).shuffle(order)
        check(order!=S,'permutation must change the order')
    seq=sequence(folder.parent.parent,name,S)
    m=read(folder/'meta.json')
    identity=dict(name=name,entity='K2',seed=SEED,uid=uid,arm=ARMS[arm],S_input=order,
                  seq_sha=hashlib.sha256(seq.encode()).hexdigest(),src_sha=src,
                  tape_sha=entry['tape_sha'],unique_sha=PLAN,budget=.12,eff_amp=.12)
    for k,v in identity.items():
        check(m[k]==v,f'metadata {k}')
    h,files=manifest
    row=dict(uid=uid,name=name,arm=arm,seed=SEED,entity='K2',set_size=len(S),S=S,S_input=order,
             nt=len(seq),rna_heavy=m['atoms']-2,ions=2,seq_sha=m['seq_sha'],tape_sha=m['tape_sha'],
             manifest_sha=h,force_sha=files['force.npy'],elapsed_s=m['elapsed_s'])
    for label in ('raw','polished'):
        values=endpoint(folder,label,seq,m)
        row.update({label+'_'+k:v for k,v in values.items()})
    metrics,times=trace(folder,m,arm)
    row.update(metrics)
    return row,times


def prefix(c,t):
    a,b=(np.load(p/'force.npy',allow_pickle=False)[:31] for p in (c,t))
    check(a.shape==b.shape and a.tobytes()==b.tobytes(),f'{t.parent} early force differs')
    cs,ts=(read(p/'step_stats.json')[:31] for p in (c,t))
    check(cs==ts,f'{t.parent} early VJP trace differs')
    return hashlib.sha256(a.tobytes()).hexdigest()


def permutation(a,b):
    # Every scalar is checked except elapsed times and deliberately permuted S_input.
    for k in FILES-{'meta.json','forces.json'}:
        check(sha(a/k)==sha(b/k),f'{b} changed {k}')
    ma,mb=(read(p/'meta.json') for p in (a,b))
    omit={'features_s','trunk_s','elapsed_s','S_input'}
    check({k:v for k,v in ma.items() if k not in omit}=={k:v for k,v in mb.items() if k not in omit},
          f'{b} changed metadata')
    fa,fb=(read(p/'forces.json') for p in (a,b))
    different=0
    for i,(f,g) in enumerate(zip(fa,fb),94):
        different+=int(f.pop('force_s',None)!=g.pop('force_s',None))
        check(f==g,f'{b} changed force log step {i}')
    return dict(numeric_force_logs_exact=66,force_s_differences=different,
                file_sha_exact=sorted(FILES-{'meta.json','forces.json'}),
                force_max_diff=0.,coordinate_max_diff=0.)


def aggregates(rows):
    keys=('vjps','hog_active','force_nonzero','zero_vjp_steps','rollbacks','rejected',
          'bad_tail_slots','tail_slots','rna_heavy','ions')
    out={k:sum(r[k] for r in rows) for k in keys}
    out.update(arms=len(rows),all_force_steps_nonzero=bool(rows) and out['force_nonzero']==out['vjps'])
    for side in ('raw','polished'):
        out[side]={k[len(side)+1:]:sum(r[k] for r in rows)
                   for k in (rows[0] if rows else {}) if k.startswith(side+'_')}
    return out


def publish(filename,content):
    out=HERE/filename
    if out.exists() and out.read_bytes()==content:
        return
    check(not (WAVE/'SHA256SUMS').exists() and not (HERE/'SHA256SUMS').exists(),
          'refusing to change sealed output')
    with tempfile.NamedTemporaryFile(dir=HERE,delete=False) as f:
        f.write(content)
    os.chmod(f.name,0o644)
    os.replace(f.name,out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--partial',action='store_true',help='inspect completed arms only, no writes')
    mode.add_argument('--strict',action='store_true',help='require full roster and write reports (default)')
    args=parser.parse_args()
    src,jobs=plan()
    extras={p.parent for p in RESULTS.glob('*/*/*/*/SHA256SUMS')}-jobs.keys()
    check(not extras,f'unplanned result folders {extras}')
    complete={}; rows=[]; schedule=None; missing=[]
    for folder,(entry,arm) in jobs.items():
        manifest=checksum(folder,partial=args.partial)
        if manifest is None:
            missing.append(entry['uid']+'/'+arm)
            continue
        try:
            row,times=arm_row(folder,entry,arm,src,manifest)
        except Exception as exc:
            raise RuntimeError(f'{folder}: {exc}') from exc
        if schedule is None:
            schedule=times
        check(times==schedule,'noise levels varied across runs')
        rows.append(row)
        complete[entry['uid'],arm]=folder,row
    shuffles={}; prefixes={}
    for (uid,arm),(folder,row) in complete.items():
        if arm!='T':
            continue
        if (uid,'C') in complete:
            c,control=complete[uid,'C']
            prefixes[uid]=prefix(c,folder)
            row['prefix_sha']=control['prefix_sha']=prefixes[uid]
        if (uid,'T_shuffle') in complete:
            b,repeat=complete[uid,'T_shuffle']
            shuffles[uid]=permutation(folder,b)
            row['shuffle_exact']=repeat['shuffle_exact']=True
    primary=[r for r in rows if r['arm']!='T_shuffle']
    repeats=[r for r in rows if r['arm']=='T_shuffle']
    report=dict(checked=len(rows),missing=missing,src_sha=src,unique_sha=PLAN,frozen_sha=FROZEN,
                primary=aggregates(primary),repeats=aggregates(repeats),
                by_arm={k:aggregates([r for r in primary if r['arm']==k]) for k in ['C','T']},
                matched_prefixes=len(prefixes),prefix_steps=31,permutations=shuffles,
                zero_force_steps={r['uid']+'/'+r['arm']:r['zero_force_steps'] for r in rows if r['zero_force_steps']},
                unsafe_polished=[r['uid']+'/'+r['arm'] for r in rows if not r['polished_all_safety_ok']])
    if not args.partial:
        check(len(primary)==50 and len(repeats)==len(shuffles)==2 and len(prefixes)==25,'matrix incomplete')
        check(report['primary']['vjps']==3300 and report['primary']['hog_active']==875,'guided totals')
        f=io.StringIO()
        keys=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(f,keys,delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v,separators=(',',':')) if isinstance(v,list) else v for k,v in r.items()})
        table=f.getvalue().encode()
        report['arms_sha']=hashlib.sha256(table).hexdigest()
        publish('arms.tsv',table)
        publish('summary.json',(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())
    print(json.dumps(report,allow_nan=False,sort_keys=True))


if __name__=='__main__':
    main()
