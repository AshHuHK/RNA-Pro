"""Independent coordinates-only scoring. Never import hpolish_rna, its force field or its safety gate here."""
from source59 import *
B3=U/'b03_panel_audit'
check(B3/'geom.py','d6df02c944cbcc0c78424e4797edea5bab714df93aa31870565809d73e2dc9c5')
sys.path[:0]=[str(B55),str(B3)]
import geom
import rep_measure as prior
import xphys as xray
assert 'hpolish_rna' not in sys.modules and prior.L is xray.L
sc=prior.sc;ev=prior.ev;L=prior.L;ev.O=D/'measure_c4';ev.write=put
G={r['id']:r for r in read(check(B3/'Post21.tsv','2d4058761ef80db41a2c83bae05e9f7a2ddcc22238df9bdc2ec26ba50f5bb110'))}
EXT={r['id']:json.loads(r['Q']) for r in read(check(B3/'extended_reference.tsv','bb8991adf05884415021988b58068a5dae73291ed45b20b59f8a3384764229d5')) if r['id'] in G}
def assay_rna(r,z,n):
    s=r['seq'];k=r['target'];pn=r['panel']
    assert len(s)>1 and n==sum(z['token']<len(s))
    x={(int(i)+1,str(a)):b for i,a,b in zip(z['token'][:n],z['atom_name'][:n],z['xyz'][0,:n])}
    assert len(x)==n
    ions=z['xyz'][0,n:]
    assert len(ions)==2*(r['arm']=='K2') and all(c=='K' for c in z['element'][n:])
    g,detail=sc.ion_physical(x,L.pts([]),ions,s,'')
    g['safe']=g['geometry_full']
    y={(i-1,a):v.astype(float) for (i,a),v in x.items()}
    g.update(L.assess_probe(y,s),probe_ok=True)
    cyc=geom.cycles(y,[i for i,a in enumerate(s) if a=='G'])
    val=[q for q in cyc if geom.rings(y,[q])['valid']]
    g.update(cycles=len(cyc),unmasked_rings=len(val),false_paths=sum(not set(a)&set(b) and geom.stack(y,a,b)['ok'] for a,b in itertools.combinations(val,2)))
    if pn=='G4':
        g['false_paths']=None
        assert r['day']==G[k]['ordinal1']==allowed(k[:4]) and hashb(s.encode())==G[k]['sha256']
        f=B3/'reference'/(k+'.npz')
        pin=next(line.split()[0] for line in (B3/'SHA256SUMS').read_text().splitlines() if line.split()[1].removeprefix('./')=='reference/'+f.name)
        ref=geom.atoms(npz(check(f,pin)))
        pri=json.loads(G[k]['rings0'])
        for prefix,rings in [('',pri),('ext_',EXT.get(k,pri))]:
            metrics=geom.rings(y,rings)
            g.update({prefix+k:v for k,v in metrics.items() if k in ('hits','n_edge','valid','n_ring','path_ok')})
            g[prefix+'safe_path']=bool(metrics['path_ok'] and g['safe'])
            g[prefix+'safe_rings']=int(metrics['valid']) if g['safe'] else 0
            g[prefix+'safe_hits']=int(metrics['hits']) if g['safe'] else 0
        common=sorted(set(ref)&set(y));c1=[t for t in common if t[1]=="C1'"]
        assert len(c1)==int(G[k]['c1'])
        g.update(c1=geom.rms(y,ref,c1),**geom.lddt(y,ref,common))
        g['core_c1']=geom.rms(y,ref,[(i,"C1'") for q in pri for i in q if (i,"C1'") in ref])
        g['family']=G[k]['family']
        g['safe_path']=bool(g['path_ok'] and g['safe'])
        # Force-history counterchecks, always kept separate from prediction.
        rev=[q[:1]+q[:0:-1] for q in pri];swap=[q[:] for q in pri]
        swap[0][0],swap[1][1]=swap[1][1],swap[0][0]
        for lab,ds in [('Jrev',rev),('Jswap',swap)]:
            tmp=geom.rings(y,ds);g[lab+'_path']=bool(tmp['path_ok']);g[lab+'_hits']=int(tmp['hits'])
    return g,detail
def measure(job):
    r,mode=job;stop();k=r['target'];p=T/r['path'];slug=r['slug']
    check(p/'raw.npz',r['raw_sha'])
    if 'ion_sha' in r:check(p/'raw_ions.npz',r['ion_sha'])
    z,n=together(p)
    q=D/'metrics'/slug/(mode+'.json')
    receipt=None
    if mode=='oldV2':
        assert r['panel'] in ('G4','PostGuard','PreRegression')
        z,n=together(p,'polished');h=hashb(z['xyz'].tobytes())
    else:
        src=check(D/'inputs'/(slug+'.cif'),r['cif_sha'])
        f=D/'pred'/mode/(slug+'.cif') if mode!='raw' else src
        h=sha(f)
        if mode!='raw':
            receipt=load(f.with_suffix('.json'));assert receipt['output_sha256']==h and receipt['input_sha256']==r['cif_sha']
            assert receipt['mode']==mode and receipt['device']=='cpu' and not receipt.get('error'),(slug,receipt.get('error'))
            if receipt['status']!='accepted':assert h==r['cif_sha']
        mh,xyz=metadata(f.read_bytes());assert mh==r['meta'] and xyz.shape==z['xyz'][0].shape
        if mode=='raw':assert eq(xyz,z['xyz'][0])
        for chain,tag,i,j in r['blocks']:
            delta=xyz[i:j].astype(float)-z['xyz'][0,i:j].astype(float)
            high=np.linalg.norm(delta,axis=1).max()
            if tag in ('protein','ion'):assert eq(xyz[i:j],z['xyz'][0,i:j])
            elif tag=='rna':assert high<1.48002,(slug,tag,high)
            elif tag=='ligand':
                assert high<.22002 and np.linalg.norm(delta-delta.mean(0),axis=1).max()<.00002,(slug,tag,high)
            else:raise AssertionError(tag)
        z['xyz']=xyz[None]
    if q.exists():
        cached=load(q);assert cached['pose']==h and cached['slug']==slug
        return cached
    panel=r['panel'];detail=None
    if panel in ('X4','T1'):
        row=xray.Z[k];blocks=xray.layout(z,row);x,u=xray.read_model(z,row,blocks)
        data=xray.assess(k,x,u)
        g,detail=xray.safety(row,x,u,z,blocks);data.update(g,valid=g['safe'] and data['geo2'],valid4=g['safe'] and data['geo4'])
    elif panel in ('C4','D2'):
        # Route the coordinates back through the byte-frozen Campaign 2 CPU evaluator.
        fn=D/'repacked'/slug/(mode+'.npz')
        if not fn.exists():
            writable(fn)
            with fn.open('xb') as fp:np.savez(fp,**z)
        assert eq(npz(fn)['xyz'],z['xyz']);sig=sha(fn)
        if panel=='C4':
            ev.metrics((fn,sig,k))
            data=load(ev.O/(sig+'.json'))['m']
        else:
            a=dict(target=k,arm=r['arm'],seed=r['seed'],raw_sha=sig)
            result=prior.ion_measure((a,fn))
            data={key:v for key,v in result.items() if key not in a};data['probe_ok']=True
    else:data,detail=assay_rna(r,z,n)
    assert data['probe_ok']
    if 'pb_pass' in data:assert data['pb_complete']
    data['safe_narrow']=data['safe'] and data['outside_narrow']==0
    if receipt:
        gate=receipt['after']
        for key,t in [('safe','safe'),('full15','nb15'),('full20','nb20'),('tetra_fail','flipped'),('bond_bad','bond_bad'),('outside_narrow','narrow'),('break_link','link_break'),('short_link','link_short')]:
            assert data[key]==gate[t],(slug,mode,key,data[key],gate[t])
        if 'pb_pass' in data:
            for key in ['pb_pass','stereo_ok','pb_complete']:assert data[key]==gate['chem'][key],(slug,mode,key)
        for i in range(1,5):assert data['sugar'+str(i)]==gate['sugar_failures']["C%d'"%i]
    out={key:r[key] for key in ['slug','panel','base','target','day','seed','rank','arm']}
    out.update(mode=mode,pose=h,status=receipt['status'] if receipt else mode,reasons=receipt['reasons'] if receipt else [],**data)
    if detail is not None:put(D/'details'/slug/(mode+'.json'),detail)
    put(q,out);return out
def run(stage):
    inventory=load(D/'inventory.json');old=['G4','PostGuard','PreRegression']
    if stage=='baseline':jobs=[(r,m) for r in inventory for m in (['raw','oldV2'] if r['panel'] in old else ['raw'])]
    else:
        assert stage=='final' and len(load(D/'blinded.json'))==268
        jobs=[(r,m) for r in inventory for m in ['v31','v4_allh']]
    with ProcessPoolExecutor(max_workers=4) as workers:
        vals=[]
        for i,row in enumerate(workers.map(measure,jobs),1):
            vals.append(row)
            if not i%20:print(stage,i,stamp(),flush=True)
    print(stage,len(jobs),stamp());put(D/(stage+'.json'),vals);table(D/(stage+'.tsv'),vals)
if __name__=='__main__':run(sys.argv[1])
