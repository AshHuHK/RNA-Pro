"""Re-verify frozen inputs after scoring. Count all raw check fields and the composite independently."""
import launch59
from parents import *
from source59 import metadata
def split(q):
    y=[];f=[]
    for line in q.read_bytes().splitlines(keepends=True):
        if line.startswith((b'ATOM ',b'HETATM ')):
            cells=line.split(b' ')
            assert len(cells)==20
            f.append(cells[10:13]);cells[10:13]=[b'x',b'y',b'z']
            line=b' '.join(cells)
        y.append(line)
    return hashb(b''.join(y)),f
def validate():
    status={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        status['parents']=dict(zip([p.name for p in expected],pool.map(one,expected)))
    rec=load(D/'locked.json')
    for k,q,name in [('physics',A,'physics_frozen.sha256'),('package',PK,'SHA256SUMS'),('dev',A,'SHA256SUMS')]:
        status[k]=verify(q,rec[k]['sha'],name)
    status['registration']=verify(D,name='protocol.sha256')
    inv={r['slug']:r for r in load(D/'inventory.json')};seen={}
    for x in load(D/'fb_screen.json'):
        k=x['pdb']
        if k not in seen:seen[k]=public(k)[1:]
        assert seen[k]==(x['ordinal1'],x['source_sha'])
    manifest=read(D/'foldbench_w2_manifest.tsv')
    for i,x in enumerate(manifest,1):
        assert seen[x['id']]==(x['ordinal1'],x['source_sha'])
        check(BASE/x['reference'],x['ref_sha']);job=load(D/'foldbench_inputs.json')[i-1]
        assert job['name']=='fb%02d'%i
        assert [list(v.values())[0]['sequence'] for v in job['sequences']]==[x['seq'] if c=='rna' else x['protein'] for c in x['order'].split(',')]
    status.update(fb_screen=len(seen),fb_selected=len(manifest))
    a=load(D/'repeat.json');results=load(check(D/'blinded.json',a['sha']))
    assert len({(r['slug'],r['mode']) for r in results})==len(results)==a['exact']==268
    audit=[];final={(r['slug'],r['mode']):r for r in load(D/'final.json')}
    for r in results:
        s=r['slug'];m=r['mode'];v=inv[s];k=T/v['path'];stop()
        check(k/'SHA256SUMS',v['source_manifest']);check(k/'raw.npz',v['raw_sha']);check(k/'raw_conf.json',v['conf_sha'])
        root=D/'pred'/m
        u=check(D/'inputs'/(s+'.cif'),v['cif_sha'])
        other=check(root/u.name,r['output']);report=load(check(other.with_suffix('.json'),r['receipt']))
        assert report['input_sha256']==v['cif_sha'] and report['output_sha256']==r['output']
        assert report['status']==r['status'] and r['error'] is None
        c,w=split(u);d,x=split(other);assert c==d and len(w)==len(x)==v['n']
        assert metadata(other.read_bytes())[0]==v['meta']==r['meta']
        _,inp=metadata(u.read_bytes());_,out=metadata(other.read_bytes())
        nfix=0;nmoved=0;fixed_bytes=0
        for h,t,i,j in v['blocks']:
            if t in ('protein','ion'):
                assert eq(inp[i:j],out[i:j])
                nfix+=j-i;fixed_bytes+=sum(a==b for a,b in zip(w[i:j],x[i:j]))
            nmoved+=np.any(inp[i:j]!=out[i:j],axis=1).sum()
        values=final[s,m];after=report['after'];assert after['safe']==values['safe']
        pairs=[('full15','nb15'),('full20','nb20'),('tetra_fail','flipped'),('bond_bad','bond_bad'),('outside_narrow','narrow'),('break_link','link_break'),('short_link','link_short')]
        assert all(values[p]==after[q] for p,q in pairs)
        assert all(values['sugar'+str(i)]==after['sugar_failures']["C%d'"%i] for i in range(1,5))
        chem=['pb_pass','stereo_ok','pb_complete'] if 'pb_pass' in values else []
        assert all(values[v]==after['chem'][v] for v in chem)
        audit.append(dict(slug=s,mode=m,atoms=len(x),unchanged_except_xyz=c,xyz_changed=nmoved,fixed=nfix,fixed_text_equal=fixed_bytes,
                        raw_checks=len(pairs)+4+len(chem),safe_match=1))
    status['counts']={k:sum(int(r[k]) for r in audit) for k in ['atoms','xyz_changed','fixed','fixed_text_equal','raw_checks','safe_match']}
    assert status['counts']['raw_checks']==load(D/'validation_counts.json')['prediction_terms']
    for r in load(D/'strict.json'):
        p=D/'probe_strict/batch'/(r['slug']+'.cif');check(p,inv[r['slug']]['cif_sha'])
        assert load(p.with_suffix('.json'))['reasons']==['PROBE_REGRESSION']
    for r in read(D/'cli.tsv'):
        if r['cmd']=='batch':
            f=D/'cli/out'/(r['item']+'.cif');check(f,r['sha']);check(f.with_suffix('.json'),r['report'])
    out=D/'postcheck.json'
    print(status['counts'],status['fb_screen'],stamp())
    if out.exists():
        prior=load(out)
        for k in ('counts','fb_screen','fb_selected'):assert prior[k]==status[k]
        assert len(read(D/'byte_check.tsv'))==len(audit)
    else:
        table(D/'byte_check.tsv',audit);put(out,status)
if __name__=='__main__':validate()
