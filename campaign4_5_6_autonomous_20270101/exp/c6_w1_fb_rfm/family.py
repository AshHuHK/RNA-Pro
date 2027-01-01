from inventory import *
import edlib,re
def decode(u):
    stop();k=u['id'];b=gemmi.cif.read_file(str(check(MM/(k+'.cif'),u['sha_cif']))).sole_block()
    assert k==b.name.upper() and [dt for n,dt in rows(b,'pdbx_audit_revision_history','ordinal revision_date') if n=='1']==[u['ordinal1']]
    assert u['ordinal1']<'2021-09-30'
    names=rows(b,'struct','title')+rows(b,'entity','pdbx_description')+rows(b,'citation','title')+rows(b,'struct_keywords','text')
    return dict(u,desc=' '.join(' '.join(s[0].split()) for s in names))
def km(s):return {s[i:i+20] for i in range(len(s)-19)}
def search(r):
    q=r['pdb'];x=polymer(public(q)[0]);seq=x[dict(rows(public(q)[0],'struct_asym','id entity_id'))['A']][1];w=km(seq)
    rx={'tRNAPyl':r't.?rna|transfer rna|pyrrolys|anticodon','RhoBAST':r'rho.?bast|tetramethylrhod|rhodamine|SRB.?2','preQ1':r'pre.?q|queuosine|deazaguan','mascRNA':r'masc.?rna|malat1|t.?rna|transfer rna','DUF3268':r'3268|k.?junction|kink.?turn|k.?turn','NAD-II':r'\bNAD|nicotinamide|\bNMN|nad.?riboswitch','THF-II':r'tetrahydrofol|\bTHF|folate','folE':r'fol[eE]|GTP cyclohydrol|[78].?amino.?guanine','NRAS':r'quadruplex|G.?quartet|G4 RNA|N.?RAS','raiA':r'rai.?a\b|ribosome.associated inhibitor','FRET_tile':r'broc+ol|spinach|pepper|FRET tile'}.get(r['family'],r'quadruplex|G.?quartet|G4 RNA')
    out=[];n=0
    for split in ('train','dev'):
        ids=[u for u in lib if u['split']==split]
        exact=set();w20=set();ttl=set();gl=set();lo=set();ng=0.;nl=0.;gmax='';lmax=''
        for u in ids:
            k=u['id']
            if re.search(rx,u['desc'],re.I):ttl.add(k)
            for chain in u['seq']:
                chain=chain.upper().replace('T','U')
                if seq==chain:exact.add(k)
                if w&km(chain):w20.add(k)
                a,b=sorted([seq,chain],key=len)
                dg=edlib.align(a,b,mode='NW')['editDistance']
                sim=1-dg/len(b)
                if sim>ng:ng,gmax=sim,k
                if 5*dg<=len(b):gl.add(k)
                if len(a)>=20:
                    dl=edlib.align(a,b,mode='HW')['editDistance']
                    sim=1-dl/len(a)
                    if sim>nl:nl,lmax=sim,k
                    if 5*dl<=len(a):lo.add(k)
        group=ttl|gl|lo|w20|exact;f=set()
        while True:
            f.update(*(set(u['fams']) for u in ids if u['id'] in group))
            new={u['id'] for u in ids if f.intersection(u['fams'])}
            if new==group:break
            group|=new
        n+=len(group)
        out.append(dict(pdb=q,split=split,scope=r['scope'],family=r['family'],n=len(ids),mer20=sorted(w20),exact=sorted(exact),global80=sorted(gl),local80=sorted(lo),title=sorted(ttl),n_family=len(group),family_ids=sorted(f),expansion=sorted(group),maxglobal=round(ng,5),global_id=gmax,maxlocal=round(nl,5),local_id=lmax))
    return out,'excluded' if not r['name'] else 'overlap' if n else 'standardized' if r['scope']!='standard' else 'proxy_primary'
if __name__=='__main__':
    pinned=E/'lig_w1_rfm_pure21/prep'
    h,=[t.split('  ')[0] for t in (pinned/'SHA256SUMS').read_text().splitlines() if t.endswith('  ids.jsonl')]
    ids=list(map(json.loads,check(pinned/'ids.jsonl',h).read_text().splitlines()))
    assert collections.Counter(q['split'] for q in ids)=={'train':681,'dev':31} and len(set(q['id'] for q in ids))==712
    with ProcessPoolExecutor(4) as pool:lib=list(pool.map(decode,ids,chunksize=6))
    tab('family_lexicon.tsv',[{k:u[k] for k in ('id','split','fams','ordinal1','desc')} for u in lib])
    details=[];strata=[]
    for r in load(root/'inventory.json'):
        rr,tier=search(r);details.extend(rr)
        w=dict(id=r['pdb'],name=r['name'],scope=r['scope'],family=r['family'],train20=len(rr[0]['mer20']),trainFam=rr[0]['n_family'],dev20=len(rr[1]['mer20']),devFam=rr[1]['n_family'],tier=tier)
        print(*w.values(),rr[0]['title'][:8]);strata.append(w)
    tab('family.tsv',details);tab('strata.tsv',strata)
