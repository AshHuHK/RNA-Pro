"""Extract only allowed row slices and bind them to public mmCIF before any label generation."""
import csv,hashlib,json,mmap,os,re,sys,collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import gemmi
W=Path(__file__).resolve().parents[1];R=W.parents[2];B=W.parents[1]/'audits/lig_w0_triage'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and __debug__ and not (W/'SHA256SUMS').exists()
Q=B/'pure_candidates.tsv'
TREE=R/'work_rfm_lw_ssadapter_20261221/wave15_overnight_omni_20261222/data'
ROOT=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')
def sha(x):return hashlib.sha256(x).hexdigest()
def table(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def dump(q):return json.dumps(q,sort_keys=True,allow_nan=False,separators=(',',':'))
def read(b,t,cols):
    for row in b.find('_'+t+'.',cols.split()):yield tuple(gemmi.cif.as_string(a) for a in row)
def bind(arg):
    r,argline=arg; k=r['id']
    assert re.fullmatch('[A-Z0-9]{4}',k) and r['ordinal1']<='2021-09-29'
    assert r['sha_line']==sha(argline)
    raw=json.loads(argline);assert raw['pdb'].upper()==k and raw['context']==r['context']
    assert set(raw['chain_family_ids'])|{raw['primary_family_id']}==set(r['families'].split(','))
    p=ROOT/(k+'.cif')
    s=p.read_bytes(); b=gemmi.cif.read_string(s).sole_block()
    assert b.name.upper()==k and [d for n,d in read(b,'pdbx_audit_revision_history','ordinal revision_date') if n=='1']==[r['ordinal1']]
    seqs=raw['sequences'];auth=raw['auth_asyms']
    assert [len(x) for x in seqs]==[int(t) for t in r['lengths'].split(',')] and len(set(auth))==len(auth)==len(seqs)
    assert sum(map(len,seqs))==int(r['n_nt'])
    ent={i for i,t in read(b,'entity_poly','entity_id type') if t=='polyribonucleotide'}
    chain={a:e for a,e in read(b,'struct_asym','id entity_id') if e in ent}
    lookup=collections.defaultdict(set)
    for a,c,e in read(b,'atom_site','label_asym_id auth_asym_id label_entity_id'):
        if a in chain:lookup[c].add(a)
    residues=collections.defaultdict(dict)
    for e,i,base in read(b,'entity_poly_seq','entity_id num mon_id'):
        if e in ent:
            residues[e].setdefault(int(i),set()).add(base)
    names=[];diagnose=[]
    for c,q in zip(auth,seqs):
        if len(lookup[c])!=1:
            diagnose.append([c,'label_asym',sorted(lookup[c])]);names.append('');continue
        a=next(iter(lookup[c]));names.append(a)
        mon=residues[chain[a]]
        text=''.join(next(iter(z)) if len(z)==1 and next(iter(z)) in ('A','C','G','U') else 'N' for i,z in sorted(mon.items()))
        if text!=q:diagnose.append([c,'seq',len(q),len(text),[(i+1,x,y) for i,(x,y) in enumerate(zip(q,text)) if x!=y][:10]])
    return dict(id=k,split=r['split'],chain=names,auth=auth,seq=seqs,fams=r['families'].split(','),ordinal1=r['ordinal1'],
                source_line=int(r['row']),sha_line=r['sha_line'],sha_cif=sha(s),diagnose=diagnose)
def load():
    assert sha(Q.read_bytes())=='fa04383535956ddf84c09ebc9e5f1cada1253e08881b98687de28abdc36abeef'
    roster=table(Q)
    assert collections.Counter(r['split'] for r in roster)=={'train':681,'dev':31}
    assert len({r['id'] for r in roster})==712
    jobs=[]
    for s in ('train','dev'):
        allowed={int(r['row']):r for r in roster if r['split']==s}
        # Only slice and parse selected rows. Locate the others' newline delimiters, skip contents.
        with (TREE/('omni_temporal_'+s+'.jsonl')).open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
            at=0
            for i in range(1,max(allowed)+1):
                j=m.find(b'\n',at)
                if j<0:j=len(m)
                if i in allowed:
                    r=allowed[i];data=m[at:j]
                    assert sha(data)==r['sha_line'];jobs.append((r,data))
                at=j+1
    with ThreadPoolExecutor(max_workers=5) as pool:rows=list(pool.map(bind,jobs))
    for field in ('seq','fams','20mer'):
        def group(s):
            v={t for a in rows if a['split']==s for t in a['seq' if field=='20mer' else field]}
            return v if field!='20mer' else {t[i:i+20] for t in v for i in range(len(t)-19)}
        assert not group('train')&group('dev')
    assert len(rows)==712
    print('pin',len(rows),min(a['ordinal1'] for a in rows),max(a['ordinal1'] for a in rows),'issues',sum(bool(q['diagnose']) for q in rows))
    for q in rows:
        if q['diagnose']:print(q['id'],q['diagnose'])
    with (W/'prep/ids.jsonl').open('x') as f:
        for q in rows:print(dump(q),file=f)
if __name__=='__main__':load()
