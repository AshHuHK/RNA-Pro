"""Conservative leakage veto and pre-declared development partition. CPU only."""
from family import *
from functools import lru_cache
import edlib
assert sha(D/'holdout/panels.tsv')=='1c526e9584354a95d176951f7e7501575969b72724174a0a105c42221468deb2'
assert sha(D/'chem/ccd.json')=='d5404aae2255423f06e9997bdbd3ff1a24457aa841d344938cbb2323d7dd49a3'
graphs=json.load(open(D/'chem/ccd.json'))
dev_families={'THF','glutamine','telomeric_G4','DIR2s'}
@lru_cache(None)
def windows(seq):
    return {q[i:i+20] for q in seq.split(',') for i in range(len(q)-19)}
@lru_cache(None)
def chains(q):return set(q.split(','))
def composition(q):return ','.join(sorted(q.split(',')))
@lru_cache(None)
def sim(a,b):
    if len(a)>len(b):return sim(b,a)
    m,n=len(a),len(b)
    d=edlib.align(a,b,mode='NW')['editDistance']
    local=edlib.align(a,b,mode='HW')['editDistance'] if m>=20 else m
    return (1-d/n,5*d<=n,1-local/m,5*local<=m)
def compare(r,t):
    a,b=r['seq'],t['seq']
    s=[sim(x,y) for x in chains(a) for y in chains(b)]
    reasons=[]
    if r['family']==t['family']:reasons.append('family')
    if r['doi'] and r['doi'].strip().lower()==t.get('doi','').strip().lower():reasons.append('doi')
    if chains(a)&chains(b):reasons.append('exact')
    w=len(windows(a)&windows(b))
    if w:reasons.append('k20')
    if any(v[1] for v in s):reasons.append('global80')
    if any(v[3] for v in s):reasons.append('infix80')
    return dict(first=r['id'],second=t['id'],edge=','.join(reasons),n20=w,
        nw_max=round(max(v[0] for v in s),6),infix_max=round(max(v[2] for v in s),6))
class Part:
    def __init__(self,rows):self.p={r['id']:r['id'] for r in rows}
    def key(self,k):
        if k!=self.p[k]:self.p[k]=self.key(self.p[k])
        return self.p[k]
    def merge(self,a,b):
        m,n=sorted((self.key(a),self.key(b)));self.p[n]=m
def metric(stage,g):
    counter=collections.Counter(r['block'] for r in g)
    nt=len(g)
    seq=collections.defaultdict(set)
    for r in g:seq[composition(r['seq'])].add(r['ccd'])
    def typ(key):return {r[key] for r in g if r[key]}
    return dict(stage=stage,pdb=nt,ligands=sum(int(r['copies']) for r in g),unique_chain=len(set().union(*(chains(r['seq']) for r in g))),
        sequence_sets=len(seq),distinct_complex=len({(composition(r['seq']),r['ccd']) for r in g}),
        multi_ccd_sets=sum(len(c)>1 for c in seq.values()),multi_ccd_blocks=len({r['block'] for r in g if len(seq[composition(r['seq'])])>1}),
        named=len(typ('family')),blocks=len(counter),block_kish=round(nt*nt/sum(v*v for v in counter.values()),3) if nt else 0,largest=max(counter.values(),default=0),
        ccd=len(typ('ccd')),murcko=len(typ('murcko')),generic=len(typ('generic')),acyclic_ccd=len({r['ccd'] for r in g if not r['generic']}),
        external_ccd=sum(bool(r['same_ccd']) for r in g),external_generic=sum(bool(r['same_generic']) for r in g),
        short_only=sum(not windows(r['seq']) for r in g))
def main():
    guard()
    rows=sorted(annotate(),key=lambda r:r['id'])
    ext=read('holdout/panels.tsv')
    assert len(rows)==207 and len(ext)==20 and len({r['id'] for r in rows+ext})==227
    for t in ext:t['family']=veto.get(t['id'],'outside_'+t['family'])
    a={v['id']:v for v in read('assembly.tsv')}
    m={v['id']:v for v in read('census.tsv')}
    sites=collections.defaultdict(list)
    for r in read('site_audit.tsv'):
        if not r['fail']:sites[r['id']].append(r)
    uf=Part(rows);links=[]
    for r,t in itertools.combinations(rows,2):
        e=compare(r,t)
        if e['edge']:
            uf.merge(r['id'],t['id']);links.append(e)
    table('links.tsv',links)
    cross=[];blocked=collections.defaultdict(set)
    for r in rows:
        k=r['id'];c=r['ccd'];v=graphs[c]
        r.update(block=uf.key(k),caution=reserve(r),sha256=m[k]['sha'],assembly='1',model='1',rna_chains=a[k]['rna_chains'],
                 ligand_chains=','.join(s['chain']+'@'+s['op'] for s in sites[k]),murcko=v['murcko'],generic=v['generic'],acyclic_tag=v['acyclic_tag'])
        assert len(sites[k])==int(r['copies']) and all(s['ccd']==c for s in sites[k])
        assert v['ok'] and r['date']==dates[k] and r['date']<='2021-09-30'
        ids=collections.defaultdict(list)
        for t in ext:
            e=compare(r,t);w=graphs[t['ccd']];assert w['ok']
            if e['edge']:blocked[r['block']].add(t['id'])
            if e['n20']:ids['20'].append(t['id'])
            for key in ('ccd','murcko','generic'):
                value=c if key=='ccd' else v[key]
                hit=bool(value and value==(t['ccd'] if key=='ccd' else w[key]))
                e[key]=int(hit)
                if hit:ids[key].append(t['id'])
            cross.append(e)
        r.update(shared_20=','.join(ids['20']),same_ccd=','.join(ids['ccd']),same_murcko=','.join(ids['murcko']),same_generic=','.join(ids['generic']))
    table('panel_pairs.tsv',cross)
    dev_keys={r['block'] for r in rows if r['family'] in dev_families}
    for r in rows:
        r['veto_panel']=','.join(sorted(blocked[r['block']]))
        r['partition']='caution' if r['caution'] else 'panel' if r['veto_panel'] else 'internal_dev' if r['block'] in dev_keys else 'train'
    table('classified.tsv',rows)
    strict=[r for r in rows if not r['caution']]
    surviving=[r for r in strict if not r['veto_panel']]
    train=[r for r in surviving if r['partition']=='train'];dev=[r for r in surviving if r['partition']=='internal_dev']
    for key in ('block','ccd','murcko','generic','acyclic_tag'):
        assert not {r[key] for r in dev if r[key]}&{r[key] for r in train if r[key]},key
    for r in surviving:
        assert not r['shared_20']
    cols='id stream partition date sha256 assembly model rna_chains ligand_chains seq ccd family block n_nt n_c1 copies res min_residues min_contacts murcko generic acyclic_tag same_ccd same_murcko same_generic'.split()
    for name,g in [('train',train),('internal_dev',dev)]:
        table(name+'.tsv',({key:r[key] for key in cols} for r in g))
    report=[]
    for s in ('RNA','RNP'):
        def add(stage,subset):
            q=[r for r in subset if r['stream']==s]
            report.append(dict(stream=s,**metric(stage,q)))
        add('automated',rows)
        add('automated_no20',[r for r in rows if not r['shared_20']])
        add('strict',strict)
        add('strict_no20',[r for r in strict if not r['shared_20']])
        add('isolated',surviving)
        for name,g in [('train',train),('internal_dev',dev)]:
            add(name,g)
            add(name+'_novel',[r for r in g if not r['same_generic'] and not r['same_murcko'] and not r['same_ccd']])
            add(name+'_onecopy',[r for r in g if r['copies']=='1'])
    table('capacity.tsv',report)
    table('blocks.tsv',({**dict(stream=s,block=b,family=','.join(sorted({t['family'] for t in g})),members=','.join(t['id'] for t in g)),
        **metric(g[0]['partition'],g)} for (s,b) in sorted({(r['stream'],r['block']) for r in surviving}) for g in [[r for r in surviving if (r['stream'],r['block'])==(s,b)]]))
    for s in ('RNA','RNP'):
        print(s,'direct shared k20',[(r['id'],r['shared_20']) for r in rows if r['shared_20'] and r['stream']==s])
        print(s,'strict flags',collections.Counter(z for r in rows if r['stream']==s for z in r['caution'].split(',') if z))
    print('Final disjoint pre-only group counts',len({r['block'] for r in train}),len({r['block'] for r in dev}))
if __name__=='__main__':main()

