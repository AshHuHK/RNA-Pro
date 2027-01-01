from base import *
from concurrent.futures import ProcessPoolExecutor
def scan(k):
    guard()
    f=path(k)
    if not f.is_file():return dict(id=k,status='absent')
    n=f.stat().st_size
    if n>=6000000:return dict(id=k,status='large',size=n)
    try:b=get(k)
    except Exception as e:return dict(id=k,status='calendar_or_cif',error=type(e).__name__)
    stream_id=stream(b)
    if stream_id=='other':return dict(id=k,status='other')
    ccd=sorted({v for v, in cat(b,'pdbx_entity_nonpoly','comp_id')}-DROP)
    scope=out_scope(b)
    return dict(id=k,status='audited',date=dates[k],size=n,stream=stream_id,method=val(b,'exptl.method'),
        n_poly=len(cat(b,'entity_poly','type')),n_rna=sum(1 for (v,) in cat(b,'entity_poly','type') if v=='polyribonucleotide'),
        ccd=','.join(ccd),base=','.join(sorted(set(ccd)-BUFFER)),outscope=int(scope),sha=sha(f))
if __name__=='__main__':
    guard()
    with ProcessPoolExecutor(8) as pool:g=list(pool.map(scan,sorted(dates),chunksize=8))
    print('calendar pre',len(g),collections.Counter(r['status'] for r in g))
    table('census.tsv',g)
    for a in ['RNA','RNP','mixed']:
        v=[r for r in g if r.get('stream')==a]
        c=collections.Counter(k for r in v for k in r['base'].split(',') if k)
        print(a,len(v),sum(bool(r['base']) for r in v),len(c),c.most_common(16))
    ids={s for r in g if r.get('stream') in ('RNA','RNP','mixed') for s in r['ccd'].split(',') if s}
    ids.update('J0C J8F VIB 141 W6F AMZ TEP GMP 53D NAZ FMN TAC NMN 2ZY GET FH8 GUN O2I VTR SAH'.split())
    (D/'ligand_ids.txt').write_text(''.join(s+'\n' for s in sorted(ids)))
