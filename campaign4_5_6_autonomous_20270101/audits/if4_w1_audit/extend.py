from scan import *
hist=read(D/'first_screen.tsv')
allmeta={r['id']:r for r in load(D/'first_assess.json')}
for i,r in enumerate(hist):
    if r['status'] in ('no_file','calendar_or_cif'):
        stop()
        t=meta(r['id'])
        hist[i]=t
        if t['status']=='assess':allmeta[t['id']]=t
assert len({r['id'] for r in hist})==len(hist)==3235
print(collections.Counter(r['status'] for r in hist))
print('additional',[(r['id'],r['ccd']) for r in allmeta.values() if r['source']=='host_mmcif'])
table(D/'screen.tsv',hist)
put(D/'assess.json',[allmeta[k] for k in sorted(allmeta)])
