from base82 import *
import gemmi
def extract(path):
    b=gemmi.cif.read_file(str(path)).sole_block()
    v=b.get_mmcif_category('_atom_site.')
    s=''.join(c for c,n in zip(v['label_comp_id'],v['label_atom_id']) if n=="C1'" and c in ('A','G','U','C'))
    assert s
    return s
def words(s,n=20):return {s[i:i+n] for i in range(len(s)-n+1)}
if __name__=='__main__':
    v=read(A/'manifest.tsv');d={};devhash={q['sha256'] for q in v}
    for q in v:
        a=q['target'];s=extract(check(T/q['raw'],q['sha256']))
        if a in d:assert s==d[a]
        d[a]=s
    assert len(d)==13
    cases=load(D/'registry.json');rs=[];seq={}
    for k,r in cases.items():
        key=r['panel'],r['target'];p=T/load(D/'sources.json')[k]
        if not p.exists():continue
        assert sha(p) not in devhash
        s=extract(p)
        if key in seq:assert seq[key]==s
        seq[key]=s
    for (pn,t),s in sorted(seq.items()):
        refsame=[n for n,x in d.items() if s==x]
        other=[u for (g,u),x in seq.items() if g!=pn and x==s]
        cross=[(g,u) for (g,u),x in seq.items() if g!=pn and t[:4]==u[:4]]
        similar=[n for n,x in d.items() if words(x)&words(s)]
        rs.append(dict(panel=pn,target=t,n=len(s),seq_sha=hashlib.sha256(s.encode()).hexdigest(),same_dev_id=t[:4] in d,exact_dev=refsame,share20_dev=similar,same_id_other=cross,exact_rna_other=other))
        if refsame or similar or t[:4] in d or pn=='RNP':print(pn,t,'dev_id',t[:4] in d,'same_seq',refsame,'shared20',similar,'other',other)
    assert len(rs)==53
    tab(D/'sequence_overlap.tsv',rs)
