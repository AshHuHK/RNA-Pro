"""Eligibility checks only. Hashes and sequences of RNA benchmark entries, no predicted coordinates."""
from base69 import *
import edlib
@lru_cache(None)
def pools():
    panels=collections.defaultdict(dict)
    refs={}
    for label,source,h in [('W0',U/'lig_b43_review/w0_inputs.tsv','c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'),
       ('C4',E/'lig_w2_confirm_v1def/confirm_inputs.tsv','84f7ac83dafc5f11da2a46df343ca8a908e88f84600e002b1a2faccb32e054fc'),
       ('X4',U/'lig_w3_audit/eligible.tsv','1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec')]:
        for r in read(check(source,h)):
            if r.get('protein'):continue
            panels[label][r['id']]=r['seq'].split(',')
            refs[r['id']]=r['ccd']
    assert [len(panels[k]) for k in ('W0','C4','X4')]==[8,4,4]
    fb=load(check(U/'hp3_w1_audit/fb_screen.json','1327aadf1fbb7e3c4af56165db5125bc839d42d0751ed87749e4a4adde6de496'))
    assert len(fb)==85
    for row in fb:
        k=row['pdb'];assert row['ordinal1']==row['calendar']==date(k)
        if row['kind']=='monomer_rna':
            b=cif(k);check(path(k),row['source_sha'])
            entity=dict(cat(b,'struct_asym','id entity_id'))
            t,seq=poly(b)[entity[row['chains'][0]]]
            assert t=='polyribonucleotide'
        else:
            folder=R.parent/'Protenix_v1/data/foldbench/protein_rna/ground_truth_cif'
            f=folder/(row['tag']+'.cif')
            assert f.resolve().parent==folder.resolve()
            b=gemmi.cif.read_file(str(check(f,row['ref_sha']))).sole_block()
            seq,=[s for typ,s in poly(b).values() if typ=='polyribonucleotide']
        assert len(seq)==row['n_rna']
        panels['FB'].setdefault(k,[]).append(seq)
    assert sum(map(len,panels['FB'].values()))==85
    old=check(T.parent/'work_rfm_lw_ssadapter_20261221/wave13_omni_data_20261222/OMNI_TEMPORAL_MANIFEST.jsonl','664a58461cf17d175fee1ff49788a19652783599e227cc6c770388a296e51ebd')
    for row in map(json.loads,old.read_text().splitlines()):
        k=row['pdb'].upper()
        if days.get(k)!=[row['release_date']] or row['release_date']>'2021-09-30':continue
        panels['pre'][k]=[s.upper().replace('T','U') for s in row['sequences'] if len(s)>=8]
    assert len(panels['pre'])==4250
    return panels,refs
@lru_cache(None)
def maps():
    panels,refs=pools();keys={}
    for lab,t in panels.items():
        words20=collections.defaultdict(set);exact=collections.defaultdict(set)
        for h,seqs in t.items():
            for seq in seqs:
                exact[seq].add(h)
                for w in words(seq):words20[w].add(h)
        keys[lab]=exact,words20
    return keys
@lru_cache(None)
def related(seq):
    result={}
    for lab,(ex,km) in maps().items():
        shared=set().union(*(km.get(w,set()) for w in words(seq)))
        result[lab+'_same']=sorted(ex.get(seq,[]));result[lab+'_20']=sorted(shared)
        if lab!='pre':
            # global edit similarity, aligned end to end, plus short-sequence flag for review
            high=sorted(set(h for q,v in ex.items() if min(len(q),len(seq))>=.8*max(len(q),len(seq)) and
                1.-edlib.align(q,seq,mode='NW',task='distance')['editDistance']/max(len(q),len(seq))>=.8 for h in v))
            result[lab+'_near']=high
    return result
if __name__=='__main__':
    p,f=pools()
    print([(lab,len(x),sum(map(len,x.values()))) for lab,x in p.items()])
    print(len(maps()['pre'][0]))
    out=[]
    for r in load(D/'assess.json'):
        k=r['id'];b=cif(k)
        for e,(_,s) in poly(b).items():
            out.append(dict(id=k,entity=e,n=len(s),h=hashlib.sha256(s.encode()).hexdigest(),
                    same_id=sorted(l for l in p if k in p[l]),ccd_overlap=sorted(set(f.values())&set(r['ccd'])),**related(s)))
    table(D/'overlap.tsv',out)
    put(D/'overlap.json',out)
