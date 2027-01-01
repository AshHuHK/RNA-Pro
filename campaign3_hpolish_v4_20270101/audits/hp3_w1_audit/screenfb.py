"""First-stage FoldBench release, length and extracted-chain inventory."""
from c3 import *
from Bio.SeqUtils import seq1
def catalog():
    tasks=[]
    for kind,n,ref in [('monomer_rna',15,'28855ddc99367041a3080aafbc010bf4e3238d6b0d3f1bc3048f7a74dac2db7c'),('interface_protein_rna',70,'96a990845ab979238c1ce884d2b4f17d5afa12802c28f7ff41ca3c94705bb5e6')]:
        records=read(check(FB/(kind+'.csv'),ref),',');assert len(records)==n
        for i,r in enumerate(records):
            k,a=r['pdb_id'].split('-');k=k.upper();assert a.startswith('assembly');day=allowed(k)
            chains=[r['chain_id']] if n==15 else [r['interface_chain_id_1'],r['interface_chain_id_2']]
            kinds=[r['interface_chain_type_1'],r['interface_chain_type_2']] if n!=15 else ['rna']
            if n!=15:assert sorted(kinds)==['protein','rna']
            tag=f"{kind}_{i:06d}_{r['pdb_id']}_"+'_'.join(chains)
            tasks.append(dict(tag=tag,kind=kind,index=i,pdb=k,assembly=a[8:],chains=chains,chain_types=kinds,calendar=day))
    return tasks
def polymer(b):
    return {e:(t,''.join(seq.split())) for e,t,seq in rows(b,'entity_poly','entity_id type pdbx_seq_one_letter_code_can')}
def info(tasks):
    stop();k=tasks[0]['pdb'];b,day,h=public(k)
    ent=dict(rows(b,'struct_asym','id entity_id'));pol=polymer(b)
    methods=rows(b,'exptl','method');titles=rows(b,'struct','title')
    result=[]
    for t in tasks:
        assert day==t['calendar']
        row=dict(t,ordinal1=day,source_sha=h,method=methods[0][0],title=' '.join(titles[0][0].split()))
        if t['kind']=='monomer_rna':
            sel=ent.get(t['chains'][0])
            row.update(known_chain=sel in pol,n_rna=len(pol[sel][1]) if sel in pol else 0,total_poly=len(ent.keys()&set(u for u in ent if ent[u] in pol)))
        else:
            q=RNP/(t['tag']+'.cif');assert q.resolve().parent==RNP.resolve()
            v=gemmi.cif.read_file(str(q)).sole_block()
            assert v.name==t['tag'].replace('-','_')
            d=polymer(v);assert len(d)==2
            r,=[s for typ,s in d.values() if typ=='polyribonucleotide']
            p,=[s for typ,s in d.values() if typ=='polypeptide(L)']
            row.update(ref_sha=sha(q),n_rna=len(r),n_protein=len(p),total=len(r)+len(p),
               matching=[[u for u in ent if ent[u] in pol and pol[ent[u]][1]==s] for s in (p,r)])
        result.append(row)
    return result
if __name__=='__main__':
    tasks=catalog();batch=collections.defaultdict(list)
    for t in tasks:batch[t['pdb']].append(t)
    with ProcessPoolExecutor(max_workers=4) as pool:
        result=sum(pool.map(info,batch.values()),[])
    result.sort(key=lambda t:(-int('monomer' in t['kind']),t['index']))
    print(len(result),len(batch),len([q for q in result if q.get('total',351)<=350]))
    put(D/'fb_screen.json',result);table(D/'fb_screen.tsv',result)
