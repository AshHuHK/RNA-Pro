from base73 import *
from concurrent.futures import ProcessPoolExecutor
ION=set('K NA MG MN AG HG IR IR3 IRI ZN LI CA BA SR CS NH4 CO NI CD RB CU FE FE2 CL BR I TL AU HOH DOD WAT SO4 PO4'.split())
BUFFER=set('EDO MPD GOL EOH PEG PGE PG4 FMT ACT BME TRS CAC DMS MES EPE HEP 1PE BOG TLA ACO P6G DTT DMSO PO3 GSH SPM SPD P33 EDO TLA EOH BCT NO3 MLA B3P B3A B3D 1PG 2PE P4G P5G P6G P6P P33 PG0 MSE EDO PEG FLC CIT ACE GLC BNG D12 NAG FUC MAL MAN BGC NDG DTT IPA DIO MPD P6G TBU PGO BTD GAI BE7 PCA CYN NO2 NHE'.split())
def outside(b):
    text=' '.join(z for tab,key in [('struct','title'),('struct_keywords','pdbx_keywords'),('entity','pdbx_description'),('entity_src_nat','pdbx_organism_scientific'),('entity_src_gen','pdbx_gene_src_scientific_name')] for z, in cat(b,tab,key))
    return bool(re.search(r'virus|viroid|viral|\bhiv\b|covid|sars|mers-cov|toxin|influenza|pathogen|hepatitis|dengue|ebola|bacteriophage|anthracis|tuberculosis|botulin|yersinia|tularensis|staphylococcus aureus|ricin|cholera|\bhcv\b|\bhbv\b|\bsiv\b',text,re.I))
def meta(k):
    stop();f=path(k)
    if not f.is_file() or not f.stat().st_size:return (k,'absent')
    if f.stat().st_size>=6000000:return (k,'size')
    try:b=cif(k)
    except (AssertionError,RuntimeError,IndexError,ValueError) as ex:return (k,type(ex).__name__)
    poly=[t for t, in cat(b,'entity_poly','type')]
    if 'polyribonucleotide' not in poly:return (k,'not_rna')
    types=set(poly)-{'polyribonucleotide'}
    if types-set(['polypeptide(L)']):return (k,'mixed_other')
    label='rnp' if types else 'pure'
    codes=sorted(set(u for u, in cat(b,'pdbx_entity_nonpoly','comp_id'))-ION)
    if not codes:return (k,label+'_noorganic')
    if outside(b):return (k,label+'_excluded_context')
    exp=cat(b,'exptl','method')
    res=cat(b,'refine','ls_d_res_high')
    return (k,label,dict(id=k,release=days[k][0],group=label,method=exp[0][0] if exp else '',res=res[0][0] if res else '',
                         ccd=codes,sha=sha(f)))
if __name__=='__main__':
    ks=sorted(k for k,ds in days.items() if any('1900-01-01'<=s<='2021-09-30' for s in ds))
    with ProcessPoolExecutor(4) as p:out=list(p.map(meta,ks,chunksize=12))
    summary=collections.Counter(q[1] for q in out)
    records=[q[2] for q in out if len(q)>2]
    print(len(ks),summary)
    put(D/'metadata.json',records);put(D/'counts.json',summary)
    print(len(set().union(*(set(t['ccd']) for t in records))))
