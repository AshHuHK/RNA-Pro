"""Public calendar allowlist before filesystem lookup. No predictions or rankings."""
from base69 import *
WATER=set('DOD HOH WAT'.split())
DROPS=set('K NA MG MN AG HG IR IR3 IRI ZN LI CA BA SR CS NH4 CO NI CD RB CU FE FE2 CL BR I TL SO4 PO4'.split())|WATER
BUFFER=set('EDO MPD GOL EOH PEG PGE PG4 FMT ACT BME TRS CAC DMS MES EPE HEP 1PE BOG TLA ACO P6G DTT'.split())
def meta(k):
    p=path(k)
    rec={'id':k,'date':date(k)}
    if not p:return dict(**rec,status='no_file')
    rec.update(source=('host_mmcif' if p.parent not in [C,RAW] else p.parent.name),size=p.stat().st_size)
    # Mixed proteins are outside the pre-registered panel. Do not load huge ribosomes into memory.
    with p.open('rb') as h:
        head=h.read(160000)
    if b'polypeptide(L)' in head or b'polypeptide(D)' in head:return dict(**rec,status='protein_prefix')
    try:b=cif(k)
    except (AssertionError,RuntimeError,IndexError,ValueError) as exc:return dict(**rec,status='calendar_or_cif',exception=type(exc).__name__)
    pol=poly(b)
    if not pol or any(t!='polyribonucleotide' for t,s in pol.values()):return dict(**rec,status='other_polymer')
    if cat(b,'exptl','method')!=[('X-RAY DIFFRACTION',)]:return dict(**rec,status='not_Xray')
    non=dict(cat(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    ligs=set(non.values())-DROPS
    if not ligs:return dict(**rec,status='no_ligand')
    if not ligs-BUFFER:return dict(**rec,status='buffer_only',add=sorted(ligs))
    title=' '.join(' '.join(t for t, in cat(b,'struct','title')).split())
    if re.search(r'virus|viral|hiv|covid|sars|mers-cov|toxin|influenza|pathogen|hepatitis|dengue|ebola|bacteriophage|anthracis|tuberculosis',title,re.I):
        return dict(**rec,status='outside_scope')
    res=cat(b,'refine','ls_d_res_high')
    mods=sorted(set(t for e,t in cat(b,'entity_poly_seq','entity_id mon_id'))-set('ACGU'))
    asm=cat(b,'pdbx_struct_assembly','id oligomeric_details')
    return dict(**rec,status='assess',resolution=res[0][0] if res else None,ccd=sorted(ligs-BUFFER),mod=mods,
           asm=next((s for i,s in asm if i=='1'),''),lengths=[len(s) for _,s in pol.values()],title=title,sha=sha(p))
if __name__=='__main__':
    rows=[]
    for k in sorted(k for k,xx in days.items() if any('2021-10-01'<=t<='2025-06-30' for t in xx)):
        if len(rows)%25==0:stop()
        rows.append(meta(k))
    print(len(rows),collections.Counter(r['status'] for r in rows))
    table(D/'screen.tsv',rows)
    put(D/'assess.json',[r for r in rows if r['status']=='assess'])
