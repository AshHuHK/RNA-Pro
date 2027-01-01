"""Scan dated compact public mmCIF metadata to look for extra ternary candidates."""
from gate import *
core='ACDEFGHIKLMNPQRSTVWY'
excluded=set('K NA MG MN AG HG IR IR3 IRI ZN LI CA BA SR CS NH4 CO NI CD RB CU FE FE2 CL BR I HOH DOD WAT EDO SO4 PO4 MPD GOL EOH PEG PGE PG4 FMT ACT BME TRS CAC DMS MES EPE HEP EDO 1PE BOG TLA ACO P6G DTT NO3 AZI BTB OXY SCN IPA UNX UNL'.split())
fallback_hash={}
def first(k):
    assert k in dates and '2021-10-01'<=dates[k]<='2025-06-30'
    p=MM/(k+'.cif')
    raw=b''
    if not p.is_file():return 'missing',raw,None
    assert p.resolve().parent==MM.resolve()
    if p.stat().st_size>4_000_000:return 'large',raw,None
    with p.open('rb') as f:
        while len(raw)<1_000_000:
            more=f.read(65536)
            if not more:break
            raw+=more
            if b'\n_atom_site.' in raw:
                raw=raw[:raw.index(b'\n_atom_site.')]
                if raw.rstrip().endswith(b'loop_'):raw=raw.rstrip()[:-5]
                break
        else:return 'long_header',raw,None
    if b'X-RAY DIFFRACTION' not in raw:return 'non_Xray',raw,None
    try:b=gemmi.cif.read_string(raw).sole_block()
    except (ValueError,RuntimeError):return 'header_parse',raw,None
    if rows(b,'entry','id')!=[[k]]:return 'entry_id',raw,None
    rev=rows(b,'pdbx_audit_revision_history','ordinal revision_date')
    if not rev:
        fallback_hash[k]=hashlib.sha256(raw).hexdigest()
        # Some depositions put their revision metadata after the atom_site loop.
        raw=p.read_bytes()
        b=gemmi.cif.read_string(raw).sole_block()
        rev=rows(b,'pdbx_audit_revision_history','ordinal revision_date')
    if [v for i,v in rev if i=='1']!=[dates[k]] or min(z for _,z in rev)!=dates[k]:return 'ordinal_mismatch',raw,None
    if rows(b,'exptl','method')!=[['X-RAY DIFFRACTION']]:return 'not_exact_method',raw,None
    poly={e:(ty,norm(raw),norm(s)) for e,ty,raw,s in rows(b,'entity_poly','entity_id type pdbx_seq_one_letter_code pdbx_seq_one_letter_code_can')}
    types={q[0] for q in poly.values()}
    if types not in ({'polyribonucleotide','polypeptide(L)'},{'polyribonucleotide'}):return 'polymer_types',raw,None
    gen=[(expr,xs) for aid,expr,xs in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list') if aid=='1']
    if not gen or any(not re.fullmatch('[0-9,]+',expr) for expr,xs in gen):return 'assembly',raw,None
    asyms=dict(rows(b,'struct_asym','id entity_id'));comps=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    codes=[asyms[x] for expr,xs in gen for op in expr.split(',') for x in xs.split(',')]
    chains=[poly[e] for e in codes if e in poly]
    lig=[comps[e] for e in codes if e in comps and comps[e] not in excluded]
    if not lig:return 'no_lig',raw,None
    if any(ty=='polypeptide(L)' for ty,plain,s in chains) and sum(len(s) for ty,plain,s in chains)>350:return 'RNP_long',raw,None
    reasons=[]
    if any(plain!=s or set(s)-set('ACGU' if ty=='polyribonucleotide' else core) for ty,plain,s in chains):reasons.append('modified')
    links=rows(b,'struct_conn','conn_type_id ptnr1_label_comp_id ptnr2_label_comp_id')
    if any(t.startswith('covale') for t,a,c in links):reasons.append('linked')
    if len(set(lig))!=1:reasons.append('ligands')
    seq=[s for ty,plain,s in chains if ty=='polyribonucleotide']
    prot=[s for ty,plain,s in chains if ty=='polypeptide(L)']
    if not seq:reasons.append('no_RNA')
    if any(words(s)&words(o['seq']) or s==o['seq'] for s in seq for o in w0+c4):reasons.append('overlap')
    tt=rows(b,'struct','title')[0][0]
    return 'summary',raw,dict(id=k,panel='B' if prot else 'A',RNA=','.join(str(len(z)) for z in seq),protein=','.join(str(len(z)) for z in prot),
                           ligand=','.join(lig),fails=','.join(reasons),title=tt)
if __name__=='__main__':
    decisions=[];candidates=[]
    for k in sorted(dates):
        if k in {r['id'] for r in w0+c4}:continue
        result,raw,row=first(k)
        decisions.append(dict(id=k,release=dates[k],status=result,scanned_bytes_sha256=hashlib.sha256(raw).hexdigest() if raw else ''))
        if row:
            candidates.append(row)
            if not row['fails']:print(*row.values(),flush=True)
    print('scan',len(decisions),len(candidates),Counter(row['status'] for row in decisions))
    put('supplement_scan.tsv',table(decisions));put('supplement_candidates.tsv',table(candidates))
    early=[dict(id=r['id'],release=r['release'],status='ordinal_mismatch' if r['id'] in fallback_hash else r['status'],
                header_sha256=fallback_hash.get(r['id'],r['scanned_bytes_sha256'])) for r in decisions]
    put('preliminary_supplement_scan.tsv',table(early))
    put('preliminary_supplement_candidates.tsv',table([r for r in candidates if r['id'] not in fallback_hash]))
