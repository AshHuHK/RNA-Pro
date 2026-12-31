from pathlib import Path
import re,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'b03_panel_audit'))
from census import read_date,tsv,table,CIF,SRC
fields=['_pdbx_nmr_sample_details.details','_pdbx_nmr_sample_details.solvent_system','_pdbx_nmr_sample_details.contents','_pdbx_nmr_exptl_sample.component_name','_pdbx_nmr_exptl_sample_conditions.details','_exptl_crystal_grow.pdbx_details','_exptl_crystal_grow_comp.name','_em_buffer.details','_em_buffer_component.name','_em_sample_preparation.details']
rows=[]
for r in tsv(D.parent/'b03_panel_audit/panel.tsv'):
    k=r['id']
    b,rel=read_date(CIF/(k[:4].lower()+'.cif'),k)
    assert rel==r['ordinal1'] and rel<='2025-06-30'
    text={f:list(dict.fromkeys(x for x in b.find_values(f) if x not in ('?','.'))) for f in fields}
    text={k:v for k,v in text.items() if v}
    potassium=any(re.search(r'\b(?:KCL|KBR|KAc|KOAc|KOH|K2HPO4|KH2PO4|KSCN|KI|POTASSIUM|K\+)',s,re.I) for vals in text.values() for s in vals)
    row=dict(id=k,panel=r['panel'],buffer_K=potassium,modeled_K='K' in b.find_values('_pdbx_entity_nonpoly.comp_id'),fields=text)
    rows.append(row)
    print(k,potassium,row['modeled_K'],str(text)[:155])
table(D/'buffer.tsv',rows)
