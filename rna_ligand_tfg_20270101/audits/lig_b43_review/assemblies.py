"""Verify biological copy counts from mmCIF operation tables, separately from ASU size."""
from crystal import *
from scipy.spatial.distance import cdist
def audit(r):
    k=r['pdb']
    assert '2021-09-30'<r['ordinal1']<='2025-06-30'
    p=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/template_data/mmcif')/(k+'.cif')
    assert sha(p)==r['cif_sha256']
    b=gemmi.cif.read_file(str(p)).sole_block()
    rn={a for a,e in rows(b,'struct_asym','id entity_id') if e in {v for v,t in rows(b,'entity_poly','entity_id type') if t=='polyribonucleotide'}}
    comps=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    code={a:comps.get(e,'RNA' if a in rn else '') for a,e in rows(b,'struct_asym','id entity_id')}
    lig={s.split('*')[0] for s in r['ligand'].split(',') if s}
    ions={s.split('*')[0] for s in r['ion'].split(',') if s}
    ops={v[0]:(np.array(v[1:10],float).reshape(3,3),np.array(v[10:],float)) for v in rows(b,'pdbx_struct_oper_list','id '+' '.join(f'matrix[{i}][{j}]' for i in (1,2,3) for j in (1,2,3))+' vector[1] vector[2] vector[3]')}
    assemblies={a:(d,m) for a,d,m in rows(b,'pdbx_struct_assembly','id details oligomeric_details')}
    unit={}
    for aid,expr,ids in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list'):
        for op in expr.split(','):
            assert op in ops
            for a in ids.split(','):
                if a in rn or code[a] in (lig|ions):
                    unit.setdefault(aid,[]).append((a,op))
    atoms={};atoms1={};occ={};alt={};names1={}
    for a,c,i,n,el,o,al,x,y,z,m in rows(b,'atom_site','label_asym_id label_comp_id label_seq_id label_atom_id type_symbol occupancy label_alt_id Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'):
        if el in ('H','D') or m!='1' or float(o)<=0:continue
        atoms.setdefault(a,[]).append([float(x),float(y),float(z)])
        if n=="C1'":atoms1.setdefault(a,set()).add(i)
        occ[a]=min(occ.get(a,1.),float(o));alt[a]=bool(al) or alt.get(a,False);names1.setdefault(a,set()).add(n)
    for aid,components in unit.items():
        def xyz(a,op):
            rot,t=ops[op]
            return np.asarray(atoms[a])@rot.T+t
        rr=[j for j in components if j[0] in rn]
        ll=[j for j in components if code[j[0]] in lig]
        ii=[j for j in components if code[j[0]] in ions]
        if not rr: continue
        d=dict(panel=r['panel'],pdb=k,assembly=aid,detail=assemblies[aid][1],RNA=','.join(a+'@'+o for a,o in rr),
               C1=','.join(str(len(atoms1.get(a,set()))) for a,o in rr),N_RNA=len(rr),N_Lig=len(ll),N_Ion=len(ii))
        d['ligands']=','.join(code[a]+'@'+a+'#'+op for a,op in ll)
        d['lig_complete']=all(names1.get(a,set())==names(code[a]) and not alt[a] and occ[a]==1 for a,op in ll) if ll else None
        if ll:
            dist=[[cdist(xyz(*i),xyz(*j)) for j in rr] for i in ll]
            d['contact45']=json.dumps([[int((v<=4.5).sum()) for v in line] for line in dist])
            d['contact35']=json.dumps([[int((v<=3.5).sum()) for v in line] for line in dist])
        else:d.update(contact45='',contact35='')
        vals=[]
        for j in ii:
            values=[cdist(xyz(*j),xyz(*i)).min() for i in rr+ll]
            vals.append([code[j[0]],float(min(values))])
        d.update(ion_lt15=sum(t<1.5 for el,t in vals),ion_lt20=sum(t<2 for el,t in vals),ion_min=min([t for el,t in vals],default=''),ion_el_min=min(vals,key=lambda v:v[1])[0] if vals else '')
        yield d
if __name__=='__main__':
    g=[z for r in csv.DictReader((A/'draft.tsv').open(),delimiter='\t') for z in audit(r)]
    out('assemblies.tsv',g)
    for r in g:print(*[r[a] for a in ('panel','pdb','assembly','detail','RNA','C1','ligands','lig_complete','contact45','ion_lt20','ion_min')])
