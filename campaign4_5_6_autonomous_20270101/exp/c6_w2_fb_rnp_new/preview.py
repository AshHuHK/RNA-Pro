import sys
sys.path.insert(0,'../../audits/hp3_w1_audit')
from panel59 import *
choices=[1,2,3,10,11,12,13,35,36,37,42,44,54,56,57,60,61]
def scan(r):
 k=r['pdb'];b,d,h=public(k)
 ent=dict(rows(b,'struct_asym','id entity_id'));pol=polymer(b);chains=[h for h in r['chains']];rna=chains[r['chain_types'].index('rna')]
 FAMILY[k]=k
 v=match(r)
 g=gemmi.cif.read_file(str(RNP/(r['tag']+'.cif'))).sole_block()
 spec={m:(t,len(s)) for m,(t,s) in pol.items() if m in [ent[a] for a in chains]}
 cs=[z for z in rows(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr1_label_seq_id ptnr1_label_atom_id ptnr2_label_asym_id ptnr2_label_seq_id ptnr2_label_atom_id') if (z[1]==rna or z[4]==rna) and z[0]=='covale']
 a=coords(b,[rna])[0][rna]
 first=min(i for i,n in a);last=max(i for i,n in a)
 dmin=min([np.linalg.norm(a[last,"O3'"][0]-p) for (i,n),(p,c) in a.items() if i==first and n in ['P','PA'] and (last,"O3'") in a]+[99.])
 prot=v.get('protein','')
 return [r['index'],k,spec,v['status'],str(v.get('mods',''))[:74],len(v.get('missing',{}).get('protein',[])),str(v.get('missing',{}).get('rna',[]))[:29],round(dmin,2),len(cs),str(cs)[:95],v.get('RP_res'),v.get('omitted'),v.get('max_A'),str(set(prot)-set('ACDEFGHIKLMNPQRSTVWY'))[:13],str(v.get('ops'))[:29]]
if __name__=='__main__':
 with ProcessPoolExecutor(4) as pool:
  for z in pool.map(scan,[r for r in load(D/'fb_screen.json') if r['kind']=='interface_protein_rna' and r['index'] in choices]):print(*z)
