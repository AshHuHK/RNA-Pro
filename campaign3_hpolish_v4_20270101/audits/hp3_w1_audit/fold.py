"""Compare extracted reference with polymer records, model-1 coordinates and assembly transforms."""
from screenfb import *
from Bio import Align
from Bio.Data.IUPACData import protein_letters_3to1
OKPRO={v.upper() for v in protein_letters_3to1};OKRNA=set('ACGU')
FAMILY={'8GXB':'NAD-II','8THQ':'hAgo2_PAZ','7YEW':'IGF2BP3','7YEX':'IGF2BP3','7YEY':'IGF2BP3','8EY7':'LARP1','8EY8':'LARP1','8EY6':'LARP1',
 '7WKP':'Csy4','8H1B':'MnmM','8WZC':'KHNYN','9C7A':'U2AF2','8QJK':'Csx23'}
MON=dict(zip('8UPT 9BUN 8FB3 8V1I 8V1H 8ITS 8HB8 8FZA 7WII 7WIA 8XZR 7SXP 9G7C 7ZJ4'.split(),
 'tRNAPyl RhoBAST preQ1 mascRNA mascRNA DUF3268 NAD-II preQ1 THF-II THF-II folE NRAS raiA FRET_tile'.split(),strict=True))
def frozen_refs():
    old={r['id']:r['seq'] for r in read(U/'lig_b43_review/w0_inputs.tsv')}
    return {**{r['target']:r['seq'] for r in load(D/'inventory.json') if r['panel']!='PreRegression'},**old}
def canon(b,ent):
    p=collections.defaultdict(list)
    for e,i,c in rows(b,'entity_poly_seq','entity_id num mon_id'):
        if e in ent.values():p[e].append((int(i),c))
    return p
def coords(b,chains):
    d=collections.defaultdict(dict);alts={};dups=set()
    for h,i,c,a,e,m,o,al,x,y,z in rows(b,'atom_site','label_asym_id label_seq_id label_comp_id label_atom_id type_symbol pdbx_PDB_model_num occupancy label_alt_id Cartn_x Cartn_y Cartn_z'):
        if h not in chains or m!='1' or e.upper() in ('H','D') or float(o)<=0:continue
        key=int(i),a
        score=float(o),al in ('','A')
        if key in d[h]:
            dups.add((h,*key))
            if score<=alts[h,key]:continue
        d[h][key]=(np.array([x,y,z],float),c)
        alts[h,key]=score
    return d,len(dups)
def operators(b):
    order=[(h,o) for i,z,hs in rows(b,'pdbx_struct_assembly_gen','assembly_id oper_expression asym_id_list') if i=='1' for h in hs.split(',') for o in z.split(',')]
    ops={}
    for h,*a in rows(b,'pdbx_struct_oper_list','id '+' '.join(f'matrix[{i}][{j}]' for i,j in itertools.product((1,2,3),repeat=2))+' vector[1] vector[2] vector[3]'):
        ops[h]=np.array(a[:9],float).reshape(3,3),np.array(a[9:],float)
    return order,ops
def match(q):
    k=q['pdb'];mono=q['kind']=='monomer_rna';fam=(MON if mono else FAMILY).get(k)
    info={t:q[t] for t in ('tag','index','kind','pdb','ordinal1','source_sha','chains','chain_types','n_rna')}
    info.update(family=fam,total=q.get('total',q['n_rna']),n_protein=q.get('n_protein',0))
    if not fam:return dict(info,status='out_of_scope' if info['total']<=350 else 'over_350')
    b,day,h=public(k);assert q['source_sha']==h and day==q['ordinal1']
    order,ops=operators(b);ent0=dict(rows(b,'struct_asym','id entity_id'));pol=polymer(b)
    chains=q['chains'];ent={h:ent0[h] for h in chains};d,ndup=coords(b,chains);canon0=canon(b,ent)
    info.update(protein='',rna='',n_polymer_chains=sum(ent0[h] in pol for h,o in order),alt_sites=ndup)
    info['extra_chains']=sorted({h for h,o in order if ent0[h] in pol}-set(chains))
    info['ops']={h:[o for a,o in order if a==h] for h in chains}
    if any(pol[ent[h]][0]!=('polyribonucleotide' if tag=='rna' else 'polypeptide(L)') for tag,h in zip(q['chain_types'],chains)):return dict(info,status='hybrid_or_mismatched_polymer')
    if any(len(v)!=1 or v[0] not in ops for v in info['ops'].values()):return dict(info,status='assembly_map')
    obs={};spec={};mods=[];errors=[];badlinks=[];closed=False;miss={};positions={};full={}
    for tag,h in zip(q['chain_types'],chains):
        eid=ent[h];kind,s=pol[eid];assert kind==('polyribonucleotide' if tag=='rna' else 'polypeptide(L)')
        info[tag]=s;spec[tag]=h
        ref=canon0[eid]
        if len(ref)!=len(s) or [i for i,c in ref]!=list(range(1,len(s)+1)):errors.append('microheterogeneity')
        for i,c in ref:
            if c not in (OKRNA if tag=='rna' else OKPRO):mods.append([h,i,c])
            elif s[i-1]!=(c if tag=='rna' else seq1(c)):errors.append('sequence')
        rot,vec=ops[info['ops'][h][0]]
        a={t:rot@v+vec for t,(v,c) in d[h].items()};full[h]=a
        anchor="C1'" if tag=='rna' else 'CA';seen=[i for i in range(1,len(s)+1) if (i,anchor) in a]
        obs[tag]=len(seen);miss[tag]=[i for i in range(1,len(s)+1) if i not in seen]
        if tag=='rna':
            for i in range(1,len(s)):
                if (i,"O3'") in a and (i+1,'P') in a:
                    link=np.linalg.norm(a[i,"O3'"]-a[i+1,'P'])
                    if not 1.3<=link<=2:badlinks.append([i,link])
            if (len(s),"O3'") in a and (1,'P') in a:closed=np.linalg.norm(a[len(s),"O3'"]-a[1,'P'])<2.1
        positions[tag]=np.array([a[i,anchor] for i in seen])
        info[tag+'_anchor_rank']=np.linalg.matrix_rank(positions[tag]-positions[tag].mean(0)) if seen else 0
    info.update(c1=obs['rna'],ca=obs.get('protein',0),missing=miss,mods=mods,closed=closed,badlinks=badlinks)
    assert len(info['rna'])==q['n_rna'] and len(info['protein'])==q.get('n_protein',0)
    if not mono:
        path=check(RNP/(q['tag']+'.cif'),q['ref_sha'])
        v=gemmi.cif.read_file(str(path)).sole_block()
        pol2=polymer(v);d1,_=coords(v,set(['A','B']))
        names={h:e for h,e in rows(v,'atom_site','label_asym_id label_entity_id')};assert len(names)==2
        info['ref_sha']=q['ref_sha'];info['local_chains']={}
        mismatch=0;kept=0;maxerr=0;missing=0
        for tag,h in spec.items():
            local,=[a for a,e in names.items() if pol2[e]==pol[ent[h]]]
            info['local_chains'][tag]=local
            for t,(pos,c) in d1[local].items():
                if t not in full[h]:mismatch+=1;continue
                if c!=d[h][t][1]:mismatch+=1
                delta=float(np.linalg.norm(pos-full[h][t]))
                maxerr=max(maxerr,delta);kept+=1
            missing+=len(set(full[h])-set(d1[local]))
        ar,ap=[list(full[spec[z]].items()) for z in ('rna','protein')]
        dist=cdist(np.array([v for t,v in ar]),np.array([v for t,v in ap]))
        ii,jj=np.where(dist<5)
        info.update(min_RP=float(dist.min()),RP5=len(ii),RP_res=len({(ar[i][0][0],ap[j][0][0]) for i,j in zip(ii,jj)}),
                    mismatch=mismatch,omitted=missing,verified_atoms=kept,max_A=maxerr)
        if mismatch or maxerr>.002 or not kept:errors.append('reference')
        if len(ii)==0:errors.append('no_contact')
    info['errors']=errors
    old=frozen_refs();seq=info['rna']
    info['same_pdb']=sorted(x for x in old if x[:4]==k)
    info['same_rna']=sorted(x for x in old if seq in old[x].split(','))
    words=lambda s:{s[i:i+20] for i in range(len(s)-19)}
    info['common20']=sorted(x for x in old if any(words(seq)&words(z) for z in old[x].split(',')))
    return dict(info,status='review')
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as p:results=list(p.map(match,load(D/'fb_screen.json')))
    for r in results:
        if r['status']!='review':continue
        print(r['index'],r['pdb'],r['family'],f"{r['c1']}/{r['n_rna']}",f"{r['ca']}/{r['n_protein']}",'poly',r['n_polymer_chains'],'alt',r['alt_sites'],'mods',str(r['mods'])[:54],r['closed'],len(r['badlinks']),'RP',r.get('RP_res'),r.get('mismatch'),r.get('omitted'),r.get('max_A'),r['errors'],r['same_pdb'],r['common20'])
    put(D/'fb_detail.json',results);table(D/'fb_detail.tsv',results)
