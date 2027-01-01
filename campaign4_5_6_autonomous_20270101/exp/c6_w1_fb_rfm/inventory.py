import sys
sys.path.insert(0,'../../audits/hp3_w1_audit')
from fold import *
root=Path.cwd()
assert root.name=='c6_w1_fb_rfm' and not (root/'SHA256SUMS').exists()
def out(p,r):
    with (root/p).open('x') as f:f.write(dump(r)+'\n')
def tab(p,rs):
    with (root/p).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for r in rs:w.writerow({k:dump(v) if isinstance(v,(dict,list,set)) else v for k,v in r.items()})
def inventory():
    screen=[z for z in load(D/'fb_screen.json') if z['kind']=='monomer_rna']
    csvs=read(check(FB/'monomer_rna.csv','28855ddc99367041a3080aafbc010bf4e3238d6b0d3f1bc3048f7a74dac2db7c'),',')
    assert len(csvs)==len(screen)==15
    cases=[];inputs=[]
    for idx,(r,z) in enumerate(zip(csvs,screen),1):
        k,asm=r['pdb_id'].upper().split('-')
        assert k==z['pdb'] and asm=='ASSEMBLY1' and r['chain_id']=='A'
        b,day,h=public(k)
        assert h==z['source_sha'] and z['ordinal1']==day
        order,ops=operators(b);ent=dict(rows(b,'struct_asym','id entity_id'));pol=polymer(b)
        poly=[(a,o) for a,o in order if ent[a] in pol]
        assert poly==[('A','1')] and np.array_equal(ops['1'][0],np.eye(3)) and not ops['1'][1].any()
        typ,s=pol[ent['A']];assert typ=='polyribonucleotide' and len(s)==z['n_rna']
        d,na=coords(b,{'A'});a=d['A']
        miss=[i for i in range(1,len(s)+1) if (i,"C1'") not in a]
        detail=canon(b,{'A':ent['A']})[ent['A']]
        assert [i for i,c in detail]==list(range(1,len(s)+1))
        mods=[[i,c] for i,c in detail if c not in OKRNA]
        assert all(c==s[i-1] for i,c in detail if c in OKRNA)
        links=[]
        for i in range(1,len(s)):
            if (i,"O3'") not in a or (i+1,'P') not in a:links.append([i,'missing'])
            else:
                l=np.linalg.norm(a[i,"O3'"][0]-a[i+1,'P'][0])
                if not 1.3<=l<=2:links.append([i,float(l)])
        ad=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
        env=sorted({ad[ent[h]] for h,o in order if ent[h] in ad}-{'HOH'})
        scope='exclude' if k not in MON else 'incomplete' if miss or links else 'standard' if not mods else 'terminal_GTP' if mods==[[1,'GTP']] and s[0]=='G' else 'mod'
        name=''
        if scope in ['standard','terminal_GTP']:
            name='fb%02d'%(len(inputs)+1)
            inputs.append(dict(name=name,sequences=[dict(rnaSequence=dict(count=1,sequence=s))]))
        cases.append(dict(idx=idx,pdb=k,ordinal1=day,assembly1=poly,L=len(s),missing=miss,mods=mods,links=links,alt=na,context=env,family=MON.get(k,'excluded'),scope=scope,name=name,cif=h))
        print(k,day,len(s),scope,miss,mods,links,env,name)
    tab('inventory.tsv',cases);out('inventory.json',cases);out('foldbench_inputs.json',inputs)
if __name__=='__main__':inventory()
