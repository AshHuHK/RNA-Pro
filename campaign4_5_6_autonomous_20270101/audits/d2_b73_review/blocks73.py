"""Sequence and chemical leakage graphs, with sensitivity to conservative title-family groupings."""
from samples73 import *
import edlib
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations,product
# Conservative cross-family flags from structure titles, polymer metadata and primary citation titles.
# Never use these labels as inputs to a scoring model.
atlas={
 'streptomycin':'1NTA','cobalamin':'1DDY 1ET4','adenine_guanine':'1Y26 2B57 2EES 2EET 2EEU 2EEV 2EEW 2G9C 3G4M 3GAO 3GER 3GES 3GOT 3LA5 3RKF 4FE5 4FEJ 4FEL 4FEN 4FEO 4FEP 4LX5 4LX6 4TZX 4TZY 4XNR 5SWE 6UBU 6UC7 6UC8 6UC9 6VWV',
 'decoding_site':'1ZZ5 2A04 2F4S 2F4U 2OE5 2OE8 2PWT 3S4P 4F8U 4F8V 4PDQ 5Z1I 6JBF 7EDL',
 'TPP':'2CKY 2HOO 3D2G 3D2V 3D2X 7TD7',
 'SAM_I_IV':'2GIS 2YDH 3GX2 3GX3 3GX5 3GX6 3GX7 3IQN 3IQR 3V7E 4AOB 4B5R 4L81 5FK1 5FK2 5FK3 5FK6 5FKD 5FKE 5FKF 5FKG 5FKH',
 'SAM_VI':'6LAS 6LAX','lysine':'3D0U 4ERJ','deoxyguanosine':'3DS7 8KHH','tetracycline':'3EGZ 8T5O',
 'preQ':'3GCA 3Q50 6VUI 7E9I','telomeric_G4':'3MIJ','metal_cylinder':'4JIY','THF':'4LVW 4LVX 4LVZ 4LW0 6Q57',
 'ZTP':'4XW7 4XWF 4ZNP 9BZC','yybP':'4Y1I 4Y1J 4Y1M','Corn':'5BJP','glutamine_I':'5DDP 5DDQ 5DDR',
 'glutamine_II':'6QN3','hydroxytryptophan':'5KPY','Spinach_Broccoli':'5OB3 7L0Z 8K7W',
 'RNA_template':'5VCF 5VCI 6AZ4','Mango':'6C63 6C65 6E8S 6E8U 6UP0 8U5J','CAG_repeat':'6QIR 6QIS 6QIV',
 'NAD':'6TB7 6TF1 6TFG 7D7V 7D7X 7D7Y 7D7Z 7D81 7D82 8HB8','trna':'1TFW 2DR8 2DRA 2DVI 2ZH6 2ZHA 3AKZ 3OV7 3OVA 4WC2',
 'RNase_III':'4M2Z 4M30','polyA':'2Q66','rRNA_L1':'3U56 5NPM','DIR2s':'6DB8',
 'Pepper':'7EOI','xanthine':'8Q6N','theophylline':'8D28','fluoroquinolone':'7FHI','ACG_AUA':'8ZNQ',
 'flavin':'7RWR','RhoBAST':'9BUN','methyltransferase':'7V9E','Clivia':'8HZD','group_II_intron':'8RUJ','SAMURI':'9FN2'}
fam={k:g for g,s in atlas.items() for k in s.split()}
assert len(fam)==sum(len(s.split()) for s in atlas.values())
# Keep three specific chemical/experimental ambiguities outside the conservative core.
caution={'MLI':'malonate','NPM':'metal_assembly','GTP':'terminal_or_second_ligand_review'}
def holdouts():
    base=B69/'assembly_candidates'
    r={}
    for group,file,h in [('W0',U/'lig_b43_review/w0_inputs.tsv','c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'),
       ('C4',E/'lig_w2_confirm_v1def/confirm_inputs.tsv','84f7ac83dafc5f11da2a46df343ca8a908e88f84600e002b1a2faccb32e054fc'),
       ('X4',U/'lig_w3_audit/eligible.tsv','1e2a6b9d572430a18d09e7fef814777e9b73f17571d494efce52427d4425d6ec')]:
        for t in read(check(file,h)):
            if not t.get('protein'):r[t['id']]=(group,t['seq'].split(','),[t['ccd']])
    for t,q in zip(read(check(base/'new_blind_panel.tsv','03a5ed957de1195d2a9e7ae4928658a0ec4a468be0ce97ef85fecd3326ef9f5a')),
                   read(check(base/'review.tsv','c42a88f981fcd2b1599c78163e4d86d467b7e4c0a063f355622742501ef16eb4')),strict=True):
        seq=[''.join({'1MA':'A','GDP':'G','A1IEA':'A'}.get(c,c) for c in w) for w in json.loads(t['rna_ccd'])]
        r[q['id']]=('R4',seq,list(set(json.loads(t['ligand_ccd']))))
    assert len(r)==20 and all(chem[c]['held'] for _,_,codes in r.values() for c in codes)
    return r
def record(k,g,seqs,codes,fa=None):
    seqs=set(seqs);codes=set(codes)
    return dict(group=g,id=k,seq=seqs,w=set.union(*(kmers(s) for s in seqs)),fam=fa or fam.get(k,''),ccd=codes,
               smiles=set(chem[c]['smiles'] for c in codes),ring=set(chem[c]['generic'] for c in codes)-{''},
               scaffold=set(chem[c]['scaffold'] for c in codes)-{''})
@lru_cache(None)
def near(a,b):
    s,t=sorted([a,b],key=len);n=len(s);m=len(t)
    global80=n*5>=4*m and edlib.align(s,t,mode='NW',task='distance',k=m//5)['editDistance']>=0
    local80=n>=20 and edlib.align(s,t,mode='HW',task='distance',k=n//5)['editDistance']>=0
    return global80,local80
def edge(u,v):
    flags={k for k in ['seq','w','ccd','smiles','ring','scaffold'] if u[k]&v[k]}
    if u['fam'] and u['fam']==v['fam']:flags.add('fam')
    for a,b in product(u['seq'],v['seq']):
        gl,lo=near(a,b)
        if gl:flags.add('global80')
        if lo:flags.add('local80')
    return flags
RNA={'seq','w','global80','local80','fam'}
LIG={'ccd','smiles','ring'}
def parts(ids,edges,fields):
    root={k:k for k in ids}
    def who(x):
        if root[x]!=x:root[x]=who(root[x])
        return root[x]
    for (k,j),v in edges.items():
        if k in root and j in root and v&fields:
            a,b=sorted([who(k),who(j)])
            root[b]=a
    groups=defaultdict(set)
    for k in ids:groups[who(k)].add(k)
    return dict(groups)
def size(t):
    vals=list(map(len,t.values()))
    return dict(n=sum(vals),blocks=len(vals),largest=max(vals,default=0),n_eff=sum(vals)**2/sum(v*v for v in vals) if vals else 0)
def evidence(records,pre,post,edges,group):
    full=pre|post;ev=[];slices=[]
    keys={'pdb':set(),'exact':{'seq'},'20mer':{'seq','w'},'sequence':RNA-{'fam'},'family':RNA,'ccd':{'ccd'},'scaffold':{'scaffold','ccd','smiles'},'generic':LIG,'joint':RNA|LIG}
    observed=set(pre)
    for label,f in keys.items():
        blocks=parts(full,edges,f)
        bad=set().union(*(v for v in blocks.values() if v&post))
        left=pre-bad
        vals=size(parts(left,edges,f))
        cent={'group':group,'stage':label,'start':len(pre),'excluded':len(pre&bad),**vals}
        cent.update(families=len(parts(left,edges,RNA)),distinct_seqs=len(set().union(*(records[k]['seq'] for k in left))),
                    ligand_ids=len(set().union(*(records[k]['ccd'] for k in left))),n_scaffolds=len(set().union(*(records[k]['ring'] for k in left))))
        ev.append(cent)
        if label in ['family','joint']:
            for head,t in blocks.items():
                if t&pre:slices.append(dict(group=group,stage=label,head=head,n=len(t&pre),held=sorted(t&post),
                               families=sorted(set(records[i]['fam'] for i in t)),pre=sorted(t&pre)))
    return ev,slices
def build():
    items=load(D/'assemblies.json')
    cs=defaultdict(set)
    for t in load(D/'copies.json'):cs[t['id']].add(t['ccd'])
    data=holdouts();post=set(data);bad={}
    for t in items:
        if not t.get('strict'):continue
        k=t['id'];b,ent,ra,p,l,ops=view(k)
        assert k in fam,k
        assert set(code for a,op,code in l)==cs[k]
        data[k]=t['group'],[s for a,j,s in ra],cs[k]
        bad[k]=sorted(caution[c] for c in cs[k] if c in caution)
    rec={k:record(k,*v) for k,v in data.items()}
    return rec,post,bad
def report():
    rec,post,bad=build()
    edges={(k,h):e for k,h in combinations(sorted(rec),2) if (e:=edge(rec[k],rec[h]))}
    pre=set(rec)-post
    hist=[dict(k=k,g=rec[k]['group'],family=rec[k]['fam'],ccd=rec[k]['ccd'],nchains=len(rec[k]['seq']),
            hashes=sorted(hashlib.sha256(s.encode()).hexdigest() for s in rec[k]['seq']),caution=bad.get(k,[])) for k in sorted(rec)]
    table(D/'groups.tsv',hist)
    table(D/'relations.tsv',[dict(i=i,j=j,tags=sorted(e)) for (i,j),e in edges.items()])
    rows=[];components=[]
    for name in ('pure','rnp','both'):
        b={k for k in pre if rec[k]['group']==name or name=='both'}
        for title,sub in [(name,b),(name+'_core',{k for k in b if not bad[k]})]:
            zs,ch=evidence(rec,sub,post,edges,title)
            rows.extend(zs);components.extend(ch)
            print(title,[(z['stage'],z['n'],z['blocks'],round(z['n_eff'],2)) for z in zs if z['stage'] in ('pdb','20mer','family','joint')])
    table(D/'capacity.tsv',rows);table(D/'components.tsv',components)
if __name__=='__main__':report()
