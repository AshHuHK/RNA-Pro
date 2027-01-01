from checkpanel import *
import itertools
O=Path.cwd()
assert O.name=='c6_w2_fb_rnp_new' and not (O/'SHA256SUMS').exists()
def output(p,z):
 with (O/p).open('x') as f:f.write(dump(z)+'\n')
def tab(p,rr):
 with (O/p).open('x') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for t in rr for k in t)),delimiter='\t',lineterminator='\n')
  w.writeheader()
  for r in rr:w.writerow({k:dump(v) if isinstance(v,(list,dict,set)) else v for k,v in r.items()})
panel={10:('8GXB','U1A'),36:('9AUR','Fab_BL3-6_heavy'),54:('7YGL','Sso2081'),1:('8JOZ','CmoM'),51:('8P7B','METTL6'),61:('8SJ7','FBF-2')}
mother={'GTP':'G','A2M':'A','A23':'A','4SU':'U','OMG':'G','OMU':'U','H2U':'U','OMC':'C','CM0':'U','ZJS':'A','5MU':'U','PSU':'U','4AC':'C','M2G':'G','JMH':'C','6IA':'A','5MC':'C','1MA':'A'}
def case(r):
 stop();k=r['pdb'];key,family=panel[r['index']];assert k==key
 b,day,h=public(k);FAMILY[k]=family;v=match(r)
 assert v['status']=='review' and not (v['errors'] or v['badlinks'] or v['closed'] or v['same_pdb'])
 assert v['RP_res']>=10 and v['mismatch']==v['omitted']==v['max_A']==0
 assert r['assembly']=='1' and v['ordinal1']==day and h==r['source_sha']
 rc=r['chains'][r['chain_types'].index('rna')];pc=r['chains'][r['chain_types'].index('protein')]
 xyz,nalt=coords(b,[rc,pc]);q=xyz[pc];p=xyz[rc]
 seq=list(v['rna'])
 for c,i,tag in v['mods']:
  assert c==rc and seq[i-1] in (mother[tag],'X','N')
  seq[i-1]=mother[tag]
 seq=''.join(seq);prot=v['protein']
 assert set(seq)<=OKRNA and set(prot)<=set('ACDEFGHIKLMNPQRSTVWY')
 gaps=set(v['missing']['protein']);border={u for i in gaps for u in [i-1,i+1] if 1<=u<=len(prot) and u not in gaps}
 touch=cKDTree([x for x,c in p.values()]);ds={i:float(touch.query(q[i,'CA'][0])[0]) for i in border}
 assert min(ds.values(),default=99.)>10.
 close={i for (i,a),(pt,c) in q.items() if touch.query(pt)[0]<5}
 assert all((i,t) in q for i in close for t in ('N','CA','C','O'))
 seen=[i for i in range(1,len(seq)+1) if (i,"C1'") in p]
 assert v['missing']['rna']==([84,85] if k=='8P7B' else [])
 assert all((i,"O3'") in p and (i+1,'P') in p for i in seen[:-1])
 tree=cKDTree([x for x,c in q.values()])
 tail=float(min(tree.query(x)[0] for (i,a),(x,c) in p.items() if i==max(seen)))
 if k=='8P7B':assert tail>10.
 z=dict(id=k,idx=r['index'],family=family,length=r['total'],stratum='compact' if r['total']<=350 else 'long',ordinal1=day,
  source_sha=h,tag=r['tag'],ref_sha=r['ref_sha'],pc=pc,rc=rc,local=v['local_chains'],ca=v['ca'],c1=v['c1'],mi=v['missing'],mods=v['mods'],alt=nalt,prot_border=ds,tail_min=tail,RP5=v['RP5'],RP_res=v['RP_res'],contact_positions=sorted(close),protein=prot,seq=seq)
 return z
if __name__=='__main__':
 check(FB/'interface_protein_rna.csv','96a990845ab979238c1ce884d2b4f17d5afa12802c28f7ff41ca3c94705bb5e6')
 rem={r['index']:r for r in load(D/'fb_screen.json') if r['kind']=='interface_protein_rna'}
 assert len(rem)==70 and sum(r['total']<=350 for r in rem.values())==35
 with ProcessPoolExecutor(4) as pool:cases=list(pool.map(case,[rem[j] for j in panel]))
 old={r['id']:r for r in read(D/'foldbench_w2_manifest.tsv') if r['panel']=='RNP'}
 assert len(old)==6
 summary=[];inputs=[]
 for i,v in enumerate(cases,1):
  v['name']=name='rx%02d'%i
  for o,u in old.items():
   ident=identity(v['protein'],u['protein']);assert ident<=.25 and v['family']!=u['family']
   summary.append(dict(id=v['id'],other=o,global_identity=ident,same_annotation=False,other_type='new' if 'idx' in u else 'old'))
  old[v['id']]=v
  print(name,v['id'],v['length'],v['RP_res'],v['family'],v['mi']['rna'])
  inputs.append(dict(name=name,sequences=[dict(proteinChain=dict(count=1,sequence=v['protein'])),dict(rnaSequence=dict(count=1,sequence=v['seq']))]))
 assert len(summary)==51;print('max',max(z['global_identity'] for z in summary))
 tab('panel.tsv',cases);output('panel.json',cases);tab('identity.tsv',summary);output('fb_rnp_exp_inputs.json',inputs)
