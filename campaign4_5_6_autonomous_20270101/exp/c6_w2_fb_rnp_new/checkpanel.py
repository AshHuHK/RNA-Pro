from preview import *
def assess(r):
 k=r['pdb'];b,day,h=public(k)
 FAMILY[k]=k;v=match(r)
 if v['status']!='review':return
 spec=r['chains'];rc=spec[r['chain_types'].index('rna')];pc=spec[r['chain_types'].index('protein')]
 xyz,nalt=coords(b,[rc,pc]);q=xyz[pc];p=xyz[rc]
 gaps=set(v['missing']['protein']);border={u for i in gaps for u in [i-1,i+1] if 1<=u<=len(v['protein']) and u not in gaps}
 ds={i:min(np.linalg.norm(u-y) for (j,a),(u,_) in q.items() for (y,_) in p.values() if i==j and a=='CA') for i in border}
 touch=cKDTree([x for x,c in p.values()])
 close={i for (i,a),(pt,c) in q.items() if touch.query(pt)[0]<5}
 few=sorted(i for i in close if not all((i,t) in q for t in ('N','CA','C','O')))
 want=load(U/'b06_p0_and_kernel_audit/ccd.json')['atoms']
 bases={c:{a for pair in want[c] for a in pair if "'" not in a and not a.startswith(('P','OP'))} for c in OKRNA}
 bad=[i for i,c in enumerate(v['rna'],1) if c not in OKRNA or not all((i,a) in p for a in bases[c])]
 return dict(k=k,i=r['index'],p=v['protein'],rq=v['rna'],close=len(close),few=few,missingR=v['missing']['rna'],bad=bad,border=sorted((i,round(d,1)) for i,d in ds.items()),badlinks=len(v['badlinks']),closed=v['closed'],mods=v['mods'],nalt=nalt)
if __name__=='__main__':
 prev={r['id']:r['protein'] for r in read(D/'foldbench_w2_manifest.tsv') if r['panel']=='RNP'}
 with ProcessPoolExecutor(4) as pool:rs=list(filter(bool,pool.map(assess,[r for r in load(D/'fb_screen.json') if r['kind']=='interface_protein_rna' and r['index'] in [1,2,3,10,13,36,54,57,61]])))
 for x in rs:
  p=x['p']
  ma=max((identity(p,y),o) for o,y in prev.items())
  print(x['k'],len(p),len(x['rq']),set(x['rq'])-OKRNA,'RNA miss',x['bad'],x['missingR'],'CA border',x['border'],'badlinks',x['badlinks'],'contact residues',x['close'],x['few'],'max',ma,'alts',x['nalt'])
  if x['k'] not in ['9C68']:prev[x['k']]=p
