from base import *
guard()
g=read('census.tsv')
q=read('quality.tsv')
old=read('classified.tsv')
a=read('assembly.tsv')
t=read('train.tsv')
d=read('internal_dev.tsv')
prows=read('panel_pairs.tsv')
print('raw calendar',len(g),'parsed compact',sum(r['status'] in ('audited','other') for r in g),'parser failures',sum(r['status']=='calendar_or_cif' for r in g))
for s in ('RNA','RNP'):
 v=[r for r in q if r['stream']==s]
 print(s,'cohort',len(v),len({c for r in v for c in r['ccd'].split(',')}),'contact',sum(int(r['contact_copies'])>0 for r in v))
 print(s,'raw GLY',sum('GLY' in r['ccd'].split(',') for r in g if r['stream']==s))
 print(s,'bypass scope',sum(r['stage']=='outside_scope' for r in a if r['stream']==s))
 for stage,z in [('clean',[r for r in old if not r['caution']]),('isolated',t+d),('train',t),('internal_dev',d)]:
    u=[r for r in z if r['stream']==s]
    print(s,stage,len(u),'distinct structures',len(set(r['sha256'] for r in u)),'seq',len({r['seq'] for r in u}),'blocks',len({r['block'] for r in u}),'outside generic',sum(bool(r['same_generic']) for r in u))
    if stage!='clean':
        print('peak id NW HW',*[max(float(r[k]) for r in prows if r['first'] in {q['id'] for q in u}) for k in ('nw_max','infix_max')])
        print('chains all-short',sum(max(map(len,r['seq'].split(',')))<20 for r in u))
        print('max RNA size',max(int(r['n_nt']) for r in u),'max heavy',max(json.load(open('chem/ccd.json'))[r['ccd']]['n_heavy'] for r in u))
for name,z in [('train',t),('internal_dev',d)]:
 novel=[r for r in z if not r['same_ccd'] and not r['same_murcko'] and not r['same_generic']]
 table(name+'_no_panel_chem.tsv',novel)
 print(name,'novel',len(novel))
for s in ('RNA','RNP'):
 print(s,'classified',collections.Counter(r['partition'] for r in old if r['stream']==s))
 print(s,'classify independent',collections.Counter(r['family'] for r in old if r['stream']==s and not r['caution'] and not r['shared_20'] and r['veto_panel']))
