"""Strict trainable X-ray site screen and explicit reason log. Counts per complex, not copies."""
from base import *
guard()
graphs=json.load(open(D/'chem/ccd.json'))
assert sha(D/'chem/ccd.json')=='d5404aae2255423f06e9997bdbd3ff1a24457aa841d344938cbb2323d7dd49a3'
def criteria(c):
    q=graphs[c]
    if not q['ok']:return 'invalid_graph'
    if not q['organic']:return 'not_organic6'
    if q['additive']:return 'additive'
    if 'polyamine' in q['review'] or 'other_element' in q['review'] or c in ('IPH','IHP'):return 'ambiguous'
    return ''
def counts():
    v=read('census.tsv')
    trial=[]
    for s in ('RNA','RNP','mixed'):
        r=[a for a in v if a['stream']==s]
        for stage in ('ccd','organic6','nonadditive','strict','inscope'):
            def allow(c):
                g=graphs[c]
                return stage=='ccd' or (g['ok'] and g['organic'] and (stage=='organic6' or
                    (not g['additive'] and (stage=='nonadditive' or not criteria(c)))))
            pool=[[c for c in a['ccd'].split(',') if c and allow(c)] for a in r if stage!='inscope' or a['outscope']=='0']
            trial.append(dict(stream=s,stage=stage,pdb=sum(map(bool,pool)),nccd=len(set(itertools.chain.from_iterable(pool)))))
    table('broad.tsv',trial)
def lig(l):
    c=l['ccd'];g=graphs[c];fail=criteria(c)
    names=json.loads(l['atomnames']);el=json.loads(l['elements'])
    if not fail:
        if int(l['linked']):fail='linked'
        elif int(l['correct'])!=1 or len(names)!=len(set(names)) or dict(zip(names,el))!={a:b.upper() for a,b in zip(g['names'],g['elements'])}:fail='atom_mask'
        elif int(l['alt']) or not int(l['full']):fail='alternate_or_occupancy'
        elif min(float(l['rna_min']),float(l['protein_min'] or 'inf'))<1.8:fail='polymer_overlap'
        elif not int(l['nc']):fail='no_contact'
        elif int(l['contact_missing_c1']):fail='incomplete_contact'
    return dict(**l,review=','.join(g['review']),fail=fail)
def main():
    counts()
    L=collections.defaultdict(list)
    ls=[lig(r) for r in read('ligands.tsv')]
    table('site_audit.tsv',ls)
    for r in ls:L[r['id']].append(r)
    rec=[]
    for r in read('assembly.tsv'):
        if r['stage']!='resolved':continue
        sites=[z for z in L[r['id']] if criteria(z['ccd'])=='']
        if not sites:continue
        c=sorted({z['ccd'] for z in sites})
        flags=[]
        if r['method']!='X-RAY DIFFRACTION':flags.append('method')
        if not r['res'] or not 0<float(r['res'])<=3:flags.append('resolution')
        if r['unresolved']:flags.append('other_entity')
        if r['mods'] or set(r['seq'])-set('ACGU,') or r['seq_matches']!='1':flags.append('modified')
        if int(r['n_nt'])<10 or int(r['n_nt'])>400:flags.append('length')
        if int(r['n_c1'])*10<int(r['n_nt'])*9:flags.append('coverage')
        if len(c)>1:flags.append('mixed_ligands')
        for m in ('linked','atom_mask','alternate_or_occupancy','polymer_overlap','no_contact','incomplete_contact'):
            if any(z['fail']==m for z in sites):flags.append(m)
        ncontacts=sum(int(z['nc'] or 0)>0 for z in sites)
        if not flags and ncontacts!=len(sites):raise ValueError('contact')
        rec.append(dict(id=r['id'],stream=r['stream'],date=r['date'],method=r['method'],res=r['res'],
            n_rna=r['n_rna'],n_nt=r['n_nt'],n_c1=r['n_c1'],n_alt=r['n_alt'],mods=r['mods'],seq=r['seq'],
            ccd=','.join(c),copies=len(sites),contact_copies=ncontacts,
            min_residues=min(int(z['nres'] or 0) for z in sites),min_contacts=min(int(z['nc'] or 0) for z in sites),
            review=','.join(sorted({q['review'] for q in sites if q['review']})),fail=','.join(flags),
            primary=flags[0] if flags else 'keep',doi=r['doi'],title=r['title'],citation=r['citation']))
    table('quality.tsv',rec)
    for k in ['RNA','RNP']:
        g=[r for r in rec if r['stream']==k]
        print(k,'n',len(g),'any distance contact',sum(r['contact_copies']>0 for r in g),'first drop',collections.Counter(r['primary'] for r in g))
        kept=[r for r in g if not r['fail']]
        print('kept',len(kept),collections.Counter(r['ccd'] for r in kept))
        print('doi',len(set(r['doi'] for r in kept)))
if __name__=='__main__':main()
