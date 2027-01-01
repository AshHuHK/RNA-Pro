"""Lock the strict deployment roster and a separate non-deployable set of assembly candidates."""
from base69 import *
from history import pools,related,edlib
from inspect69 import x,ccd
from rdkit import Chem
# Title/entity/primary-citation grouping. Merge nearby classes conservatively.
GROUPS={'preQ1':'6XKN 6XKO 7E9I 7E9E 7REX 8TOZ 8VPV 8YAM 8YAN 8FB3 8FZA',
        'Mango':'8U5J 8U5K 8U5P 8U5T 8U5Z 8U60 8VXX 8VXZ 8VY0 8VY1',
        'ZTP':'9BZC 9BZ1 8VQV 8VVJ','RhoBAST':'9BUN 9DXL','thiM':'7TD7 7TDA 7TDB 7TDC 7TZR 7TZS 7TZT 7TZU',
        'Broccoli':'8K7W 8K85','Xanthine':'8Q6N 9IWF 9IWG',
        '2dG':'8KHH 8KEB 8KED 8Z8Q', 'Beetroot':'8EYU 8EYV 8EYW 8F0N',
        'NAD_II':'8HB8 8HB1 8HB3 8HBA 8I3Z','decoding_loop':'7EDL 7EDM',
        'methyltransferase_ribozyme':'7V9E 7Q7X 7Q7Y 7Q7Z 7Q80 7Q81 7Q82 8ZAU',
        'SAMURI':'9FN2 9FN3','Clivia':'8HZD 8HZE 8HZF 8HZJ 8HZK 8HZL 8HZM',
        'group_II_intron':'8OLS 8OLV 8OLY 8OLZ 8OM0 8RUI 8RUJ 8RUK 8RUM 8RUN',
        'THF_II':'7WI9 7WIB 7WIE 7WIF 7WII 8XZE 8XZL 8XZM 8XZN 8XZO 8XZP 8XZQ 8XZR 8XZW',
        'riboswitch_guanidine_I':'7MLW','polyUG':'7MKT','G2C4':'8QMH','pre_mir_125a':'9J6P'}
family={k:g for g,ids in GROUPS.items() for k in ids.split()}
past={k for l,t in pools()[0].items() if l!='pre' for k in t}
past.update(r['id'][:4] for r in read(check(U/'b03_panel_audit/Post21.tsv','2d4058761ef80db41a2c83bae05e9f7a2ddcc22238df9bdc2ec26ba50f5bb110')))
oldfam={family[k] for k in past if k in family}|{'polyUG'}
broad={'7V9E':'1MA, GUN','8HZD':'GDP, O2I','9FN2':'GDP, A1IEA, SAH','8RUJ':'VTR'}
def screen():
    over=collections.defaultdict(list)
    for h in load(D/'overlap.json'):over[h['id']].append(h)
    reasons=[];tally=collections.Counter()
    for r in load(D/'assemblies.json'):
        k=r['id'];flags=[]
        if r.get('problem'):flags.append(r['problem'])
        if float(r['resolution'])>3:flags.append('resolution_gt3')
        if r['mod'] or r.get('nonACGU'):flags.append('modified_RNA')
        if r['nRNA']!=1 or len(r['organic'])!=1 or r['other']:flags.append('stoichiometry')
        if r['covalent'] or r['rna_cov']:flags.append('covalent_or_modified_polymer')
        for code,yes in [('ligand_mask',not r.get('mask')),('nonorganic',not r.get('carbon')),('frame',not r.get('frame')),
                         ('lattice45',r.get('mates')),('backbone',r.get('badlinks'))]:
            if yes:flags.append(code)
        physical=not flags
        if k in past:flags.append('history_id')
        if any(v for a in over[k] for i,v in a.items() if i.startswith(('W0','C4','X4','FB'))):flags.append('historical_RNA')
        if any(a['ccd_overlap'] for a in over[k]):flags.append('historical_CCD')
        clean=not flags
        if any(a['pre_same'] for a in over[k]):flags.append('pre21_exact')
        if family.get(k) in oldfam:flags.append('historical_family')
        if not flags and not family.get(k):flags.append('family_unresolved')
        reasons.append(dict(id=k,structural_screen=int(physical),before_pre_and_family=int(clean),group=family.get(k,'not_needed'),
                         reasons=flags,primary=int(not flags)))
        tally.update(flags)
    assert len(reasons)==139
    print('structural',sum(row['structural_screen'] for row in reasons),'after benchmark overlap',
          [r['id'] for r in reasons if r['before_pre_and_family']],'strict',[r['id'] for r in reasons if r['primary']])
    assert not any(r['primary'] for r in reasons)
    return reasons
def assemble():
    history=load(D/'assemblies.json');graphs=load(D/'ccd_checks.json');release=load(D/'assess.json')
    inputs=[];checks=[];prior=[];use={}
    for k in sorted(broad):
        b=cif(k);meta=next(t for t in release if t['id']==k)
        check(path(k),meta['sha'])
        r=next(v for v in history if v['id']==k);ent,pol,lig=x.composition(b)
        assert not r['other'] and not r['badlinks'] and not r['mates'] and r['frame'] and r['carbon'] and r['mask']
        assert not r['covalent'] and len(set(r['organic']))==1 and family[k] not in oldfam and k not in past
        code=r['organic'][0];g=graphs[code]
        assert not g['prior'] and g['ref_type']=='rdkit' and g['scaffold'] and len(g['names'])==len(ccd(code))
        assert {n:e.upper() for n,e in zip(g['names'],g['elements'],strict=True)}==ccd(code)
        assert Chem.Mol(bytes.fromhex(g['graph'])).GetNumConformers()==0
        assert not any(g['scaffold']==t['scaffold'] for t in use.values())
        use[code]=g
        refs=set();copies=[];chains=[];norm=[]
        for name in r['rna']:
            chain=name.split('@')[0];entity=ent[chain];sequence=pol[entity][1]
            ccd_seq=[(int(i),s) for e,i,s in cat(b,'entity_poly_seq','entity_id num mon_id') if e==entity]
            assert [i for i,s in ccd_seq]==list(range(1,len(sequence)+1))
            ids=[s for i,s in ccd_seq]
            assert all(ccd(s) for s in set(ids)-set('ACGU'))
            seq=''.join({'1MA':'A','A1IEA':'A','GDP':'G'}.get(s,s) for s in ids)
            assert len(seq)==len(sequence) and set(seq)<=set('ACGU') and all(a==b or a=='X' for a,b in zip(sequence,seq))
            for test in [seq,sequence]:
                joined=related(test)
                assert not any(v for tag,v in joined.items() if tag!='pre_20'),(k,joined)
                refs.update(joined['pre_20'])
            copies.append(ids);chains.append(chain);norm.append(seq)
        maximum=0.;shared=0
        for other,v,kind in prior:
            assert family[k]!=kind
            for seq in norm:
                shared+=len(words(seq)&words(v))
                maximum=max(maximum,1-edlib.align(seq,v,mode='NW',task='distance')['editDistance']/max(len(seq),len(v)))
        assert shared==0 and maximum<.8
        prior.extend((k,seq,family[k]) for seq in set(norm))
        assembly=x.assembly(b)[0]
        assert set(chains)=={ch for ch,j in assembly if ent[ch] in pol}
        assert r['organic']==[lig[ent[ch]] for ch,j in assembly if lig.get(ent[ch])==code]
        inputs.append(dict(rna_ccd=copies,ligand_ccd=r['organic']))
        checks.append(dict(row=len(inputs),id=k,release=date(k),assembly=1,op=assembly,family=family[k],resolution=r['resolution'],
               modifications=r['mod'],RNA=r['nRNA'],ligands=len(r['organic']),ccd=code,heavy=[q['expected'] for q in r['details']],
               full_occupancy=r['mask'],missing_C1=r['missingC1'],pre_shared20_entries=len(refs),prior_max_similarity=maximum,shared20=shared,
               source_sha=meta['sha'],title=meta['title'],citation=cat(b,'citation','title')[0][0],disposition='not_primary'))
    assert len(inputs)==4
    return inputs,checks,use
if __name__=='__main__':
    rows=screen();inputs,checks,use=assemble()
    print([(r['id'],r['family'],r['shared20'],r['pre_shared20_entries']) for r in checks])
    cols=['rna_ccd','ligand_ccd']
    table(D/'new_blind_panel.tsv',[],cols)
    table(D/'eligibility.tsv',rows)
    alt=D/'assembly_candidates'
    table(alt/'new_blind_panel.tsv',inputs,cols)
    table(alt/'review.tsv',checks)
    put(alt/'frozen_ccd.json',use)
    put(D/'release_gate.json',dict(deployable=False,n_primary=0,n_required=4,n_conditional=4,reason='No new family clears all preregistered criteria. Secondary assemblies must not be scored as primary.'))
