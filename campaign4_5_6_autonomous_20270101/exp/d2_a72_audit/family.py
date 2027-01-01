"""Manual conservative grouping encoded against the local metadata only."""
from base import *
assert sha(D/'quality.tsv')=='91e87fd01d3b262633f85e87e4fe9c1568913e6d5571b7120ff4aef23e46cde8'
# Index by first occurrence of each (stream, DOI or unique PDB) in sorted quality pass.
mapping={
 'tRNA': [0,1,2,6,7,9,10,11,12,13,20,21,22,34,35,38,39,40,41,54,68,80,84,88,95,116,123],
 'decoding':[3,4,5,15,16,18,24,25,26,30,31,32,57,59,63,66,69,77,78,99,100,109],
 'streptomycin_apt':[8],
 'purine':[14,17,23,27,36,44,47,51,56,64,65,75,79,81,91,96,115,120],
 'thiamine':[19,29,43],
 'SAM_clan':[28,33,37,49,50,58,60,61,70,90,110],
 'lysine':[42,62],
 'tetracycline':[45],
 'flavin':[46,87,93,102,107],
 'preQ':[48,55,119],
 'telomeric_G4':[52],
 'SAH':[53],
 'three_way_junction':[67],
 'THF':[71,72,73,74,111],
 'dsRNA':[76,92,98],
 'ZTP':[82,85],
 'yybP_ykoY':[83,104],
 'Corn':[86],
 'glutamine':[89,113],
 'Spinach':[94,122],
 'hairpin_template':[97],
 'h45':[101],
 'Mango':[103,108,117,118],
 'PRPP':[105],
 'DIR2s':[106],
 'CAG_repeat':[112],
 'NAD':[114,121]}
members=[j for a in mapping.values() for j in a]
assert sorted(members)==list(range(124))
def annotate():
    g=collections.defaultdict(list)
    for r in read('quality.tsv'):
        if r['primary']=='keep':g[(r['stream'],r['doi'] or r['id'])].append(r)
    assert len(g)==124
    for i,((s,k),v) in enumerate(g.items()):
        for r in v:
            r.update(group_number=i,family=next(f for f,n in mapping.items() if i in n))
            yield r
# Over-grouping on purpose. Conservative vetoes design classes as well as close sequence relatives.
veto={'7E9I':'preQ','7TD7':'thiamine','8U5J':'Mango','9BZC':'ZTP','8KHH':'purine',
      '7RWR':'flavin','8T5O':'tetracycline','8HB8':'NAD','8K7W':'Spinach','7EDL':'decoding'}
def reserve(r):
    reasons=[]
    if r['id'] in '1Y26 4LX5 4LX6 4TZX 4TZY 4XNR 5SWE 6VWV 3NPN 3NPQ 4K31 4K32 5C45 5KX9 6BFB 6DN2 6DN3 6Q57'.split():reasons.append('source_caution')
    if r['id'] in '7NQ4 4JIY 5KVJ 6UGJ'.split() or r['family'] in ('yybP_ykoY','hairpin_template'):reasons.append('role_or_link_uncertain')
    if int(r['min_residues'])<3:reasons.append('shallow_contact')
    if int(r['n_alt']):reasons.append('polymer_alt')
    return ','.join(reasons)

