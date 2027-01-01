"""Prepare sequence-only proposals and matched pocket and source checks."""
import csv,os,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent;A=D.parents[1]/'exp/lig_a42_audit'
def read(p):return list(csv.DictReader(p.open(),delimiter='\t'))
def write(p,t):
    with p.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(t[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(t)
c={r['pdb']:r for r in read(A/'candidates.tsv')}
s={r['pdb']:r for r in read(D/'screen.tsv')}
a={(r['pdb'],r['assembly']):r for r in read(D/'assemblies.tsv')}
h={r['pdb']:r for f in ('crystal','backfill') for r in read(D/(f+'.tsv'))}
family=['preQ1-I','Pepper','thiM','Xanthine','Mango-III','ZTP','Theophylline','2dG-III']
keys='7E9I 7EOI 7TD7 8Q6N 8U5J 9BZC 8D28 8KHH'.split()
out=[];audit=[]
for k,g in zip(keys,family):
    cand=c[k];info=s[k];unit=a[k,'1'];cr=h[k];lig=cr['lig'];seq=cand['seq']
    assert unit['N_RNA']==unit['N_Lig']=='1' and unit['detail']=='monomeric' and unit['lig_complete']=='True'
    assert cr['ccd']==cr['resolved'] and cr['minocc']=='1.0' and not cr['extra']+cr['missing']+cr['alt']
    assert not info['gtp_o3p']+info['mod']+info['K_train']+info['covalent']
    assert '2021-09-30'<cand['ordinal1']<='2025-06-30' and unit['RNA']=='A@1'
    assert int(cr['mate35'])==0 and not int(cr['breaks']) and int(cr['asu45'])>=100
    assert unit['contact45']=='[['+cr['asu45']+']]'
    out.append(dict(id=k,seq=seq,ccd=lig))
    audit.append(dict(id=k,assembly='1',RNA='A',lig_asym=unit['ligands'].split('@')[-1].split('#')[0],family=g,**{x:info[x] for x in ['ordinal1','length','sequence_sha','ion','Pre_exact','Pre_shared20','Pre_HW','Pre_HW_PDB','conservative_signal','Scr_exact','V21_exact']},**{x:cr[x] for x in ['missC1','asu45','mate45','mate35','mate_min']}))
assert len(set(r['seq'] for r in out))==8 and len(set(r['ccd'] for r in out))==8
write(D/'w0_inputs.tsv',out);write(D/'w0_audit.tsv',audit)
print('proposed',len(out),'sequence signal',sum(int(v['conservative_signal']) for v in audit),'prior identical',sum(bool(int(v['Pre_exact'])) for v in audit))
for q in ('D1','D2','D3'):
    sub=[r for r in read(D/'nominees.tsv') if r['panel']==q]
    print(q,'exact/20-mer/80% infix',[(name,sum(bool(int(r[name+'_exact'])) for r in sub),sum(bool(int(r[name+'_shared20'])) for r in sub),sum(float(r[name+'_HW'])>=.8 for r in sub)) for name in ('Pre','NC','Scr','V21')])
print('GTP as nonpoly',sum('GTP*' in v['ligand'] for v in c.values()),sum('GTP*' in c[k]['ligand'] and bool(v['gtp_o3p']) for k,v in s.items()))
print('combined distinct IDs',len({r['pdb'] for r in read(D/'nominees.tsv')}))
print('D1 primary sequence',[(x['id'],x['Pre_HW'],x['Pre_HW_PDB']) for x in audit])
