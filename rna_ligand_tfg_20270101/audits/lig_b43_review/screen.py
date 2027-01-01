"""Read a fixed, release-allowlisted candidate manifest. No training weights or sealed data."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
import io, sys, csv, json, re, hashlib, math, os
import gemmi, edlib, numpy as np
D=Path(__file__).resolve().parent
T=D.parents[1]; ROOT=T.parent
assert T.name=='team_rfm_protenix_g4_tfg_20261231' and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
assert not (T/'STOP').exists() and not (T/'PAUSE').exists()
NA=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project')
datefile=NA/'kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv'
cf=NA/'template_data/mmcif'
nc=ROOT/'work_rfmcofold_nc_bench_20261227'
lw=ROOT/'work_rfm_lw_ssadapter_20261221'
rfm=lw/'wave15_overnight_omni_20261222'
omni=ROOT/'work_protenix_v2_rna_20261224'
pre='2021-09-30'; end='2025-06-30'
inputs={}
def get(p):
    b=p.read_bytes();inputs[p]=hashlib.sha256(b).hexdigest()
    return b.decode()
def stream(p):
    return [json.loads(x) for x in get(p).splitlines() if x.strip()]
def out(name,rs):
    with (D/name).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rs)
days={r['Entry ID'].upper():r['Release Date'] for r in csv.DictReader(io.StringIO(get(datefile))) if '1900-01-01'<r['Release Date']<=end}
A=T/'exp/lig_a42_audit'
targets={r['pdb']:r for r in csv.DictReader(io.StringIO(get(A/'candidates.tsv')),delimiter='\t')}
assert all(re.fullmatch('[A-Z0-9]{4}',k) and pre<days[k]<=end and r['ordinal1']==days[k] for k,r in targets.items())
source=ROOT/'RFMcoFold_data_recovery_20261202/K1234_rebuilt_v4/splits/manifest.json'
m=json.loads(get(source))['splits']
receipt=json.loads(get(ROOT/'RFMcoFold_K1234_training_unified_v4_20261203/data/receipt.json'))
assert receipt['manifest_sha256']==inputs[source]
seen=defaultdict(set)
for lab,s in [('K1','K1'),('K23','K2'),('K4','K4')]:
    tr=[r.split(':')[0].upper() for r in m[s]['train']]
    ids={j for j in tr if pre<days.get(j,'')<=end}
    print(lab,'train',len(tr),'post21 min',len(ids),'target overlap',len(ids & targets.keys()))
    for j in ids:seen[j].add(lab)
for path in [nc/'src/run_nc_v2_and_whsmatch.py',nc/'src/run_stage6_nc_v3_fusion.py',rfm/'build_wave15_scratch_corpus.py',rfm/'train_rfmcofold_omni_scratch.py',rfm/'sweetspot_B_temporal_14k.log',omni/'stage1c_cache_xray563.py',omni/'omniv21_work/stage1d_omniv21_train.py']:
    get(path)
refs=defaultdict(lambda:defaultdict(set))
unresolved=[]
def add(name,k,day,qs):
    k=k.upper()
    if not days.get(k) or days[k]>pre or days[k]!=day:
        unresolved.append(dict(source=name,pdb=k,manifest=day,calendar=days.get(k,'NA')))
        return
    for q in qs:
        q=q.upper().replace('T','U')
        if len(q)>=8: refs[name][q].add(k)
for r in stream(lw/'wave13_omni_data_20261222/OMNI_TEMPORAL_MANIFEST.jsonl'):
    add('Pre',r['pdb'],r['release_date'],r['sequences'])
for r in stream(nc/'train_nc_data/train_pre2021_dual_nc.jsonl'):
    add('NC',r['state_id'].split(':')[0],r['release_date'],[c['sequence'] for c in r['chains']])
for r in stream(nc/'monomer_hr/train_pre2021_monomers_nc.jsonl'):
    add('NC',r['pdb_id'],r['release_date'],[r['sequence']])
for r in stream(rfm/'data/omni_temporal_train.jsonl'):
    if r['context'] in ('pure_mono','pure_multi') or r['is_structured_rnp']: add('Scr',r['pdb'],r['release_date'],r['sequences'])
for r in stream(rfm/'data/omni_temporal_k23_train.jsonl'):
    k=r['id'].split(':')[0].upper()
    add('Scr',k,days.get(k,''),[c['sequence'] for c in r['chains']])
for r in json.loads(get(omni/'stage1a_cache/STAGE1C_XRAY_CORPUS.json'))['train']:
    add('V21',r['pdb'],r['release_date'],r['seqs'])
if unresolved:out('unverified.tsv',unresolved)
print('unverified metadata',len(unresolved))
for name,tab in refs.items():print(name,len(set.union(*tab.values())),'PDB with chains >=8',len(tab),'unique seq')
def rows(b,table,cols):
    return [[gemmi.cif.as_string(v) for v in r] for r in b.find('_'+table+'.',cols.split())]
entity_seqs={}
def check(k,r):
    assert pre<days[k]<=end
    src=cf/(k+'.cif')
    b=gemmi.cif.read_string(get(src)).sole_block()
    assert inputs[src]==r['sha256'] and gemmi.cif.as_string(b.find_value('_entry.id')).upper()==k
    rev=rows(b,'pdbx_audit_revision_history','ordinal revision_date')
    assert [a for i,a in rev if i=='1']==[days[k]] and min(a for i,a in rev)==days[k]
    poly=[i for i in rows(b,'entity_poly','entity_id type pdbx_seq_one_letter_code_can') if i[1]=='polyribonucleotide']
    assert len(poly)==int(r['entities'])
    entity_seqs[k]={e:''.join(s.split()) for e,t,s in poly}
    assert r['seq'] in entity_seqs[k].values()
    mon=rows(b,'entity_poly_seq','entity_id num mon_id')
    mods=[f'{aa}@{i}' for e,i,aa in mon if e in entity_seqs[k] and aa not in ('A','C','G','U')]
    chain={a:e for a,e in rows(b,'struct_asym','id entity_id')}
    rna={a for a,e in chain.items() if e in entity_seqs[k]}
    assert int(r['copies'])==len(rna)
    cov=set();caps=[]
    for v in rows(b,'struct_conn','conn_type_id ptnr1_label_asym_id ptnr1_label_comp_id ptnr1_label_seq_id ptnr1_label_atom_id ptnr2_label_asym_id ptnr2_label_comp_id ptnr2_label_seq_id ptnr2_label_atom_id'):
        if not v[0].startswith('coval'):continue
        for (a,c,i,n),(u,h,j,z) in [(v[1:5],v[5:]),(v[5:],v[1:5])]:
            if a not in rna:cov.add(a)
            if c=='GTP' and n=="O3'" and z=='P' and u in rna:caps.append(f'{a}.{i or "-"}/{u}.{j}')
    method=';'.join(gemmi.cif.as_string(i) for i in b.find_values('_exptl.method'))
    lig={i.split('*')[0] for i in r['ligand'].split(',') if i}
    comp=dict(rows(b,'pdbx_entity_nonpoly','entity_id comp_id'))
    possible={a:comp[e] for a,e in chain.items() if e in comp and comp[e] in lig and a not in cov}
    atoms=defaultdict(list);conf=set();occ=set();res=defaultdict(set)
    for a,at,el,j,alt,o,x,y,z,no in rows(b,'atom_site','label_asym_id label_atom_id type_symbol label_seq_id label_alt_id occupancy Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num'):
        if no!='1' or el in ('H','D') or (a not in rna and a not in possible):continue
        if alt:conf.add(a)
        if float(o)<0.99:occ.add(a)
        if float(o)==0:continue
        atoms[a].append((float(x),float(y),float(z)))
        if at=="C1'" and a in rna:res[a].add(j)
    motifs=[];nbridges=0
    for a,c in sorted(possible.items()):
        counts=[]
        for x in sorted(rna):
            if not atoms.get(a) or not atoms.get(x):continue
            dist2=((np.array(atoms[a])[:,None,:]-np.array(atoms[x])[None,:,:])**2).sum(-1)
            count=int(np.sum(dist2<=4.5**2));counts.append(count)
        nbridges+=int(sum(j>0 for j in counts)>1)
        motifs.append(c+'@'+a+'='+','.join(map(str,counts)))
    ls=sorted(possible.values())
    std=int(not mods and not caps)
    return dict(pdb=k,ordinal1=days[k],length=r['L'],copies=len(rna),method=method,mod=','.join(mods),gtp_o3p=','.join(caps),covalent=','.join(sorted(cov)),
                free_candidates=','.join(ls),n_free=len(ls),ion=r['ion'],contact45=';'.join(motifs),nb_multi_RNA=nbridges,alt=','.join(sorted(conf)),occ=','.join(sorted(occ)),
                C1_count=','.join(f'{a}={len(res[a])}' for a in sorted(rna)),clean_single=int(std and len(rna)==1 and len(ls)==1),
                sequence_sha=hashlib.sha256(r['seq'].encode()).hexdigest(),K_train=','.join(sorted(seen.get(k,set()))))
def compare(q,name):
    tab=refs[name]
    words={q[i:i+20] for i in range(len(q)-19)}
    matching=set()
    best=(0.,'')
    local=(0.,'')
    for seq,ids in tab.items():
        if len(seq)>=20 and words and any(w in seq for w in words):matching.update(ids)
        a,b=sorted((len(q),len(seq)))
        if a/b>=best[0]:
            s=1-edlib.align(q,seq,mode='NW')['editDistance']/b
            if s>best[0]:best=(s,min(ids))
        if len(seq)>=.8*len(q) and (len(seq)>=len(q) or len(seq)/len(q)>=local[0]):
            s=1-edlib.align(q,seq,mode='HW')['editDistance']/len(q)
            if s>local[0]:local=(s,min(ids))
    return {name+'_'+key:val for key,val in dict(exact=len(tab.get(q,set())),shared20=len(matching),NW=round(best[0],6),NW_PDB=best[1],HW=round(local[0],6),HW_PDB=local[1]).items()}
if __name__=='__main__':
    assert not (D/'SHA256SUMS').exists()
    data=[check(k,r) for k,r in targets.items()]
    print('date and SHA OK',len(data),'GTP O3-P',sum(bool(r['gtp_o3p']) for r in data),'GTP external',sum('GTP*' in targets[r['pdb']]['ligand'] for r in data))
    cache={}
    for r in data:
        q=targets[r['pdb']]['seq']
        if q not in cache:
            cache[q]={key:value for name in refs for key,value in compare(q,name).items()}
        r.update(cache[q])
        r.update(conservative_signal=int(r['Pre_exact']>0 or r['Pre_shared20']>0 or r['Pre_HW']>=0.8 or r['Pre_NW']>=.8))
    sub=[]
    for k,z in entity_seqs.items():
        for entity,q in z.items():
            if not q or set(q)-set('ACGU'):continue
            if q not in cache:cache[q]={key:value for name in refs for key,value in compare(q,name).items()}
            sub.append(dict(pdb=k,entity=entity,length=len(q),sequence_sha=hashlib.sha256(q.encode()).hexdigest(),**cache[q]))
    out('entities.tsv',sub)
    out('screen.tsv',data)
    idx={r['pdb']:r for r in data}
    draft=[dict(panel=v['panel'],tier=v['tier'],**idx[v['pdb']]) for v in csv.DictReader(io.StringIO(get(A/'draft.tsv')),delimiter='\t')]
    out('nominees.tsv',draft)
    for tag in ('D1','D2','D3','D1_single'):
        xs=[v for v in draft if v['panel']==tag or (tag=='D1_single' and v['panel']=='D1' and v['tier']=='single')]
        print(tag, len(xs),len({r['sequence_sha'] for r in xs}),'exact',sum(bool(r['Pre_exact']) for r in xs),'20mer',sum(bool(r['Pre_shared20']) for r in xs),'Pre-signal',sum(r['conservative_signal'] for r in xs),'K_train',[r['pdb'] for r in xs if r['K_train']])
    print('unique',len(cache))
    for key in ('all','ligand','clean_single','ions_no_lig'):
        rs=[r for r in data if key=='all' or key=='ligand' and r['n_free'] or key=='clean_single' and r['clean_single'] or key=='ions_no_lig' and r['ion'] and not r['n_free']]
        print(key,len(rs),len(set(r['sequence_sha'] for r in rs)),'std copy1',sum(not r['mod'] and not r['gtp_o3p'] and r['copies']==1 for r in rs),'multi',sum(r['copies']>1 for r in rs),'bridge',sum(r['nb_multi_RNA']>0 for r in rs),'K_train',sum(bool(r['K_train']) for r in rs),'Pre signal',sum(r['conservative_signal'] for r in rs))
        for name in refs:print(name,*(sum(r[name+'_'+j]>0 for r in rs) for j in ('exact','shared20')),sum(r[name+'_HW']>=.8 for r in rs))
    with (D/'inputs.sha256').open('x') as f:
        for p,h in sorted(inputs.items()):print(h,p,sep='  ',file=f)

