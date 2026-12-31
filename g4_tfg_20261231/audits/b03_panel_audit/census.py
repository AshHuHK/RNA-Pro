"""Run once with Python 3.11+, Gemmi. Fixed author chains and immutable evidence."""
import csv, hashlib, json
from pathlib import Path
import numpy as np, gemmi
from collections import defaultdict
from datetime import date
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RF=ROOT/'work_rfmcofold_v4_g4_20261230'
CIF=Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset/mmcif')
CIF2=ROOT/'RFMcoFold_data_recovery_20261202/raw_mmcif_10825'
CUR=RF/'phase2/curated'
SRC={}
def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def source(p):
    p=Path(p)
    if str(p) not in SRC: SRC[str(p)]=sha(p)
    return p
def load(p): return json.loads(source(p).read_text())
def tsv(p):
    with source(p).open() as h: return list(csv.DictReader(h,delimiter='\t'))
def save(name,data):
    (HERE/name).write_text(json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
def table(name,rows):
    with (HERE/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        for r in rows: w.writerow({k:json.dumps(v,separators=(',',':')) if type(v) in [list,dict,tuple] else v for k,v in r.items()})
def split(rel):
    date.fromisoformat(rel)
    return 'Pre21' if rel<='2021-09-30' else ('Post21' if rel<='2025-06-30' else 'Post2506')
def pathlist(k):
    name=k[:4].lower()+'.cif'
    return [p for p in (CIF/name, CIF2/name, CUR/'cache'/(k[:4].upper()+'.cif.gz')) if p.is_file()]
def read_date(p,k):
    b=gemmi.cif.read(str(source(p))).sole_block()
    assert b.find_value('_entry.id').upper()==k[:4].upper()
    rows=b.find('_pdbx_audit_revision_history.',['ordinal','revision_date'])
    rel,=[r[1] for r in rows if int(r[0])==1]
    assert min(r[1] for r in rows)==rel
    return b,rel
def meta(k):
    paths=pathlist(k)
    b,rel=read_date(paths[0],k)
    for p in paths[1:]:
        _,r=read_date(p,k)
        assert rel==r,(k,rel,r)
    vals=lambda tag:[gemmi.cif.as_string(v) for v in b.find_values(tag)]
    seqs={}; types={}
    for e in b.find('_entity_poly.',['pdbx_strand_id','pdbx_seq_one_letter_code_can','type']):
        for c in e.str(0).split(','):
            types[c.strip()]=e.str(2)
            seqs[c.strip()]=''.join(e.str(1).split())
    return b,dict(id=k,ordinal1=rel,panel=split(rel),method='+'.join(vals('_exptl.method')),
        cif_copies=len(paths),polymer_auth=types,assembly=vals('_pdbx_struct_assembly.oligomeric_details'),
        nonwater=[s for s in vals('_pdbx_entity_nonpoly.comp_id') if s!='HOH'],
        n_models=len(set(vals('_atom_site.pdbx_PDB_model_num')))),seqs
def coords(b,chain,model=1):
    # Resolve one conformer per residue, retain common atoms, reject zero occupancy.
    fields='pdbx_PDB_model_num auth_asym_id label_asym_id label_seq_id auth_seq_id pdbx_PDB_ins_code label_comp_id label_atom_id type_symbol label_alt_id occupancy Cartn_x Cartn_y Cartn_z'
    pool=defaultdict(list)
    for r in b.find('_atom_site.',fields.split()):
        if r[0]!=str(model) or r[1]!=chain or r[8] in ('H','D') or float(r[10])<=0: continue
        if not r.str(3) and r[6]!='GTP': continue
        i=int(r[3])-1 if r.str(3) else 'GTP_'+r[4]
        pool[i].append((r.str(9),float(r[10]),r.str(7),[float(r[x]) for x in (11,12,13)],r.str(2),r.str(4)+r.str(5),r.str(6)))
    atoms={}; ids={}
    for i,rows in pool.items():
        alt={s[0] for s in rows if s[0]}
        pick=min(alt,key=lambda a:(-sum(r[1] for r in rows if r[0]==a),a)) if alt else ''
        for code,occ,name,p,label,auth,base in rows:
            if code and code!=pick:continue
            assert (i,name) not in atoms and np.isfinite(p).all()
            atoms[i,name]=np.array(p)
            ids[i]=[label,auth,base,pick]
    return atoms,ids
def atomfile(name,x):
    keys=[k for k in x if type(k[0])==int]
    np.savez_compressed(HERE/'reference'/f'{name}.npz',xyz=np.array([x[k] for k in keys]),token=[i for i,n in keys],atom_name=[n for i,n in keys])
def path(links):
    # Undirected layer adjacency. Directed rings retain their orientation.
    g=defaultdict(set)
    for a,b in links:
        g[tuple(a)].add(tuple(b));g[tuple(b)].add(tuple(a))
    q=min(a for a in g if len(g[a])==1)
    out=[q]
    while tail:=g[out[-1]].difference(out):
        t,=tail
        out.append(t)
    assert len(out)==len(g)==len(links)+1 and len(set(sum(out,())))==4*len(out)
    return out
def seqhash(s): return hashlib.sha256(s.encode()).hexdigest()
def training_checks(rows,s):
    # Only the three OOF training manifests. Never resolve any evaluation/validation path.
    v=load(ROOT/'RFMcoFold_v4_recap_20261230/verified_checkpoints.json')
    fp=source(v['folds'])
    assert sha(fp)==v['folds_sha256']
    with fp.open() as f: folds={q['pdb_id']:q for q in map(json.loads,f)}
    mats=[np.load(source(RF/'results'/n),allow_pickle=False) for n in ('cwh.npz','canonical.npz')]
    frozen=load(RF/'results/frozen_candidates.json')
    out={}
    for t in ('fold1','fold2','fold3'):
        spec=v['teachers'][t]['manifest']
        p=Path(spec['path'])
        assert p.name==f'v4_{t}_train.jsonl' and sha(source(p))==spec['sha256']
        pdb=set();train=set()
        with p.open() as f:
            for row in map(json.loads,f):
                if row['source']=='PDB':pdb.add(row['pdb_id'].lower())
                for c in row['chains']:
                    for field in ('sequence','orig_sequence'):
                        if field in c: train.add(c[field].upper().replace('T','U'))
        targets=[r for r in rows if r['teacher']==t]
        words={s[r['id']][j:j+18] for r in targets for j in range(len(s[r['id']])-17)}
        shared={q[i:i+18] for q in train for i in range(len(q)-17) if q[i:i+18] in words}
        for r in targets:
            k=r['id'];q=s[k]; key=t+'_'+k
            assigned=folds[k[:4].lower()]
            assert assigned['teacher']==t
            bound=seqhash(q) in assigned['seqs']
            flags=dict(same_pdb=k[:4].lower() in pdb,exact=q in train,subseq=any(q in x and len(x)>len(q) for x in train),shared18=any(q[j:j+18] in shared for j in range(len(q)-17)))
            assert all(str(x)==r[n] for n,x in flags.items())
            clean=not any(flags.values())
            assert str(clean)==r['clean18']
            ok=bound and all(key in m and m[key].shape==(len(q),)*2 and np.isfinite(m[key]).all() for m in mats)
            assert ok==(r['route']=='ok') and not (ok and (flags['same_pdb'] or flags['exact']))
            out[k]=dict(teacher=t,oof=ok,clean18=ok and clean,shared18=flags['shared18'],keep5=len(frozen.get(k,[])))
    for r in rows:
        k=r['id']
        if k not in out:
            assert not r['teacher'] and r['route']=='no_fold'
            out[k]=dict(teacher='',oof=False,clean18=False,shared18=None,keep5=0)
    return out
def run():
    (HERE/'reference').mkdir(exist_ok=True)
    routes=tsv(RF/'results/routes.tsv')
    seq=load(RF/'evidence/g4_sets/data/sequences.json')
    gold=load(RF/'evidence/g4_joint/refs/labels.json')
    truth=load(RF/'evidence/g4_probe/data/truth.json')
    assert len(routes)==25 and len({r['id'][:4] for r in routes})==24
    checks=training_checks(routes,seq)
    panel=[];refs={}; quarantine=[]
    for r in routes:
        k=r['id']; q=seq[k]; g=gold[k]
        assert seqhash(q)==r['chain_sha256'] and truth[k]['chains']==[q] and truth[k]['links']==g['links']
        b,m,seqs=meta(k)
        if '_' in k:c=k.split('_')[1]
        else: c,=[c for c in seqs if seqs[c]==q]
        assert seqs[c]==q
        x,ids=coords(b,c)
        ring=path(g['links'])
        core=sum(ring,())
        assert all(q[i]=='G' and all((i,a) in x for a in ['N1','N2','O6','N7',"C1'"]) for i in core)
        obs=sorted(i for i,n in x if type(i)==int and n=="C1'")
        missing=sorted(set(range(len(q)))-set(obs))
        row=dict(**m,auth=c,family=r['family'],length=len(q),c1=len(obs),nheavy=sum(type(i)==int for i,n in x),missing_C1=missing,
                 layers=len(ring),rings0=ring,cww0=g['canonical'],**checks[k],sha256=r['chain_sha256'])
        if k=='8VV2':
            assert m['ordinal1']=='2025-07-30' and m['panel']=='Post2506'
            quarantine.append(row)
        else:
            assert m['panel']!='Post2506'
            panel.append(row)
        refs[k]=dict(seq=q,observed=obs,FR3D_observed=g['observed'],idmap=ids,**row)
        atomfile(k,x)
    table('panel.tsv',panel)
    for part in ('Pre21','Post21'):
        table(part+'.tsv',[r for r in panel if r['panel']==part])
    table('Post21_clean18.tsv',[r for r in panel if r['panel']=='Post21' and r['clean18']])
    table('Post2506.tsv',quarantine)
    save('reference/index.json',refs)
    q9=[]
    for k in ['9HRD','9HRF','9HRG']:
        b,m,seqs=meta(k)
        assert m['ordinal1']=='2026-01-14' and m['panel']=='Post2506'
        for c,q in sorted(seqs.items()):
            x,ids=coords(b,c)
            obs=[i for i,a in x if a=="C1'" and type(i)==int]
            q9.append(dict(**m,auth=c,length=len(q),c1=len(obs),missing_C1=sorted(set(range(len(q)))-set(obs)),gtp=[i for i in ids if type(i)==str],sha256=seqhash(q)))
    table('Post2506_ligand.tsv',q9)
    neg=[]
    for r in tsv(CUR/'audit.tsv'):
        if r['result'].startswith('excluded'):continue
        k=r['id']
        b,m,seqs=meta(k)
        assert len(seqs[r['auth_chain']])==int(r['length'])
        neg.append(dict(**m,result=r['result'],cluster=r['cluster18_id'],seq_sha=seqhash(seqs[r['auth_chain']])))
    table('controls.tsv',neg)
    (HERE/'inputs.sha256').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(SRC.items())))
if __name__=='__main__':run()
