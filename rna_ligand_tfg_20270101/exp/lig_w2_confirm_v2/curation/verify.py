"""Independent N-as-wildcard 20mer check and NMR ensemble diagnostics."""
import csv,hashlib,collections,re,sys,io,json
from sources import TARGETS,metadata,D,B,U,open_cif,rows,tab,pin,sha,root
assert sys.argv[1:] in ([],['--emit'])
for entry in (D/'sources.sha256').read_text().splitlines():
    h,path=entry.split('  ',1)
    pin(root/path,h)
assert pin(D/'proposed_inputs.tsv')=='84f7ac83dafc5f11da2a46df343ca8a908e88f84600e002b1a2faccb32e054fc'
assert pin(D/'audit.tsv')=='211c631fbfad7f4e3381c8fa364444e6420a6293478530a1fe92884de2c8ec1d'
train=[json.loads(z) for z in (U/'ids.jsonl').read_text().splitlines()]
windows=collections.Counter()
for r in train:
    for seq in r['seq']:
        for i in range(len(seq)-19):
            w=seq[i:i+20]
            windows[r['split'],w]+=1
base={k:d['seq'] for k,d in metadata.items() if k in TARGETS}
training_windows={w for g,w in windows}
regex=[re.compile(w.replace('N','[ACGU]')) for w in training_windows if 'N' in w]
w0={r['id']:r['seq'] for r in tab(B/'w0_inputs.tsv')}
aud={r['id']:r for r in tab(D/'audit.tsv')}
pro={r['id']:r for r in tab(D/'proposed_inputs.tsv')}
assert set(aud)==set(base) and set(pro)=={k for k,r in aud.items() if r['decision']=='PROPOSE'}
result=[]
for k,t in base.items():
    al=aud[k]
    b=open_cif(k)
    ps=rows(b,'entity_poly_seq','num mon_id')
    if k in pro:
        assert ''.join(t0 for i,t0 in ps)==t==pro[k]['seq']
        assert TARGETS[k]==pro[k]['ccd']
        assert not al['ligand_occupancy_flags'] and not al['ligand_alt'] and al['ligand_composition_complete']=='1'
        assert not al['polymer_modifications']+al['gtp_link']+al['family_conflict_W0']
        assert int(al['O3P_outside'])==0 and int(al['asu45'])>=100 and al['mate35'] in ('0','')
    model_data={}
    for a,c,i,n,e,o,m in rows(b,'atom_site','label_asym_id label_comp_id label_seq_id label_atom_id type_symbol occupancy pdbx_PDB_model_num'):
        if e in ('H','D') or float(o)<=0 or a not in (al['RNA'],al['lig_asym']):continue
        seen=model_data.setdefault(m,set())
        token=(a,c,i,n,e)
        assert token not in seen
        seen.add(token)
    assert len(model_data)==int(al['ensemble_models'])
    assert all(model_data['1']==v for v in model_data.values())
    windows20={t[i:i+20] for i in range(len(t)-19)}
    assert not windows20&training_windows
    assert not any(p.search(t) for p in regex)
    assert not any(w in v for w in windows20 for q,v in {**w0,**base}.items() if q!=k)
    assert sha(t)==al['sequence_sha']
    result.append(dict(id=k,sequence_length=len(t),model_count=len(model_data),fixed_RNA_and_ligand_atom_identity=1,
                       train_or_dev_20mer_N_wildcard=0,W0_or_peer_shared20=0))
buf=io.StringIO()
writer=csv.DictWriter(buf,list(result[0]),delimiter='\t',lineterminator='\n')
writer.writeheader();writer.writerows(result)
p=D/'independent.tsv'
if len(sys.argv)==1:assert p.read_text()==buf.getvalue()
else:
    assert not (D/'SHA256SUMS').exists()
    with p.open('x') as f:f.write(buf.getvalue())
print('20mer occurrence counts including repeated occurrences')
for panel in ('train','dev'):
    print(panel,'total',sum(n for (g,w),n in windows.items() if g==panel),
              'containing N',sum(n for (g,w),n in windows.items() if g==panel and 'N' in w))
print('All eight candidates and all ensemble atom identities independently verified.')
