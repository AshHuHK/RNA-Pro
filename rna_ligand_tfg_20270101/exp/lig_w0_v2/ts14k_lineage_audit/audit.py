"""Local manifest audit of ts14k_s10000. No model loading or evaluation data.
Run with CUDA_VISIBLE_DEVICES='' python3 -B audit.py to verify the published tables.
Use --emit exactly once in a clean workspace of the same relative depth.
"""
import os, sys, json, csv, gzip, hashlib, io, re
from collections import Counter, defaultdict
from pathlib import Path

assert __debug__ and sys.dont_write_bytecode and os.environ['CUDA_VISIBLE_DEVICES']==''
assert sys.argv[1:] in ([],['--emit'])
emit = bool(sys.argv[1:])
out = Path(__file__).resolve().parent
team = out.parents[2]
assert team.name=='team_rfm_protenix_g4_tfg_20261231'
root = team.parent
base = root/'work_rfm_lw_ssadapter_20261221'
w = base/'wave15_overnight_omni_20261222'
w14 = base/'wave14_rfmcofold_omni_20261222'
w13 = base/'wave13_omni_data_20261222'
track = root/'RFMcoFold_dual_20261215/track3_pdb_train'
joint = root/'RFMcoFold_joint_real_20261214'
mb = root/'RFMcoFold_multibreak_20261203'
long = mb/'long_training_20261204/data'
v4 = root/'RFMcoFold_K1234_training_unified_v4_20261203'
common = v4/'data/aux/common'
single = root/'RFMcoFold_deployment_20261202/single_chain'
release = Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/project/kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/pdb_release_dates_NA.csv')
w0 = team/'audits/lig_b43_review/w0_inputs.tsv'
tag='sweetspot_B_temporal_14k'
cut = '2021-09-30'
inputs={}
payloads={}
def sha(b):return hashlib.sha256(b).hexdigest()
def row_sha(r):return sha(json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())
def digest(p):
    if p not in inputs:
        with p.open('rb') as f:inputs[p]=hashlib.file_digest(f,'sha256').hexdigest()
    return inputs[p]
def text(p):
    digest(p)
    return p.read_text()
def rows(p):
    return [json.loads(z) for z in text(p).splitlines() if z.strip()]
def document(p):return json.loads(text(p))
def table(name,records):
    buf=io.StringIO()
    fmt=csv.DictWriter(buf,fieldnames=list(records[0]),delimiter='\t',lineterminator='\n')
    fmt.writeheader()
    fmt.writerows(records)
    payloads[name+'.tsv']=buf.getvalue()
def norm(s):
    s=s.upper().replace('T','U')
    assert set(s)<={'A','C','G','U','N'},set(s)-set('ACGUN')
    return s
def chains(r):
    return [norm(s) for s in r['sequences']] if 'sequences' in r else [norm(c['sequence']) for c in r['chains']]
def ordered(x):return ','.join(sorted(set(x)))
def km(s):return {s[i:i+20] for i in range(len(s)-19)}
def filelist(p):return str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
def index_map(p):
    data=rows(p); d={r['id']:r for r in data}
    assert len(d)==len(data)
    return d
def quoted_source(p,*checks):
    t=text(p)
    for frag in checks:assert frag in t,(filelist(p),frag)

assert digest(w0)=='c3c68aed83aede2a3761185e4d7f21cc5a380e4dc925e474cbf9128818276868'
targets={r['id']:norm(r['seq']) for r in csv.DictReader(io.StringIO(text(w0)),delimiter='\t')}
assert len(targets)==len(set(targets.values()))==8 and min(map(len,targets.values()))>=20
qk={n:km(s) for n,s in targets.items()}
# Only the release-date index is consulted. No structure files or mixed-date structure manifests.
dates={r['Entry ID'].upper():r['Release Date'] for r in csv.DictReader(io.StringIO(text(release)))
       if '1900-01-01'<r['Release Date']<='2025-06-30'}
assert all(cut<dates[n] for n in targets)
sizes={'train':1902,'dev':50,'k23_train':214,'mc_train':1003,'mc_dev':24,
       'cb_train':2031,'strictneg_dev':40,'aux_train':674}
streams={k:rows(w/'data'/('omni_temporal_'+k+'.jsonl')) for k in sizes}
assert {k:len(v) for k,v in streams.items()}==sizes
assert all(len({row_sha(r) for r in v})==len(v) for v in streams.values())
ck=w/'runs'/tag
assert digest(ck/'best_scratch.pt')=='16da9b559f25122794d687605f11d9274ab95ef7b425d2999a906f4e30666b18'
done=document(ck/'DONE.json')
assert (done['tag'],done['manifest'],done['steps'],done['best_step'])==(tag,'temporal',14000,10000)
quoted_source(w/'train_rfmcofold_omni_scratch.py','+ 0.10 * f_mc','(l_m / ACCUM).backward()',
              "if dev_m['score'] > best_score:",'run_lw=False','is_structured_rnp')
quoted_source(w/'build_wave15_scratch_corpus.py',"dt <= '2021-09-29'","mc_nd = [r for r in mc_clean", "OMNI_TEMPORAL_MANIFEST.jsonl")
quoted_source(base/'FINAL_REPORT_WAVE16_TEMPORAL_SWEETSPOT_AND_SIMPLEX_3D.md','p_mc=.10','ts14k_s10000')
# Main date check and input source links. Only the temporal manifest is eligible here.
main_src={r['pdb']:r for r in rows(w13/'OMNI_TEMPORAL_MANIFEST.jsonl')}
assert all('1900-01-01'<r['release_date']<=cut for r in main_src.values())
# MC source is checked through existing train-only records, preparation code and published hashes.
# Original DRACO archives and full splits are not opened.
quoted_source(joint/'src/prepare.py',"base/'refs/draco.jsonl'","ID='DR'+sha(seq)[:16]")
quoted_source(joint/'REPORT.md','Ensembles_Borovska_2025','10.1038/s41587-025-02739-0')
quoted_source(track/'src/common.py','RFMcoFold_joint_real_20261214')
quoted_source(track/'src/isolate.py',"r['split']=='train'","J/'inputs/draco.jsonl'")
quoted_source(track/'src/build.py',"J/'refs/draco.jsonl'","'MC':mc_extract(items,inp)")
origins=document(joint/'SOURCE_FILES.json')
archive_rows=[]
for temp in ['10C','37C']:
    url,h=origins[temp+'.tgz']
    assert '/Ensembles_Borovska_2025/' in url and re.fullmatch('[0-9a-f]{64}',h)
    archive_rows.append(dict(source='DRACO',label=temp,receipt_url=url,declared_archive_sha=h,
                            date_evidence='2025 source name and local report DOI',archive_opened=0))
def mkey(r):return tuple(r[k] for k in ('id','temp','group','i','j'))
mc_raw=rows(track/'data/MC.jsonl')
mc_index={mkey(r):r for r in mc_raw}
assert len(mc_raw)==len(mc_index)==1250
assert all(r['split']=='train' for r in mc_raw)
assert not {r['group'] for r in streams['mc_train']}&{r['group'] for r in streams['mc_dev']}
# K23 rows are compared against both parent train pools as well as Track 3.
k23=index_map(track/'data/K23.jsonl')
ksrc={r['id']:(p,r) for p in ('train.jsonl','alternate.train.jsonl') for r in rows(v4/'data/K3'/p)}
assert len(k23)==375 and len(ksrc)==948
# Chainbreak and aux origins, including uncut mother sequence.
quoted_source(mb/'k3_pilot/build_parents.py','RNAStrAlign600_train.jsonl.gz','mxfold_canonical_TR0.jsonl','capacity.ST_FILES')
quoted_source(mb/'planning/audit_capacity.py','spot-rna/bpRNA_dataset/TR0')
quoted_source(mb/'long_training_20261204/build_pool_parents.py','parents.build','build_parents')
digest(mb/'long_training_20261204/build_long_pool.py')
digest(v4/'scripts/prepare_aux.py')
digest(single/'README.md')
for item in document(single/'manifests/sources.json'):
    name=item['local_file']
    if name in ('archives/bpRNA_dataset.zip','archives/RNAStrAlign.tar.gz','archives/bpRNA.tar.gz'):
        archive_rows.append(dict(source='TR0_or_RNAStrAlign',label=name,receipt_url=item['download_url'],
            declared_archive_sha=item['sha256'],date_evidence='local receipt lacks release timestamp',archive_opened=0))
assert len(archive_rows)==5
table('archive_lineage',archive_rows)
refs={}
for label,fname in [('RNAStrAlign','RNAStrAlign600_train'),('bpRNA','spot_full_TR0'),('canonical','mxfold_canonical_TR0')]:
    p=single/'normalized'/(fname+'.jsonl.gz')
    digest(p)
    with gzip.open(p,'rt') as f:
        for o in map(json.loads,f):
            key=(label,o['id'])
            assert key not in refs
            refs[key]=(o['raw_sha256'],o['sequence'].upper().replace('T','U'))
par_file=long/'screened_parents.jsonl'
assert document(long/'parents_inputs.json')['screened_sha256']==digest(par_file)
parents={q['parent_sha256']:q for q in rows(par_file)}
matched=rows(long/'matched.jsonl')
assert len(matched)==1377 and len(parents)==632
# CB public IDs repeat across cuts. Bind by full emitted record rather than ID alone.
cb_index={}
for a in matched:
    p=parents[a['parent_sha256']]
    assert p['parent_id']==a['parent_id'] and p['annotations']==a['annotations']
    mother=norm(p['sequence'])
    assert sha(mother.encode())==a['parent_sha256']
    for ann in a['annotations']:
        assert refs[ann['source'],ann['id']]==(ann['sha256'],mother)
    for view in ('multi','dimer'):
        if view=='dimer' and a['k']==2:continue
        v=a[view]
        assert ''.join(chains(v))==mother
        derived=dict(id=a['parent_id']+'_k'+str(a['k'])+'_'+view,source=a['source'],
            sign=a['sign'],k=len(v['chains']),view=view,chains=v['chains'],pairs=v['pairs'],
            unknown=v.get('unknown',[]),positive_only=bool(v.get('positive_only',False)),lw_supervised=False)
        k=row_sha(derived)
        assert k not in cb_index
        cb_index[k]=a
receipt=document(common/'receipt.json')
aux_info={}
for source,sign in [('bprna','mono'),('positive','positive'),('negative','negative')]:
    name=source+'.jsonl'
    assert digest(common/name)==receipt['files'][name]
    for q in rows(common/name):
        donor=q['aux_parent']
        if source=='bprna':
            assert q['source_split']=='TR0' and q['source_id']==donor
            assert refs['canonical',donor]==(q['source_file_sha256'],''.join(chains(q)))
        assert ''.join(chains(q))==refs['canonical',donor][1]
        derived=dict(id=q['id'],source='bpRNA_aux',sign=sign,k=len(q['chains']),chains=q['chains'],pairs=q['pairs'],
                     unknown=q.get('unknown',[]),positive_only=bool(q.get('positive_only',False)),lw_supervised=False)
        aux_info[row_sha(derived)]=(q,source)
assert len(aux_info)==676
assigned=[]
aliases=[]
hits=[]
def chain_hits(seq,view,ix,name,lineno,key,role,src,day):
    k=km(seq)
    labels=[]
    for target,words in qk.items():
        share=k&words
        direct=seq==targets[target]
        if share or direct:
            labels.append(target)
            hits.append(dict(target=target,stream=name,line=lineno,id=key,role=role,
                source=src,release_or_vintage=day,view=view,chain_index=ix,n_nt=len(seq),full_equal=int(direct),
                shared_distinct_20mers=len(share),chain_sha=sha(seq.encode())))
    return labels

def bind(name,lineno,r):
    primary=''
    sources=[]
    refs_meta=[]
    mother=''
    mother_id=''
    date_note=''
    assigned_id=r.get('id',r.get('pdb'))
    rid=row_sha(r)
    if name in ('train','dev'):
        link=main_src[r['pdb']]
        assert all(r[k]==val for k,val in link.items())
        primary=r['pdb'].upper()
        sources=[primary]
        day=r['release_date']
        assert day<='2021-09-29' and dates[primary]<=cut
        if dates[primary]!=day:date_note='manifest/NA mismatch, both pre'
        if r['context'] in ('pure_mono','pure_multi'):role='pure_pool' if name=='train' else 'score_pure'
        elif name=='dev' and r['context'] in ('rnp_mono','rnp_multi'):role='monitor_rnp'
        elif name=='train' and r['is_structured_rnp']:role='structured_rnp_pool'
        else:role='manifest_only'
        src='RNA_PDB'
        evidence='pre_cutoff'
        refs_meta=[primary]
    elif name=='k23_train':
        tagfile,link=ksrc[r['id']]
        assert k23[r['id']]==link==r
        primary=r['source_id'].upper()
        assert primary==r['id'][:4].upper()
        sources=[x.upper() for x in r['source_aliases']]
        assert primary in sources and dates[primary]<='2021-09-29'
        role='k23_pool';day=dates[primary];src='K3/'+tagfile
        evidence='pre_cutoff'
        if any(x not in dates or dates[x]>cut for x in sources):
            evidence='primary_pre_alias_flag'
            date_note='see k23_dates.tsv, alias presence does not prove label use'
        for a in sources:
            aliases.append(dict(stream_line=lineno,train_id=assigned_id,primary=primary,
                pdb=a,representative=int(a==primary),release=dates.get(a,''),
                state='outside_window_or_absent' if a not in dates else ('post21_alias' if dates[a]>cut else 'pre'),
                in_w0=int(a in targets)))
        refs_meta=[r['representative']]
    elif name in ('mc_train','mc_dev'):
        link=mc_index[mkey(r)]
        assert link==r and r['split']=='train' and len(chains(r))==1
        assert r['seq_sha256']==sha(chains(r)[0].encode()) and r['id']=='DR'+r['seq_sha256'][:16]
        assert r['temp'] in ('10C','37C')
        role='mc_pool' if name=='mc_train' else 'score_mc'
        src='DRACO_'+r['temp']
        refs_meta=[str(v) for v in mkey(r)]
        day='2025';evidence='post21_non_PDB_label'
        date_note='declared dataset year, no claim about first sequence publication'
    elif name in ('cb_train','strictneg_dev'):
        link=cb_index[rid]
        mother_id=link['parent_id']
        mother=norm(parents[link['parent_sha256']]['sequence'])
        assert ''.join(chains(r))==mother
        src='CB_'+r['source']+'_'+r['sign']
        role='cb_pool' if name=='cb_train' else 'monitor_negative'
        day='';evidence='release_date_unverified'
        refs_meta=[a['source']+'/'+a['id']+'/'+a['sha256'] for a in link['annotations']]
    else:
        assert name=='aux_train'
        link,srcname=aux_info[rid]
        mother_id=link['aux_parent']
        mother=refs['canonical',mother_id][1]
        assert ''.join(chains(r))==mother
        src='aux_'+srcname;role='aux_pool'
        day='';evidence='release_date_unverified'
        refs_meta=[mother_id+'/'+refs['canonical',mother_id][0]]
    sx=chains(r)
    labels=[]
    for ix,s in enumerate(sx,1):
        labels+=chain_hits(s,'chain',ix,name,lineno,assigned_id,role,src,day)
    if mother:
        labels+=chain_hits(mother,'uncut_mother',0,name,lineno,assigned_id,role,src,day)
    assigned.append(dict(stream=name,line=lineno,id=assigned_id,role=role,source=src,
        primary_pdb=primary,source_pdb_ids=','.join(sources),date_or_vintage=day,date_check=evidence,n_chains=len(sx),
        declared_pdb_id_hits=ordered(set(sources)&targets.keys()),chain_or_mother_hits=ordered(labels),
        mother_id=mother_id,mother_sha=sha(mother.encode()) if mother else '',
        parent_reference='|'.join(refs_meta),stream_row_sha=rid,parent_row_sha=row_sha(link),note=date_note))
for name,records in streams.items():
    for lineno,r in enumerate(records,1):
        bind(name,lineno,r)
assert len(assigned)==sum(sizes.values()) and len({(x['stream'],x['line']) for x in assigned})==len(assigned)
assert not any(x['declared_pdb_id_hits'] for x in assigned)
table('lineage',assigned)
table('k23_dates',aliases)
table('sequence_hits',hits)
def subset(name,col=None,val=None):
    return [x for x in assigned if x['stream']==name and (col is None or x[col]==val)]
stats=[]
for name in streams:
    for role,src in sorted({(x['role'],x['source']) for x in subset(name)}):
        block=[x for x in subset(name,'role',role) if x['source']==src]
        ds=sorted({x['date_or_vintage'] for x in block if x['date_or_vintage']})
        stats.append(dict(stream=name,role=role,source=src,n_rows=len(block),n_ids=len({x['id'] for x in block}),
            n_chains=sum(x['n_chains'] for x in block),n_mothers=len({x['mother_sha'] for x in block if x['mother_sha']}),
            min_date_or_year=ds[0] if ds else '',max_date_or_year=ds[-1] if ds else '',
            n_flagged=sum(x['date_check']!='pre_cutoff' for x in block),
            n_rows_matching_seq_or_mother=sum(bool(x['chain_or_mother_hits']) for x in block),
            n_rows_matching_pdb=sum(bool(x['declared_pdb_id_hits']) for x in block)))
table('streams',stats)
summary_hits=[]
for target in targets:
    a=[z for z in hits if z['target']==target]
    exact=[z for z in a if z['full_equal']]
    summary_hits.append(dict(target=target,release=dates[target],n_nt=len(targets[target]),
        matched_PDB_ID=sum(target in x['source_pdb_ids'].split(',') for x in assigned),
        exact_chains=sum(z['view']=='chain' for z in exact),exact_source_ids=ordered(z['id'] for z in exact),
        k20_chains=sum(z['view']=='chain' for z in a),k20_source_ids=ordered(z['id'] for z in a),
        mother_hits=sum(z['view']=='uncut_mother' for z in a),roles=ordered(z['role'] for z in a)))
table('target_hits',summary_hits)
cross=[]
for a,b in [('train','dev'),('mc_train','mc_dev'),('cb_train','strictneg_dev'),('aux_train','strictneg_dev')]:
    def sets(stream):
        c={c for r in streams[stream] for c in chains(r)}
        return c,{k for s in c for k in km(s)},{r['mother_sha'] for r in subset(stream) if r['mother_sha']}
    a0,a1,a2=sets(a)
    b0,b1,b2=sets(b)
    cross.append(dict(training=a,development=b,unique_chain_overlap=len(a0&b0),
        distinct_20mer_overlap=len(a1&b1),mother_overlap=len(a2&b2) if a2 and b2 else ''))
table('split_diagnostics',cross)
score=[]
for point in done['history']:
    d=point['dev'];p=d['pure']
    simple=.4*p['cww_f1']+.3*p['inter_f1']+.2*p['nc17_macro_ap']
    s=round(simple+.1*d['f_mc'],4)
    assert s==d['score']
    score.append(dict(step=point['step'],pure_cww=p['cww_f1'],pure_inter=p['inter_f1'],
        pure_nc17=p['nc17_macro_ap'],mc=d['f_mc'],mc_term=round(.1*d['f_mc'],5),
        S_logged=d['score'],S_recomputed=s,S_minus_mc=round(simple,5),
        strictneg_monitor=d['strict_neg_fir'],n_pure=p['n'],n_rnp_monitor=d['rnp']['n']))
assert len(score)==7 and max(score,key=lambda x:x['S_recomputed'])['step']==done['best_step']
table('selection',score)
# Alternative model inventory limited to 2D RNA/LW predictors. Hash bytes only.
alternatives=[]
def add(p,reason,evidence):
    alternatives.append(dict(path=str(p.relative_to(base)),sha256=digest(p),decision='FAIL',reason=reason,evidence=evidence))
quoted_source(base/'train_rfm_lw.py',"M1_v3/final.pt","'MC.jsonl'")
quoted_source(base/'train_rfm_lw.log','replay MC=1250 K23=375')
add(base/'rfm_lw_run/best_rfm_lw.pt','M1_v3 initialization, 1250 DRACO in MC replay pool','train_rfm_lw.py 355–382, train_rfm_lw.log 2')
quoted_source(base/'train_rfm_lw_v2_conv.py','rfm_lw_run/best_rfm_lw.pt')
add(base/'rfm_lw_v2_run/best_rfm_lw_v2.pt','warm start from RFM-LW v1 and MC replay','train_rfm_lw_v2_conv.py 194–219')
cond=base/'dir3_cond_rfm_lw_20261222'
quoted_source(cond/'train_cond_rfm_lw.py','rfm_lw_v2_run/best_rfm_lw_v2.pt')
add(cond/'best_cond_rfm_lw.pt','frozen RFM-LW v2','dir3_cond_rfm_lw_20261222/train_cond_rfm_lw.py 571–581')
quoted_source(w14/'train_rfmcofold_omni.py','rfm_lw_v2_run/best_rfm_lw_v2.pt','mc_replay = [')
for label in ('omni_temp_rnp0','omni_temp_rnp10_k23','omni_temp_rnp15','omni_temp_rnp30'):
    f=w14/('train_'+label+'.log')
    quoted_source(f,'mc_replay=1099','Warm-started')
    add(w14/'runs'/label/'best_rfm_omni.pt','RFM-LW v2 warm start, 1099 MC replay pool',f.name+' 3–4')
pilot={'pilot_A_s1':'pilot_A_pure0_s1','pilot_A_s2':'pilot_A_pure0_s2',
       'pilot_B_s1':'pilot_B_anneal_s1','pilot_B_s2':'pilot_B_anneal_s2','pilot_C_s1':'pilot_C_protect_s1',
       'pilot_D_s1':'pilot_D_film_s1','pilot_D_s2':'pilot_D_film_s2','flagship_B_temporal_48k':'flagship_B_temporal_48k',
       tag:tag}
for logname,run in pilot.items():
    f=w/(logname+'.log')
    quoted_source(f,run,'manifest=temporal','mc=1003','strict_neg=40, mc=24')
    meta=document(w/'runs'/run/'DONE.json')
    assert meta['manifest']=='temporal' and all(z['dev']['f_mc']>0 for z in meta['history'])
    add(w/'runs'/run/'best_scratch.pt','MC replay pool and 10% MC developer score',f.name+' 1–2, DONE.json')
quoted_source(base/'wave21_real_cryoem_and_shape_20261224/extract_and_infer_rfmcofold_wave21.py','sweetspot_B_temporal_14k/best_scratch.pt')
table('model_inventory',alternatives)
# A count of pool exposures does not establish a per-update optimizer trace.
group_counts=Counter(z['role'] for z in assigned)
alias_state=defaultdict(set)
for z in aliases:alias_state[z['state']].add(z['pdb'])
assert group_counts['mc_pool']==1003 and group_counts['score_mc']==24
assert group_counts['pure_pool']==1095 and group_counts['structured_rnp_pool']==596
assert group_counts['score_pure']==31 and group_counts['monitor_negative']==40
assert group_counts['aux_pool']==674 and group_counts['cb_pool']==2031
assert alias_state['post21_alias']=={'8SXL','8CF2','8R62','8R63'}
assert alias_state['outside_window_or_absent']=={'9YD3'}
flagged=any(x['date_check']!='pre_cutoff' for x in assigned)
assert flagged and all(z['mc_term']>0 for z in score)
summary=dict(decision='FAIL' if flagged else 'PASS',policy='All training and selection label sources must be documented by 2021-09-30',
              reasons=['DRACO 2025 MC source in training pool and model selection',
                       'K23 4 post-cutoff aliases and 1 unresolved alias, primary accessions pre-cutoff',
                       'CB and auxiliary training source versions identified, all upstream release dates not locally certified'],
              checkpoint_sha=digest(ck/'best_scratch.pt'),seed=done['seed'],tag=tag,best_step=done['best_step'],
              selection_score=done['best_dev_score'],MC_dev_weight=0.1,
              best_step_omit_MC_term=max(score,key=lambda d:d['S_minus_mc'])['step'],
              n_manifests=len(streams),n_records=len(assigned),n_chains=sum(x['n_chains'] for x in assigned),
              pool_roles=group_counts,
              main_n_train=len(streams['train']),main_n_dev=len(streams['dev']),
              main_max_train=max(r['release_date'] for r in streams['train']),
              main_max_dev=max(r['release_date'] for r in streams['dev']),
              date_mismatches=[(r['pdb'],r['release_date'],dates[r['pdb'].upper()]) for f in ('train','dev') for r in streams[f]
                               if r['release_date']!=dates[r['pdb'].upper()]],
              k23_unique_representatives=len({z['primary'] for z in aliases}),
              k23_unique_including_aliases=len({z['pdb'] for z in aliases}),
              k23_max_primary=max(z['release'] for z in aliases if z['representative']),
              k23_alias_flags={k:sorted(s) for k,s in alias_state.items() if k!='pre'},
              w0_identity_count=sum(bool(x['matched_PDB_ID']) for x in summary_hits),
              full_sequence_targets=sorted({z['target'] for z in hits if z['full_equal']}),
              k20_targets=sorted({z['target'] for z in hits}),sequence_hit_streams=sorted({z['stream'] for z in hits}),
              n_full_chain_occurrences=sum(z['full_equal'] for z in hits if z['view']=='chain'),
              n_k20_chain_occurrences=sum(1 for z in hits if z['view']=='chain'),
              n_mother_occurrences=sum(1 for z in hits if z['view']=='uncut_mother'),
              alternative_or_requested_2d_candidates=len(alternatives),
              n_verified_pre_cutoff_candidates=sum(x['decision']=='PASS' for x in alternatives))
payloads['decision.json']=json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True)+'\n'
payloads['sources.sha256']=''.join(f'{h}  {filelist(p)}\n' for p,h in sorted(inputs.items(),key=lambda t:filelist(t[0])))
for name,body in payloads.items():
    p=out/name
    if emit:
        with p.open('xb') as f:f.write(body.encode())
    else:
        assert p.read_bytes()==body.encode(),name
print('audit computed' if emit else 'audit reproduced',len(inputs),'source file hashes',len(payloads),'output files')
print('strict time gate',summary['decision'],'records',summary['n_records'],'chains',summary['n_chains'])
