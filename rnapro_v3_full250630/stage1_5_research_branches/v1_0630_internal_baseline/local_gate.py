"""CPU/GPU diagnostic read boundary. Run only in the fixed Node C environment."""
from __future__ import annotations
import ast, builtins, collections, contextlib, datetime as dt, gzip, hashlib, io, json, os, pickle, re, sys
from pathlib import Path
from typing import Any

E=Path(__file__).resolve().parent
C=E.parent
H=C.parent
ROOT=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh')
PT=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3')
RT=Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset')
P=H/'phase0_full250630'
OLD=H/'nodeC_stage0'
FULL=OLD/'rfm_v4_full_export'
RN0=H/'nodeA/rnet2_cache_w0_46'
RN1=P/'rnet2_v4_union744'
RN=OLD/'rnet2_s_only_unit_check'
FR=ROOT/'group_sync_20261218/work_codex2/phase0_362/freeze02_3500'
T=ROOT/'work_nodeB/T001_highcap_msa_rfm/code'
V1=ROOT/'work_protenix_v1_0630_20261226'
V2=V1/'v2_clean'
P2=ROOT/'work_phase2_20261225/p2_data'
W=ROOT/'work_protenix_v2_rna_20261224'
OM=W/'omniv21_work'
PY=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python')
CODE=[PT,P,RN,H/'shared_code',T,V1/'v1_core',V2/'core',V2/'dev_post_waveB',P2,W,OM]
MODEL='protenix_base_20250630_v1.0.0'
HOST=PT/'checkpoint'/f'{MODEL}.pt'
HOST_SHA='e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611'
RFM_SHA='8963fbd58a1bf85b599251c6547a579aab176f20323a4cd601d227329bfeb1b7'
RNET_W='06b5b78b2fef3932ec459d32839b3aeef22c7e384373fbddc2ec608b296d6128'
CUTOFF=dt.date(2025,6,30)
RMAP=P/'stage0_shards/sourcemap357.jsonl'
MSA=P/'stage0_shards/rna_msa_sequence357.json'
DATES=RT/'common/release_date_cache.json'
SEQ=RT/'common/seq_to_pdb_index.json'
OBSOLETE=RT/'common/obsolete_to_successor.json'
BIND=FULL/'bindings_full_6107.json'
CAT=FR/'catalog.jsonl'
PINS={
 P/'guard351.py':'c9b33e820b7b56b03c208d783ba30d8e9fe41d66ace74ab261951487fbc47dcc',
 T/'t001_dataset.py':'402a529a9724ef183485f151b7d568a0a58029441c081e48ed298fa4fa090d4a',
 P2/'p2_assembly_dataset.py':'79520da5b4e3d9eb04a9ccb6f884729d211df9bf0978759d201c602ceaddce04',
 OM/'stage1f_omniv2_msa_train.py':'78ff6d2c6239d4ce07a0641bd03a9f8729cf50f726d17978b1e5898d594dc885',
 CAT:'5085487120dfb0ac289c7f6d11ae26a6049028dc35bce20e32de4141398fbe0a',
 FR/'SHA256SUMS':'35949c1ddd79f50765cae8778728018abca08556e36b046a0d29a5a209603283',
 DATES:'8b1ef12ddc01a0d5eb2d388c77ded91aa906eebce7440726c57b6f8d1a3ec142',
 OBSOLETE:'2bc08348d0efba438c109bb27be6fa25b611d371c60b8a8da3de387a4a0698ad',
 SEQ:'c5ec011e2087f8e642d53552763c6d632430d1c677776bc0222a51e834829aa4',
 MSA:'ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb',
 RMAP:'310ebcd14a262ac399cff738a4c5ed05a6b91a66635a5d4c26f42b8c8de1667c',
 BIND:'05a91abd4affdeb9031e277ae67e759d38c75f6366ee6b75a8c63667dc3a60d8',
 FULL/'SHA256SUMS':'308933d8491e3fc4d3bcee193d50c6dcafe23ebd71946d28cc5c4ba7b7f204e0',
 P/'rfm_v4_teachers_ledger.json':'40496bb6a6ff31ec167398e8d2d2761fc2c0667d504e3072331f9ae247bc7140',
 RN0/'SHA256SUMS':'8245e6f8fc36aa5e42d7ee31fed8c50eebbc49ff642ede8b4383466b59b6ff78',
 RN1/'SHA256SUMS':'9df1ce52cd18ad8d7009e8512ed9f2585ead94d661fa884acc5e9e65bf2bf266',
 RN0/'rnet2_cache_manifest.json':'8b8c7497e0c305fdd3e1cf6599e93884fd676d703ddfcdba4cb361640086c312',
 RN1/'manifest.json':'482028363d5cb002ae036edf38144f5467215923d352b389b41a528cdcfc1cc6',
 RN/'rnet2_s_only_branch.py':'1eac9563f53da8cf44f5f57a634994a7b16f83ec13eba7b0f511aa0c62b5f655',
 P/'unified_model_v3_j2.py':'0d1e14068c1a481a77cfd7580665ee277fb63d9443bf4401c5476595fd040a32',
 P/'rfm_v4_provider.py':'d5df621ee6ac33a2b740e4bbd5e78754c0f1fbbf2bbab4eba6a6a1d9d625e582',
}
def need(ok, why):
    if not ok: raise ValueError(why)
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(x):return (json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode()
def strict(b):
    def pairs(items):
        out={}
        for k,v in items:
            need(k not in out,'duplicate key');out[k]=v
        return out
    return json.loads(b,object_pairs_hook=pairs,parse_constant=lambda v:need(False,'nonfinite'))
def date(s):
    need(isinstance(s,str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}',s),'invalid date')
    v=dt.date.fromisoformat(s)
    need(v<=CUTOFF,'date outside approval')
    return v
def file_sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def exact(p,digest):
    need(p.resolve()==p,'alias disallowed')
    b=p.read_bytes()
    need(sha(b)==digest,'unexpected digest on '+p.name)
    return b
def pinned(p):return exact(p,PINS[p])
def sums(b):
    out={}
    for line in b.decode().splitlines():
        h,k=line.split('  ',1)
        need(re.fullmatch('[a-f0-9]{64}',h) and k not in out,'invalid manifest')
        out[k]=h
    return out
def setup():
    need(sys.flags.optimize==0 and sys.flags.dont_write_bytecode,'require -B without optimization')
    need(Path(sys.executable)==PY and Path.cwd()==E and E==Path(os.environ['E']),'wrong cwd or interpreter')
    for k,v in dict(PROTENIX_ROOT_DIR=RT,PYTHONHASHSEED=0,NVIDIA_TF32_OVERRIDE=0,CUBLAS_WORKSPACE_CONFIG=':4096:8',LAYERNORM_TYPE='torch',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True').items():
        need(os.environ.get(k)==str(v),'environment mismatch: '+k)
    for k in ['HOME','TMPDIR','TMP','TEMP','XDG_CACHE_HOME','TORCH_HOME','CUDA_CACHE_PATH','TRITON_CACHE_DIR','NUMBA_CACHE_DIR','MPLCONFIGDIR']:
        need(Path(os.environ[k]).resolve().is_relative_to(C/'ops'),'cache outside ops')
    sys.path[:]=list(map(str,CODE))+[x for x in sys.path if x not in set(map(str,CODE))]

def eligible(dates,q,when,obsolete,p):
    return bool(re.fullmatch(r'[a-z0-9]{4}',p) and p!=q and p not in obsolete and p in dates and
                dates[p]<=min(when-dt.timedelta(days=60),CUTOFF))

class Positive:
    def __init__(self,dates):self.dates=dates
    def __contains__(self,p):return p.lower() not in self.dates

class Boundary:
    """Project data files default to deny. A cache donor is filtered before its first open."""
    def __init__(self):
        self.allowed=set(PINS)|{HOST}
        self.dates={}
        self.query=None
        self.sequence_paths=set()
        self.expected=None
        self.extra={}
        self.opened=[]
        self.denied=[]
        self.code=set()
        self.raw_open=builtins.open
        sys.addaudithook(self.guard)
    def local(self,p):
        return p.is_relative_to(E) or any(p.is_relative_to(C/'ops'/d) for d in ('home','tmp','cache'))
    def guard(self,event,args):
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=os.fsdecode(args[0])
        if path.startswith(('/dev/','/sys/','/proc/')):return
        p=Path(path).absolute()
        if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_CREAT|os.O_TRUNC):
            if not self.local(p.resolve()):raise PermissionError('write outside isolated area')
            return
        if not path.startswith('/inspire/') and not p.is_relative_to(H):return
        if self.local(p):return
        if p.is_relative_to(PY.parents[1]):return
        if p in self.allowed:return
        if p.suffix in ('.py','.pyc','.so','.pyi') and (p.is_relative_to(PT) or p.parent in CODE or (p.parent.name=='__pycache__' and p.parent.parent in CODE)):
            if p.suffix=='.py':self.code.add(str(p))
            return
        self.denied.append(p.suffix)
        raise PermissionError('unapproved external read (suffix only): '+p.suffix)
    def metadata(self):
        for src in (MSA,RMAP,SEQ,DATES,OBSOLETE):pinned(src)
        src=strict(pinned(DATES))
        for k,v in src.items():
            try:t=date(v.get('release_date') if isinstance(v,dict) else v)
            except (TypeError,ValueError):continue
            self.dates[k.lower()]=t
        self.obsolete={k.lower()for k in strict(pinned(OBSOLETE))}
        self.protein=strict(pinned(SEQ))
        self.rna=strict(pinned(MSA))
        self.rna_source={r['key']:r for r in map(strict,pinned(RMAP).splitlines())}
        need(sums(pinned(FR/'SHA256SUMS'))['catalog.jsonl']==PINS[CAT],'catalog binding')
        table=list(map(strict,pinned(CAT).splitlines()))
        self.catalog={r['pdb_id']:r for r in table}
        need(len(self.catalog)==len(table)==8516,'catalog count')
    def preflight(self,row):
        p=row['pdb_id']
        need(re.fullmatch('[0-9a-z]{4}',p) and self.catalog.get(p)==row,'unapproved target')
        need(row['domain'] in ('RNA','RNP','MIXED'),'domain')
        d=date(row['release_date'])
        need(row['parser_release']==d.isoformat() and self.dates.get(p)==d,'public/query dates disagree')
        path=RT/'mmcif_bioassembly'/f'{p}.pkl.gz'
        need(str(path)==row['bioassembly_pkl'] and re.fullmatch('[a-f0-9]{64}',row['pkl_sha256']),'source path')
        return path
    def begin(self,row):
        path=self.preflight(row)
        self.allowed.add(path)
        raw=exact(path,row['pkl_sha256'])
        doc=pickle.loads(gzip.decompress(raw))
        p=row['pdb_id']
        need(doc['pdb_id'].lower()==p and doc['release_date']==row['release_date'],'PKL identity')
        need(len(doc['token_array'])==row['n_tokens'] and len(doc['atom_array'])==row['n_atoms'],'PKL dimensions')
        self.query=(p,date(row['release_date']))
        self.sequence_paths=set()
        self.rna_paths={}
        self.opened=[]
        for entity,t in doc['entity_poly_type'].items():
            seq=doc['sequences'][entity]
            if t=='polyribonucleotide':
                k=sha(seq.encode())
                source=self.rna_source[k]
                sid=source['source']
                need(re.fullmatch(r'[0-9a-z]{4}_[0-9A-Za-z]+',sid) and self.rna[seq]==[sid],'RNA 357 mapping')
                need(sid[:4] in self.dates,'RNA 357 source missing approved public date')
                f=RT/'rna_msa/msas'/sid/(sid+'_all.a3m')
                self.rna_paths[f]=source['source_sha']
                self.sequence_paths.add(f)
            if t=='polypeptide(L)':
                folder=str(self.protein[seq])
                need(re.fullmatch(r'[0-9A-Za-z_-]+',folder),'unsafe protein directory')
                for filename in ('pairing.a3m','non_pairing.a3m','hmmsearch.a3m','concat.hhr'):
                    self.sequence_paths.add(RT/'mmcif_msa_template'/folder/filename)
        return doc
    @contextlib.contextmanager
    def checked_reads(self):
        def checked(name,mode='r',*args,**kwargs):
            if not isinstance(name,(str,os.PathLike)):return self.raw_open(name,mode,*args,**kwargs)
            p=Path(name).absolute()
            if not p.is_relative_to(RT):return self.raw_open(name,mode,*args,**kwargs)
            if p in (SEQ,DATES,OBSOLETE):data=pinned(p)
            else:
                need(self.query is not None and mode in ('r','rb'),'not in query')
                if p.parent==RT/'prot_template_cache':
                    need(re.fullmatch(r'[0-9a-z]{4}_[0-9A-Za-z]+\.pkl',p.name),'template name')
                    need(eligible(self.dates,*self.query,self.obsolete,p.name[:4]),'template not allowed')
                else:need(p in self.sequence_paths,'unapproved query feature')
                need(p.resolve()==p,'no source aliases')
                self.allowed.add(p)
                try:data=p.read_bytes()
                finally:self.allowed.remove(p)
                digest=sha(data)
                if p in self.rna_paths:need(digest==self.rna_paths[p],'RNA 357 source changed')
                key=str(p.relative_to(RT))
                if self.expected is not None:need(self.expected.get(key)==digest,'unsigned or changed feature')
                need(self.extra.setdefault(key,digest)==digest,'feature changed in process')
                self.opened.append(key)
            return io.BytesIO(data) if 'b' in mode else io.StringIO(data.decode(kwargs.get('encoding') or 'utf8'))
        try:
            builtins.open=checked
            yield
        finally:builtins.open=self.raw_open

