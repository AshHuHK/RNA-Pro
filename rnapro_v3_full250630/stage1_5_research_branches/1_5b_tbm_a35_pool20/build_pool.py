"""Build A35 only from the signed seqonly ledger and its signed per-sequence staging records."""
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
import math
import multiprocessing as mp
import pickle
from common15b import *

def pure(path, pin, names, ns):
    tree = ast.parse(check(path,pin).read_text())
    nodes = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    for n in tree.body:
        if isinstance(n, ast.Assign) and n.targets[0].id in names:
            ns[n.targets[0].id] = ast.literal_eval(n.value)
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), 'exec'), ns)
    require(names <= ns.keys(), 'pure ABI functions')

def load_sources():
    global index, queries, lib, cm, coords, candidates, staging, catalog, folds
    cpu_only()
    manifest = read(check(OLD/'accepted/manifest.json','8731870aac1dd489fb3b385884272c20de638a5b09f85f4cbe76c2a55e3b962c'))
    index = read(check(OLD/'accepted/index.json',manifest['index']))
    check(OLD/'policy.json',manifest['policy'])
    staging = read(check(STAGE/'retrieval.json',manifest['retrieval']))['hits']
    queries = {q['key']:q for q in rows(check(STAGE/'queries.jsonl','d96b1f70cb9d52247e8d1a9a62e096a2502bb99cdbbf06fd803e1c8d15cb3c61'))}
    catalog = {q['pdb_id']:q for q in rows(check(FZ/'catalog.jsonl',manifest['catalog']))}
    folds = {q['pdb_id']:q['component'] for q in rows(check(FZ/'folds.jsonl','e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438'))}
    require(catalog.keys()==folds.keys() and len(catalog)==8516,'catalog')
    lib = read(check(FZ/'tbm/library.json',manifest['lib']))
    coords = np.load(check(FZ/'tbm/observed.npy',manifest['coords']),mmap_mode='r',allow_pickle=False)
    cm = read(check(STAGE/'cm/hits_strict.json',manifest['cm60']))
    require(len(index)==9572 and index.keys()==queries.keys() and len(lib)==9557,'query count')
    require(set(staging)==set(cm)=={q['sha'] for q in queries.values()},'stage coverage')
    global need
    need = require
    pure(ADAPTER/'retrieval.py','14bdf7f1282a7d052a3e9c7665d8362cf6298f37796c47ac8b91a2cb73009498',{'mapping','std'},globals())
    pure(ADAPTER/'adapter.py','375dd8bc18e4b6f63d331214043b521abfc05eaadb2cef1d511e597bb37f5ce7',
         {'rfam_ok','source_check','decision','TYPES','VECTOR','materialize'},globals())
    pure(WORK/'phase0_346/rfam347.py','abe8587c7b647ba0c754b3a2bfe1c0d5ec81653a15254e93dc2a34c2e6e340ab',{'match'},globals())
    candidates = defaultdict(list)
    ranks = Counter()
    for p in rows(check(OLD/'ledger/candidates.jsonl',manifest['candidates'])):
        k = p['key']
        ranks[k]+=1
        require(p['rank']==ranks[k]<=20 and k in queries and p['sub_tier']=='frozen_rule',k)
        require(decision(p)==p['frozen_reason'] and p['gate_pass']==(p['frozen_reason']=='pass'),k)
        if p['gate_pass']:
            require(.35<=p['seq_id']<=.95 and p['slot']==(len(candidates[k]) if len(candidates[k])<4 else None),k)
            candidates[k].append(p)
    for k in queries:
        require(index[k]['hit_pool_rows']==[v['pool_row'] for v in candidates.get(k,[])[:4]], k)
    print('Frozen ledger rows',sum(ranks.values()),'positive chains',len(candidates),flush=True)

def render(q, proofs, hits):
    k = q['key']
    n = len(hits)
    require(len(proofs)==n and 1<=n<=20 and len({p['pdb'] for p in proofs})==len({p['seq_sha256'] for p in proofs})==n,k)
    arr = materialize(q,hits)
    require(set(arr)==set(TYPES)|set(VECTOR),k)
    for name,v in arr.items():
        shape = (n,q['L'],*TYPES[name][2]) if name in TYPES else (n,)
        dtype = TYPES[name][1] if name in TYPES else VECTOR[name]
        require(v.shape==shape and v.dtype==np.dtype(dtype) and np.isfinite(v).all(),(k,name))
    require(not arr['missing_rinalmo'].any() and np.array_equal(arr['mapped_mask'],arr['template_index']>=0),k)
    ordered = []
    for j,(p,z) in enumerate(zip(proofs,hits,strict=True)):
        source_check(z)
        row = p['pool_row']
        r = lib[row]
        require(z['row_i']==r['row']==row and z['has_ri'] and z['ok'] and z['is_std'],k)
        require(q['pdb']==p['query_pdb']!=p['pdb']==z['pdb']==r['pdb'] and q['aid']==p['aid'] and q['L']==p['L'],k)
        require(q['alias']!=p['alias']==r['alias'] and q['sha']!=p['seq_sha256']==r['seq_sha256']==z['seq_sha']==sha(r['seq'].encode()),k)
        require(r['length']==p['T'] and q['L']/2<=p['T']<=2*q['L'] and r['asym_id_int']==p['donor_aid'],k)
        require(r['release_date']==p['release']==z['release_date']<=r['last_local_revision']==p['revision']==z['last_local_revision']<=q['cut']==p['query_cutoff'],k)
        require(r['pkl_sha256']==p['pkl_sha256'] and r['snapshot_sha256']==p['snapshot_sha256']==z['snapshot_sha256'],k)
        require(p['rfam']==match(cm[q['sha']],cm[r['seq_sha256']]) and p['t3_score']==z['t3'] and p['features']==z['feats'],k)
        m = arr['template_index'][j]
        mh = sha(m.astype('<i4').tobytes())
        require(mh==p['mapping_sha256'],k)
        a,b,d = mapping(q,r,m,coords)
        require((a,b,d)==(p['n_match'],p['n_aligned'],p['n_direct'])==(z['n_match'],z['n_aligned'],z['n_direct']),k)
        require(p['seq_id']==a/b and arr['seq_id'][j]==np.float32(a/b) and arr['coverage'][j]==np.float32(d/q['L']),k)
        mask = arr['atom_mask'][j]
        require(mask[:,2].sum()==d and not mask[m<0].any() and not (arr['align_conf'][j,~mask[:,2]]>0).any(),k)
        for atom in range(4):
            ok = mask[:,atom]
            require(np.array_equal(arr['coords'][j,ok,atom],coords[r['offset']+m[ok],atom]),(k,j,atom))
        ordered.append([row,r['pdb'],r['asym_id_int'],r['seq_sha256'],mh,z['t3'],a/b,r['release_date'],r['last_local_revision'],r['snapshot_sha256']])
    old = payload(OLD/'accepted', index[k])
    require(set(old)==set(arr) and all(v.dtype==arr[f].dtype and np.array_equal(v,arr[f][:4]) for f,v in old.items()),k)
    buf = io.BytesIO()
    np.savez_compressed(buf,**arr)
    data = buf.getvalue()
    rel = f'npz/{k[:2]}/{k}.npz'
    write(POOL/rel,data)
    return dict(ordered=ordered,relpath=rel,payload_sha256=sha(data),nbytes=len(data))

def pack_sequence(h):
    blob = (STAGE/'staging'/(h+'.pkl')).read_bytes()
    require(sha(blob)==staging[h], 'staging SHA')
    result = {}
    for q,info,standard,unused_near in pickle.loads(blob):
        k=q['key']
        require(q==queries[k] and h==q['sha']==sha(q['seq'].encode()) and k not in result,k)
        proofs = candidates.get(k,[])
        hits = [z for z in standard if z['row_i'] in {p['pool_row'] for p in proofs}]
        require([z['row_i'] for z in hits]==[p['pool_row'] for p in proofs],k)
        result[k]=render(q,proofs,hits) if hits else dict(ordered=[],payload_sha256=None,relpath=None,nbytes=0)
    return result

def components(packed):
    parent = {r:r for r in folds.values()}
    def root(v):
        while parent[v]!=v:
            parent[v]=parent[parent[v]]
            v=parent[v]
        return v
    donors,positive = set(),set()
    for k,v in packed.items():
        p=queries[k]['pdb']
        for _,t,*rest in v['ordered']:
            donors.add(t)
            positive.add(p)
            a,b=sorted((root(folds[p]),root(folds[t])))
            parent[b]=a
    comps={p:root(g) for p,g in folds.items()}
    data=[dict(pdb=p,exact=folds[p],component=g,positive=p in positive,donor=p in donors) for p,g in sorted(comps.items())]
    dump(POOL/'components.jsonl',data)
    return comps,dict(donors=len(donors),positive_pdb=len(positive),positive_roots=len({comps[p] for p in positive}),all_roots=len(set(comps.values())))

def main():
    load_sources()
    require(not (POOL/'SHA256SUMS').exists(),'use a clean work tree')
    packed={}
    with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as workers:
        for i,group in enumerate(workers.map(pack_sequence,sorted(staging),chunksize=6),1):
            require(packed.keys().isdisjoint(group),'duplicate chain')
            packed.update(group)
            if i%500==0: print(i,len(packed),flush=True)
    require(packed.keys()==index.keys(),'staged query keys')
    comps,counts=components(packed)
    meta=[]
    for k,v in sorted(packed.items()):
        q = queries[k]
        p = q['pdb']
        assembly = catalog[p]
        c, = [c for c in assembly['rna_chains'] if c['asym_id_int']==q['aid']]
        require(c['len']==q['L'] and c['seq_sha256']==q['sha'] and c['entity_id']==q['entity_id'],k)
        require(q['date']==assembly['parser_release']==assembly['release_date']<='2025-06-30',k)
        require(q['cut']==(date.fromisoformat(q['date'])-timedelta(days=60)).isoformat(),k)
        meta.append(dict(key=k,pdb=p,aid=q['aid'],L=q['L'],entity=q['entity_id'],release=q['date'],cut=q['cut'],
                         query_sha256=q['sha'],query_assembly_sha256=assembly['pkl_sha256'],root=comps[p],pool_k=len(v['ordered']),
                         ordered=v['ordered'],old_prefix_payload_sha256=index[k]['payload_sha256']))
    dump(POOL/'metadata.jsonl',meta)
    emit(POOL/'index.json',{o['key']:dict(key=o['key'],pdb=o['pdb'],aid=o['aid'],seq_sha256=o['query_sha256'],L=o['L'],
        K=o['pool_k'],relpath=packed[o['key']]['relpath'],payload_sha256=packed[o['key']]['payload_sha256']) for o in meta})
    counts.update(queries=len(meta),positive_chains=len(candidates),empty=len(meta)-len(candidates),
                  slots=sum(o['pool_k'] for o in meta),prefix=sum(min(4,o['pool_k']) for o in meta))
    require(counts==dict(donors=906,positive_pdb=1861,positive_roots=68,all_roots=2448,queries=9572,
                          positive_chains=2520,empty=7052,slots=24681,prefix=7873),counts)
    emit(POOL/'build.json',dict(**counts,scope='Wave-1 CPU only. A35 SeqOnly, frozen_rule_control, no production registration.',
         ledger=digest(OLD/'ledger/candidates.jsonl'),stage_manifest=digest(STAGE/'retrieval.json'),old_index=digest(OLD/'accepted/index.json'),
         build_code=digest(HERE/'build_pool.py'),common=digest(HERE/'common15b.py'),payload_bytes=sum(v['nbytes'] for v in packed.values())))
    print(counts,seal(POOL))

if __name__=='__main__':
    main()
