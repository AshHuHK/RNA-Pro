"""Independent FoldBench prediction/CLI I/O audit, with no reference or package imports."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import time

import gemmi
import numpy as np

D = Path(__file__).resolve().parent
P = D.parent
TEAM = P.parents[1]
ROOT = TEAM.parent
assert D.name == "check" and P.name == "hp3_w2_foldbench_v2"
assert sys.dont_write_bytecode and __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert Path(os.environ["TMPDIR"]).resolve().parent == D
assert Path(os.environ["XDG_CACHE_HOME"]).resolve().parent == D
F = np.float32
INPUT_JSON = TEAM/"audits/hp3_w1_audit/foldbench_inputs.json"
INPUT_SHA = '5fe2525059e93836b010f9f6f0099ecc6df68c97ff3252740002ec19d4fe0102'
IDS = tuple(f'fb{n:02d}' for n in range(1, 10))
SENSITIVITY = {'fb03', 'fb09'}
SEEDS = (20270201, 20270202, 20270203)
MODES = ('v31', 'v4_allh')
REPEATS = ('first', 'repeat')
AA = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
              'ARNDCQEGHILKMFPSTWYV', strict=True))
CART = ('cartn_x', 'cartn_y', 'cartn_z')
FLOAT = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')
SEPARATORS = re.compile(rb'(?:[\x20\t\r\n]+|#[^\r\n]*)+')
AS_STRING = gemmi.cif.as_string
SOURCES = {}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(path):
    # Only fixed layout inputs may enter this process. Never follow a path from a receipt.
    require(path.resolve().is_relative_to(P.resolve()) or path == INPUT_JSON, "unexpected source")
    b = path.read_bytes()
    name = str(path.relative_to(ROOT))
    require(SOURCES.setdefault(name, sha(b)) == sha(b), f"input changed {path.name}")
    return b


def number(x):
    v = float(x)
    require(math.isfinite(v), "nonfinite JSON number")
    return v


def strict_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def decode(b):
    return json.loads(b, parse_constant=number, parse_float=number, object_pairs_hook=strict_object)


def inputs():
    b = read(INPUT_JSON)
    require(sha(b) == INPUT_SHA, "unfrozen sequence list")
    result = {}
    for item in decode(b):
        chains = []
        for entity in item['sequences']:
            ((kind, desc),) = entity.items()
            require(kind in {'proteinChain', 'rnaSequence'}, "unexpected entity")
            chains.extend([(kind,desc['sequence'])] * desc['count'])
        result[item['name']] = chains
    require(tuple(result) == IDS, "unexpected panel order")
    return result


def cif_number(t):
    value = AS_STRING(t)
    require(FLOAT.fullmatch(value), "invalid CIF numeral")
    return value


def mask_original(raw, line, tags, values, coord_indices):
    """Cross-check Gemmi's raw lexemes starting at its reported atom-loop line.

    Replace coordinate number spans only for a comparison hash. Whitespace, the
    quotes around numbers, comments, category layout and every other byte remain.
    """
    rows = raw.splitlines(keepends=True)
    p = sum(map(len,rows[:line-1]))
    first = re.match(rb'[ \t]*loop_',raw[p:],flags=re.I)
    require(first is not None, "atom loop location")
    p += first.end()
    ncol = len(tags)
    masked = hashlib.sha256()
    prev = 0
    for j,text in enumerate(tags+values):
        separators = SEPARATORS.match(raw,p)
        require(separators is not None, "atom field separator")
        p = separators.end()
        lex = text.encode()
        require(raw.startswith(lex,p), f"Gemmi lexical disagreement at token {j}")
        q = p + len(lex)
        if j >= ncol and j % ncol in coord_indices:
            quote = int(lex[:1] in (b"'",b'"'))
            masked.update(raw[prev:p+quote])
            masked.update(b'\0')
            prev = q-quote
        p = q
    masked.update(raw[prev:])
    return masked.hexdigest()


@dataclass
class Prediction:
    body: bytes
    mask_sha: str
    metadata_sha: str
    identity_sha: str
    bfactor_sha: str
    plddt: np.ndarray
    xyz: np.ndarray
    numbers: np.ndarray
    protein: np.ndarray
    entities: dict
    n_metadata: int


def parse(body, expected):
    doc = gemmi.cif.read_string(body)
    require(len(doc) == 1, "CIF must have one block")
    block = doc.sole_block()
    require(bool(block.name), "unnamed block")
    # Include each category and field in its received order, including unknown fields.
    meta = hashlib.sha256()
    def fingerprint(obj):
        meta.update(json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode())
        meta.update(b'\0')
    fingerprint(block.name)
    field_count = 0
    atom = None
    for item in block:
        if item.pair is not None:
            require(not item.pair[0].lower().startswith('_atom_site.'), "split atom category")
            fingerprint(item.pair)
            field_count += 1
        else:
            require(item.loop is not None, "unexpected save frame")
            loop = item.loop
            tags = list(loop.tags)
            fingerprint(tags)
            if any(t.lower().startswith('_atom_site.') for t in tags):
                require(atom is None and all(t.lower().startswith('_atom_site.') for t in tags),
                        "ambiguous atom category")
                atom = item.line_number,tags,list(loop.values)
                fingerprint('atom_rows')
            else:
                fingerprint(loop.values)
                field_count += len(loop.values)
    require(atom is not None, "missing atom loop")
    line,tags,values = atom
    idx = {tag.split('.',1)[1].lower():j for j,tag in enumerate(tags)}
    width = len(tags)
    require(len(idx) == width and len(values)>0 and len(values)%width==0, "atom category width")
    required = {'id','label_asym_id','label_comp_id','label_seq_id','label_atom_id',
                'type_symbol','b_iso_or_equiv',*CART}
    require(not required-set(idx), f"missing atom fields {required-set(idx)}")
    axis = {idx[t] for t in CART}
    keep = [j for j in range(width) if j not in axis]
    masked_sha = mask_original(body,line,tags,values,axis)
    chains = defaultdict(dict)
    coords, coord_text, prot, bf, b_tokens, identities = [],[],[],[],[],[]
    atom_ids, keys = set(), set()
    for start in range(0,len(values),width):
        row = values[start:start+width]
        def get(k):
            return AS_STRING(row[idx[k]])
        fingerprint([row[j] for j in keep])
        field_count += len(keep)
        chain,seq,comp,name,element,atomid = map(get,('label_asym_id','label_seq_id','label_comp_id',
                                                     'label_atom_id','type_symbol','id'))
        require(all([chain,seq,comp,name,element,atomid]), "missing atom identity")
        key = (chain, int(seq), name)
        require(atomid not in atom_ids and key not in keys, "duplicate atom")
        atom_ids.add(atomid)
        keys.add(key)
        identities.append((atomid,chain,seq,comp,name,element))
        require(comp in AA or comp in set('ACGU'), "noncanonical component")
        require(element.upper() not in ('H','D','T'), "not a heavy-atom model")
        require(chains[chain].setdefault(int(seq),comp)==comp, "mixed residue")
        require('label_alt_id' not in idx or not get('label_alt_id'), "altloc")
        require('pdbx_pdb_model_num' not in idx or get('pdbx_pdb_model_num')=='1', "multiple models")
        require('occupancy' not in idx or F(cif_number(row[idx['occupancy']]))==1, "partial occupancy")
        prot.append(comp in AA)
        b_tokens.append(row[idx['b_iso_or_equiv']])
        bf.append(cif_number(b_tokens[-1]))
        coord_text.append([row[idx[t]] for t in CART])
        coords.append([cif_number(q) for q in coord_text[-1]])
    layout = []
    for chain, by_id in chains.items():
        require(list(by_id) == list(range(1,len(by_id)+1)), "polymer numbering or row order")
        names = list(by_id.values())
        if all(n in AA for n in names):
            layout.append(('proteinChain',''.join(AA[n] for n in names)))
        else:
            require(all(n in set('ACGU') for n in names), "mixed polymer")
            layout.append(('rnaSequence',''.join(names)))
    require(Counter(layout) == Counter(expected), "chain set or sequence mismatch")
    xyz = np.asarray(coords,dtype=F)
    b = np.asarray(bf,dtype=F)
    require(np.isfinite(xyz).all() and np.isfinite(b).all() and ((b>=0)&(b<=100)).all(),
            "nonfinite coordinates or invalid pLDDT")
    entities = dict(rna_lengths=[len(s) for kind,s in layout if kind=='rnaSequence'],
                    n_rna=len(prot)-sum(prot),n_protein=sum(prot),n_ions=0,ligands=[],total=len(prot))
    return Prediction(body,masked_sha,meta.hexdigest(),sha(json.dumps(identities).encode()),
                      sha(json.dumps(b_tokens).encode()),b,xyz,np.asarray(coord_text),
                      np.asarray(prot),entities,field_count)


def verify_conf(source, conf):
    values = np.asarray(conf['per_atom_plddt'],dtype=F).reshape(-1)
    require(values.shape == source.plddt.shape and np.isfinite(values).all()
            and ((values>=0)&(values<=1)).all(), "invalid confidence vector")
    expected = np.round(values*F(100),decimals=2)
    error = np.max(np.abs(source.plddt-expected))
    require(error==0, f"confidence vs native B factors, max deviation {error}")
    return float(error)


def delta(source, target):
    require(source.entities==target.entities, "entity counts")
    require(source.identity_sha==target.identity_sha, "atom/chain row identity changed")
    require(source.bfactor_sha==target.bfactor_sha, "pLDDT lexical change")
    require(source.metadata_sha==target.metadata_sha, "metadata field changed")
    require(source.mask_sha==target.mask_sha, "non-coordinate byte change")
    require(source.n_metadata==target.n_metadata, "field count changed")
    x,y = source.xyz,target.xyz
    signed = x.view(np.uint32) != y.view(np.uint32)
    rewritten = source.numbers != target.numbers
    require(np.array_equal(rewritten,signed), "unchanged coordinate field reformatted")
    require(all(AS_STRING(str(z))==format(v,'.9g')
                for z,v in zip(target.numbers[signed],y[signed],strict=True)),
            "coordinate does not use the frozen FP32 round-trip format")
    protein = source.protein
    require(not signed[protein].any() and x[protein].tobytes()==y[protein].tobytes(),
            "protein coordinate changed")
    d = np.linalg.norm(y-x,axis=1)
    require(d.dtype==F and np.isfinite(d).all() and d.max()<=F(1.48001), "invalid movement or displacement cap")
    return dict(n_changed_atoms=int(signed.any(axis=1).sum()),n_changed_fields=int(signed.sum()),
                max_move=float(d.max()),rms_move=float(np.sqrt(np.mean(d*d,dtype=F))),
                protein_max_diff=float(d[protein].max()) if protein.any() else None,
                protein_bitwise=True,syntax_ok=True,metadata_ok=True,atom_order_ok=True,
                plddt_ok=True,precision_ok=True)


def verify_receipt(r,mode,source,target,moves,rc):
    require(r['operation']=='polish' and r['device']=='cpu' and r['mode']==mode
            and r['probe_policy']==r['pb_policy']=='off', "operation, mode, device or Probe policy")
    require(r['input_sha256']==sha(source.body) and r['output_sha256']==sha(target.body),
            "receipt input or output hash")
    require(r.get('entities')==source.entities, "receipt entities")
    require(r['status'] in ('accepted','unchanged','rollback') and not r.get('error'), "CLI error")
    require(isinstance(r['reasons'],list) and all(isinstance(x,str) and x for x in r['reasons']),"reasons")
    rejected = r['status']=='rollback'
    require(bool(r['reasons'])==rejected and rc==int(rejected), "status vs reasons or return code")
    before, after = r['before'],r['after']
    for data in (before,after):
        require(data['probe']['status']=='disabled' and data['frozen_move']==0 and data['lig_move']==0,
                "Probe or fixed atom movement")
        require(type(data['safe']) is bool and data['safe']==(not any(data[k] for k in
                ('nb20','link_bad','bond_bad','flipped'))), "inconsistent safety status")
    require(before['max_move']==0, "raw status reports movement")
    for key in ('max_move','rms_move'):
        require(abs(F(after[key])-F(moves[key]))<=F(2e-6), f"inconsistent {key}")
    if r['status']=='accepted':
        require(after['safe'] and not after['narrow'] and not before['safe']
                and r['candidate']==after and moves['n_changed_fields']>0, "inconsistent acceptance")
    else:
        require(source.body==target.body and before==after, "changed despite rollback or unchanged")
        if not rejected:
            require(before['safe'], "unchanged input did not pass preflight")


def verify_run(dirpath,mode,source,expected):
    out = read(dirpath/'polished.cif')
    rb = read(dirpath/'receipt.json')
    receipt = decode(rb)
    run = decode(read(dirpath/'run.json'))
    target = parse(out,expected)
    motions = delta(source,target)
    verify_receipt(receipt,mode,source,target,motions,run['returncode'])
    expected_sha = {'input_sha256':sha(source.body),'output_sha256':sha(out),'receipt_sha256':sha(rb)}
    for key,val in expected_sha.items():
        require(run[key]==val, f"run metadata {key}")
    require(type(run['returncode']) is int and isinstance(run['elapsed_s'],(float,int))
            and run['elapsed_s']>0, "timing or exit code")
    k,seed=dirpath.parents[2].name,int(dirpath.parents[1].name)
    require((run['id'],run['seed'],run['mode'],run['run'])==(k,seed,mode,dirpath.name),
            "run identity mismatch")
    require((run['status'],run['reasons'],run['error'])==(receipt['status'],receipt['reasons'],None),
            "run status mismatch")
    require(run['elapsed_s']==run['elapsed_ns']/1e9,"time conversion")
    require(run['wheel_sha256']=='6e8aae53d3ee8787b93d8ddc9401606a04fca550ab9d8c7e83db8a0d61a25536',
            "wheel hash mismatch")
    rawpath=P/'results'/k/str(seed)/'raw.cif'
    require(run['cmd'][1:]==['-m','hpolish_rna','polish','--in',str(rawpath),
            '--out',str(dirpath/'polished.cif'),'--audit-json',str(dirpath/'receipt.json'),
            '--mode',mode,'--device','cpu','--pb','off','--probe','off'], "command mismatch")
    stdout=read(dirpath/'stdout.log')
    stderr=read(dirpath/'stderr.log')
    require(stdout==rb and run['stdout_sha256']==sha(stdout),"stdout not identical to receipt")
    require(run['stderr_sha256']==sha(stderr),"stderr hash")
    names=sorted(['polished.cif','run.json','receipt.json','stdout.log','stderr.log'])
    expected=''.join(sha(read(dirpath/name))+'  '+name+'\n' for name in names).encode()
    require(read(dirpath/'SHA256SUMS')==expected, "invocation checksum mismatch")
    return dict(status=receipt['status'],reasons=','.join(receipt['reasons']),
                before_safe=receipt['before']['safe'],after_safe=receipt['after']['safe'],
                returncode=run['returncode'],elapsed_s=run['elapsed_s'],
                output_sha256=sha(out),receipt_sha256=sha(rb),**motions)


def tasks():
    for k in IDS:
        for seed in SEEDS:
            for mode in MODES:
                yield k,seed,mode


def output_dir(k,seed,mode):
    return P/'cli/outputs'/k/str(seed)/mode


def audit(task,sequences,cache):
    k,seed,mode = task
    rawdir = P/'results'/k/str(seed)
    outdir = output_dir(*task)
    pair = decode(read(outdir/'pair.json'))
    if (k,seed) not in cache:
        cache.clear()
        source = parse(read(rawdir/'raw.cif'),sequences[k])
        require(source.body == read(rawdir/'predictions'/(k+'_sample_0.cif')),
                'CLI input differs from native writer file')
        diff = verify_conf(source,decode(read(rawdir/'raw_conf.json')))
        cache[k,seed] = source,diff
    source,diff = cache[k,seed]
    base=dict(scope='additional2' if k in SENSITIVITY else 'primary7',
              category='interface_protein_rna' if source.protein.any() else 'monomer_rna',
              id=k,seed=seed,mode=mode,n_atoms=len(source.xyz),n_protein=source.entities['n_protein'],
              n_rna=source.entities['n_rna'],n_noncoord_fields=source.n_metadata,plddt_max_error=diff,
              input_sha256=sha(source.body),metadata_sha256=source.metadata_sha,
              noncoordinate_bytes_sha256=source.mask_sha,identity_sha256=source.identity_sha,
              plddt_tokens_sha256=source.bfactor_sha)
    runs = []
    for name in REPEATS:
        runs.append(dict(**base,run=name,**verify_run(outdir/name,mode,source,sequences[k])))
    for f in ('polished.cif','receipt.json'):
        require(read(outdir/'first'/f)==read(outdir/'repeat'/f), f"repeat changed {f}")
    require(pair['cif_equal'] is True and pair['receipt_equal'] is True, "pair receipts do not confirm repetition")
    first,repeat = runs
    require(first['returncode']==repeat['returncode'] and first['status']==repeat['status'],"status changed")
    for field in ('id','seed','mode','input_sha256','output_sha256','receipt_sha256','status'):
        require(pair[field]==first[field],f"pair {field} mismatch")
    require(pair['ok'] is True and pair['returncode_equal'] is True, "runner pair status")
    for instance, d in zip(REPEATS,runs):
        for field in ('elapsed_s','returncode'):
            require(pair[instance+'_'+field]==d[field],f"pair {field} mismatch")
    return runs,dict(**first,repeat_elapsed_s=repeat['elapsed_s'],cif_equal=True,receipt_equal=True,
                     runner_ok=pair['ok'])


def summary(pairs):
    rows=[]
    for scope,nmain in [('primary7',7),('additional2',2)]:
        for mode in MODES:
            group=[r for r in pairs if r['scope']==scope and r['mode']==mode]
            require(len(group)==3*nmain and len({r['id'] for r in group})==nmain,"stratum size")
            for cat in ('all','monomer_rna','interface_protein_rna'):
                sel=[r for r in group if r['category']==cat or cat=='all']
                require(bool(sel),"missing category")
                times=[r[k] for r in sel for k in ('elapsed_s','repeat_elapsed_s')]
                protein=[q['protein_max_diff'] for q in sel if q['n_protein']]
                counts=Counter(r['status'] for r in sel)
                rows.append(dict(scope=scope,mode=mode,category=cat,
                    targets=len({r['id'] for r in sel}),native=len(sel),cli_invocations=2*len(sel),
                    syntax_and_metadata_ok=2*len(sel),cif_pairs_identical=len(sel),receipt_pairs_identical=len(sel),
                    accepted=counts['accepted'],unchanged=counts['unchanged'],rollback=counts['rollback'],
                    raw_safe=sum(t['before_safe'] for t in sel),output_safe=sum(t['after_safe'] for t in sel),
                    protein_rows=sum(r['n_protein'] for r in sel),
                    protein_max_diff=max(protein) if protein else None,
                    changed_fields=sum(r['n_changed_fields'] for r in sel),
                    max_move=max(r['max_move'] for r in sel),plddt_max_error=max(t['plddt_max_error'] for t in sel),
                    cli_total_s=sum(times),cli_mean_s=sum(times)/len(times)))
    return rows


def tsv(rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main():
    parser=argparse.ArgumentParser()
    opts=parser.add_mutually_exclusive_group()
    opts.add_argument('--full',action='store_true',help='Verify all outputs, then emit evidence')
    opts.add_argument('--wait',action='store_true',help='Wait for the first completed pair and smoke-test it')
    args=parser.parse_args()
    sequences=inputs()
    if not args.full:
        while True:
            ready=next((t for t in tasks() if (output_dir(*t)/'pair.json').is_file()),None)
            if ready:
                _,result=audit(ready,sequences,{})
                print('smoke PASS',json.dumps(result,sort_keys=True,allow_nan=False))
                return
            if not args.wait:
                raise SystemExit('No complete CLI pair yet')
            if (TEAM/'STOP').exists() or (TEAM/'PAUSE').exists():
                raise SystemExit('STOP or PAUSE')
            time.sleep(4)
    records=[];pairs=[];cache={}
    for task in tasks():
        try:
            runs,record=audit(task,sequences,cache)
        except Exception:
            print('Verification failed',task,file=sys.stderr)
            raise
        pairs.append(record);records.extend(runs)
        print('verified',*task,record['status'],flush=True)
    require(len(records)==108 and len(pairs)==54 and len({r['input_sha256'] for r in pairs})==27,
            'unexpected matrix or duplicate native input')
    reports=summary(pairs)
    payloads={'outputs.tsv':tsv(records),'pairs.tsv':tsv(pairs),'summary.tsv':tsv(reports),
              'sources.sha256':''.join(f'{v}  {k}\n' for k,v in sorted(SOURCES.items()))}
    for name,body in payloads.items():
        dest=D/name
        if dest.exists():
            require(dest.read_bytes()==body.encode(),f"not overwriting changed {name}")
        else:
            with dest.open('xb') as f:f.write(body.encode())
    print('PASS 27 native, 108 invocations, 54 repeated pairs, kept strata separate')
    print(tsv(reports),end='')


if __name__=='__main__':
    main()
