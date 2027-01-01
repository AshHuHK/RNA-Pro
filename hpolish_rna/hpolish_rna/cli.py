"""Small-file commands. Batch manifests are TSV with input and optional id."""
import argparse
import csv
from pathlib import Path
import re
import sys

from .polish import MODES, atomic_write, audit_cif, encode_json, polish_cif

def parser():
    top=argparse.ArgumentParser(prog='hpolish-rna')
    commands=top.add_subparsers(dest='command',required=True)
    p=commands.add_parser('polish',help='Postprocess one predicted mmCIF without a reference')
    p.add_argument('--in',dest='src',type=Path,required=True)
    p.add_argument('--out',dest='dst',type=Path,required=True)
    b=commands.add_parser('batch',help='Read a TSV manifest and write one CIF and receipt per input')
    b.add_argument('--manifest',type=Path,required=True)
    b.add_argument('--out-dir',type=Path,required=True)
    a=commands.add_parser('audit',help='Audit a prediction without changing it')
    a.add_argument('--cif',required=True,type=Path)
    a.add_argument('--ref',type=Path,help='Optional separate CIF for matched C1-prime comparison only')
    for cmd in (p,b):
        cmd.add_argument('--mode',choices=tuple(MODES),default=None)
        cmd.add_argument('--rnp-sidechain',choices=['off','on'],default=None,
                         help='Permit bounded CB-distal motions in V4.2 (default off)')
        cmd.add_argument('--device',choices=['cpu','cuda'],default='cpu')
        cmd.add_argument('--force',action='store_true',help='Replace existing output files')
    for cmd in (a,p):
        cmd.add_argument('--audit-json',type=Path)
    for cmd in (p,b,a):
        cmd.add_argument('--ccd',dest='ccd_path',type=Path,help='Local named graphs JSON or components.cif[.gz]')
        cmd.add_argument('--pb',choices=['auto','on','off'],default='auto')
        cmd.add_argument('--probe',choices=['auto','on','off'],default='off')
        cmd.add_argument('--tools',type=Path,help='Directory containing reduce and probe')
    return top

def _check_paths(inputs,outputs,force):
    sources={p.resolve() for p in inputs if p is not None}
    targets=set()
    for p in outputs:
        if p is None:continue
        key=p.resolve()
        if key in sources or key in targets or p.is_symlink():
            raise ValueError(f'Conflicting or symlink output path {p}')
        if p.exists() and (not force or not p.is_file()):
            raise ValueError(f'Output exists {p}')
        targets.add(key)

def _batch(args,options):
    tasks=[]
    with args.manifest.open(encoding='utf-8-sig',newline='') as f:
        rows=csv.DictReader(f,delimiter='\t')
        fields=rows.fieldnames or []
        col=next((k for k in ('input','in','path','cif') if k in fields),None)
        if not col or len(set(fields))!=len(fields):raise ValueError('Manifest needs one input column and unique headers')
        for i,row in enumerate(rows,2):
            if not row.get(col) or None in row:raise ValueError(f'Bad TSV row {i}')
            src=args.manifest.parent/row[col]
            slug=row.get('id') or src.stem
            if not re.fullmatch('[a-zA-Z0-9_][a-zA-Z0-9_.-]*',slug):
                raise ValueError(f'Invalid id in row {i}')
            if not src.is_file():raise FileNotFoundError(src)
            tasks.append((slug,src,args.out_dir/(slug+'.cif'),args.out_dir/(slug+'.json')))
    if not tasks:raise ValueError('Empty manifest')
    index=args.out_dir/'_summary.json'
    _check_paths([args.manifest,args.ccd_path]+[q[1] for q in tasks],
                 [index]+[p for q in tasks for p in q[2:]],args.force)
    rows=[]
    for slug,src,dst,receipt in tasks:
        result=polish_cif(src,dst,audit_json=receipt,**options)
        rows.append(dict(id=slug,status=result['status'],reasons=result['reasons'],
                         output_sha256=result['output_sha256'],error=result.get('error')))
    data=dict(operation='batch',rows=rows)
    atomic_write(index,encode_json(data))
    return data,2 if any(q['error'] for q in rows) else int(any(q['status']=='rollback' for q in rows))

def main(argv=None):
    p=parser()
    a=p.parse_args(argv)
    options={k:getattr(a,k) for k in ('ccd_path','pb','probe','tools')}
    try:
        if a.command=='audit':
            _check_paths([a.cif,a.ref,a.ccd_path],[a.audit_json],False)
            result=audit_cif(a.cif,ref=a.ref,**options)
            if a.audit_json:atomic_write(a.audit_json,encode_json(result))
            code=2 if result.get('error') else int(not result['checks']['safe'])
        else:
            mode=a.mode or 'v42_allh'
            if a.rnp_sidechain is not None:
                if not mode.startswith('v42_') or (mode=='v42_rnp' and a.rnp_sidechain=='off'):
                    raise ValueError('Incompatible --mode and --rnp-sidechain settings')
                mode='v42_rnp' if a.rnp_sidechain=='on' else 'v42_allh'
            options.update(mode=mode,device=a.device)
            if a.command=='batch':
                result,code=_batch(a,options)
            else:
                _check_paths([a.src,a.ccd_path],[a.dst,a.audit_json],a.force)
                result=polish_cif(a.src,a.dst,audit_json=a.audit_json,**options)
                code=2 if result.get('error') else int(result['status']=='rollback')
        sys.stdout.write(encode_json(result).decode())
        return code
    except (OSError,ValueError,csv.Error) as exc:
        p.error(str(exc))
