"""Prediction-only safety, deterministic relaxation, and an audited byte-level rollback."""
from __future__ import annotations
import hashlib, json, os, tempfile, threading
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
from . import energy_v31, energy_v4_riding_h, energy_v42
from .cif_io import parse_cif
from .chemistry import prepare_chemistry
from .safety import BONDS, IDEAL, SafetyError, assess_probe, measure, validate_rna, fatal_reasons

MODES={'v31':energy_v31,'v4_allh':energy_v4_riding_h,'v42_allh':energy_v42,'v42_rnp':energy_v42}
_LOCK=threading.RLock()

def sha(data):
    return hashlib.sha256(data).hexdigest()

@contextmanager
def deterministic(device):
    """Use a single deterministic FP32 solver and restore caller settings."""
    if device not in ('cpu','cuda'):
        raise ValueError("device must be cpu or cuda")
    if device=='cuda':
        if os.environ.get('NVIDIA_TF32_OVERRIDE')!='0' or os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
            raise SafetyError("CUDA_CONFIG","Set NVIDIA_TF32_OVERRIDE=0 and CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch")
        if not torch.cuda.is_available():
            raise SafetyError("CUDA_UNAVAILABLE","No CUDA device available")
    if torch.get_default_dtype()!=torch.float32 or torch.get_default_device().type!='cpu':
        raise SafetyError("TORCH_CONFIG","Use default CPU allocations with float32")
    with _LOCK:
        cud=torch.backends.cuda
        orig=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
              torch.get_num_threads(),cud.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            cud.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            with torch.inference_mode(False),torch.enable_grad(),torch.autocast('cpu',enabled=False),torch.autocast('cuda',enabled=False),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                yield
        finally:
            torch.use_deterministic_algorithms(orig[0],warn_only=orig[1])
            torch.set_num_threads(orig[2])
            cud.matmul.allow_tf32=orig[3]
            torch.backends.cudnn.allow_tf32=orig[4]

def geometry(s,mode,ccd_path,pb,device='cpu'):
    """Construct the covalent graph and one callable validating all ligand copies."""
    validate_rna(s)
    mols,chem=prepare_chemistry(s,ccd_path=ccd_path,pb=pb)
    options={}
    if MODES[mode] is energy_v42:
        options.update(res_names=s.res_name,sidechain=mode=='v42_rnp')
    g=MODES[mode].Geometry(s.xyz,s.seq,s.token,s.atom_name,s.element,BONDS,IDEAL,mols,
                    chain_lengths=s.chain_lengths,n_protein=s.n_protein,n_ions=s.n_ions,**options)
    g.solver_device=device
    cache={}
    def check(x):
        key=x.tobytes()
        if key not in cache:cache[key]=chem(x)
        return cache[key]
    return g,check if chem is not None else None

def _counts(s):
    return dict(rna_lengths=list(s.chain_lengths),n_rna=s.n_rna,n_protein=s.n_protein,n_ions=s.n_ions,
                ligands=[dict(ccd=key,atoms=j-i) for key,i,j in s.ligands],total=len(s.xyz))

def _diagnostic(s,g,x,chemical,probe,tools):
    data=measure(g,x,chemical)
    data['probe']=assess_probe(s,x,probe,tools)
    return data

def _error(exc):
    return dict(code=getattr(exc,'code','ENGINE_ERROR'),message=str(exc) or type(exc).__name__)

def _reference(s,ref):
    """Optional aligned RNA C1' RMSD for audit only, with exact identity matching."""
    def anchors(x):
        return {(str(x.chain_id[i]),int(x.res_id[i]),str(x.res_name[i])):x.xyz[i]
                for i in range(x.n_rna) if x.atom_name[i]=="C1'"}
    a,b=anchors(s),anchors(ref)
    keys=sorted(a.keys() & b.keys())
    result=dict(matched=len(keys),query=len(a),reference=len(b),rna_c1_rmsd=None)
    if len(keys)<3:return result
    x,y=[np.stack([table[k] for k in keys]) for table in (a,b)]
    x=x-x.mean(0);y=y-y.mean(0)
    u,w,v=np.linalg.svd(x.T@y)
    if w[1]<1.e-5:return result
    if np.linalg.det(u@v)<0:u[:,-1]*=-1
    result['rna_c1_rmsd']=float(np.sqrt(((x@u@v-y)**2).sum(-1).mean()))
    return result

def audit_cif(path,*,ref=None,ccd_path=None,pb='auto',probe='off',tools=None):
    """Audit the input alone. A second prediction-format file can be compared explicitly."""
    data=Path(path).read_bytes()
    report=dict(input_sha256=sha(data),operation='audit')
    try:
        with deterministic('cpu'):
            s=parse_cif(data)
            report['entities']=_counts(s)
            g,chemical=geometry(s,'v31',ccd_path,pb)
            report['checks']=_diagnostic(s,g,s.xyz,chemical,probe,tools)
            report['fatal']=fatal_reasons(report['checks'])
            if ref is not None:
                raw=Path(ref).read_bytes()
                report['comparison']=dict(sha256=sha(raw),**_reference(s,parse_cif(raw)))
            report['status']='audited'
    except Exception as exc:
        report.update(status='error',error=_error(exc))
    return report

def polish_bytes(raw,*,mode='v42_allh',device='cpu',ccd_path=None,pb='auto',probe='off',tools=None):
    """Return (output bytes, JSON-serializable audit). No reference arguments."""
    if mode not in MODES:raise ValueError("Unsupported mode")
    if mode.startswith('v42_') and device!='cpu':raise ValueError('V4.2 requires CPU')
    report=dict(operation='polish',mode=mode,device=device,input_sha256=sha(raw),output_sha256=sha(raw),
                status='rollback',reasons=[],pb_policy=pb,probe_policy=probe)
    try:
        with deterministic(device):
            s=parse_cif(raw)
            report['entities']=_counts(s)
            g,chemical=geometry(s,mode,ccd_path,pb,device)
            before=_diagnostic(s,g,s.xyz,chemical,probe,tools)
            report['before']=report['after']=before
            report['reasons']=fatal_reasons(before)
            if report['reasons']:return raw,report
            if before['safe']:
                report['status']='unchanged'
                return raw,report
            fixed,chosen,info=MODES[mode].polish(g,chemical)
            report['stages']=info['stages']
            report['candidate']=info['fixed_budget']
            if info['rollback']:
                report['reasons']=[reason.upper() for reason in info['why']]
                return raw,report
            out=s.render(chosen,sidechain=getattr(g,'movable',None))
            check=parse_cif(out)
            if check.xyz.tobytes()!=chosen.tobytes():
                raise SafetyError("CIF_PRECISION","Coordinates changed during serialization")
            if any(not np.array_equal(getattr(s,k),getattr(check,k)) for k in
                   ('res_id','token','atom_name','chain_id','element','res_name')):
                raise SafetyError("CIF_LAYOUT","Atom identity changed during serialization")
            after=_diagnostic(s,g,check.xyz,chemical,probe,tools)
            report['candidate']=after
            reasons=fatal_reasons(after)
            if not after['safe']:reasons.append('INCOMPLETE_SAFETY')
            if after['narrow']:reasons.append('RNA_LINK_NARROW')
            if before['probe']['status']=='checked' and after['probe']['clashes']>before['probe']['clashes']:
                reasons.append('PROBE_REGRESSION')
            if reasons:
                report['reasons']=reasons
                return raw,report
            report.update(status='accepted',after=after,output_sha256=sha(out))
            return out,report
    except Exception as exc:
        err=_error(exc)
        report.update(error=err,reasons=[err['code']])
        return raw,report

def encode_json(data):
    return (json.dumps(data,sort_keys=True,allow_nan=False,indent=2,default=lambda n:n.item())+'\n').encode()

def atomic_write(path,data):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.hp-',delete=False) as f:
            tmp=Path(f.name)
            f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if tmp:tmp.unlink(missing_ok=True)

def polish_cif(src,dst,*,audit_json=None,**kwargs):
    """Never replace the input path. A rollback copies the original bytes to dst."""
    paths=[Path(p).resolve() for p in (src,dst,audit_json) if p is not None]
    if len(set(paths))!=len(paths):raise ValueError("Input, output and audit paths must be distinct")
    output,report=polish_bytes(Path(src).read_bytes(),**kwargs)
    receipt=encode_json(report)
    atomic_write(dst,output)
    if audit_json is not None:atomic_write(audit_json,receipt)
    return report
