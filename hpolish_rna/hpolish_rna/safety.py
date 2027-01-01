"""Reference-free preflight and optional RNA-only Reduce/Probe audits."""
from __future__ import annotations
import json, os, re, shutil, string, subprocess, tempfile
from importlib import resources
from pathlib import Path
import numpy as np
import torch

_RNA = json.loads(resources.files(__package__).joinpath("data/rna.json").read_text())
BONDS, IDEAL = _RNA["bonds"], _RNA["ideal"]

class SafetyError(ValueError):
    def __init__(self,code,message):
        self.code=code
        super().__init__(message)

def validate_rna(s):
    """Require exact canonical heavy-atom sets, allowing optional terminal OP3."""
    if not s.seq:
        raise SafetyError("NO_RNA","An RNA chain is required")
    for i,base in enumerate(s.seq):
        idx=np.flatnonzero(s.token[:s.n_rna]==i)
        names=list(map(str,s.atom_name[idx]))
        expected={a for pair in BONDS[base] for a in pair}
        if len(names)!=len(set(names)) or set(names) not in (expected,expected-{'OP3'}):
            diff=sorted(set(names)^(expected-{'OP3'}))
            raise SafetyError("RNA_ATOM_SET",f"RNA token {i} incomplete, duplicate or noncanonical atoms {diff}")
        if any(a[0]!=str(e).upper() for a,e in zip(names,s.element[idx])):
            raise SafetyError("RNA_ELEMENT",f"RNA token {i} has an unexpected element")

def fatal_reasons(before):
    reasons=[]
    if before["link_bad"]:reasons.append("RNA_LINK_BROKEN")
    if before["bond_bad"]:reasons.append("RNA_BOND_OUTLIER")
    if before["flipped"]:reasons.append("RNA_SUGAR_STEREO")
    if before["chem"].get("stereo_ok") is False:reasons.append("LIGAND_STEREO")
    if before["chem"].get("pb_status")=="checked" and not before["chem"]["pb_complete"]:
        reasons.append("PB_INCOMPLETE")
    return reasons

def measure(geometry,xyz,chemical):
    x=torch.from_numpy(np.ascontiguousarray(xyz)).clone()
    report=geometry.check(x,chemical)
    from .energy_v31 import dist,volume
    l=dist(x,geometry.links)
    b=dist(x,geometry.bonds)
    v=(volume(x,geometry.quads)*geometry.sign).reshape(-1,4)
    report.update(
        bond_min=float(b.min()),bond_max=float(b.max()),
        link_short=int((l<1.3).sum()),link_break=int((l>2.).sum()),
        sugar_failures={f"C{i+1}'":int((v[:,i]<=0).sum()) for i in range(4)},
        link_count=l.numel(),
        scope="RNA and interfaces, excluding fixed protein internals",
        pb_verified=report["chem"].get("pb_pass") is True and bool(report["chem"].get("pb_complete")),
    )
    if report.get("protein",{}).get("enabled"):
        report["scope"]="RNA and interfaces plus moving protein side chains relative to input"
    report["safe_with_pb"]=report["safe"] if report["chem"].get("pb_status")=="checked" else None
    return report

def _pdb(s,xyz):
    lines=[]
    letters=string.ascii_uppercase+string.ascii_lowercase+string.digits
    if len(s.chain_lengths)>len(letters) or s.n_rna>99999 or max(s.chain_lengths)>9999:
        raise SafetyError("PROBE_LIMIT","RNA exceeds PDB validation format limits")
    n=0
    offset=0
    for chain,length in zip(letters,s.chain_lengths):
        for i in range(offset,offset+length):
            ids=np.flatnonzero(s.token[:s.n_rna]==i)
            for j in sorted(ids,key=lambda j:str(s.atom_name[j])):
                n+=1
                a=str(s.atom_name[j])
                name=(' '+a).ljust(4) if len(a)<4 else a
                coords=''.join(f'{v:8.3f}' for v in xyz[j])
                if len(coords)!=24:raise SafetyError("PROBE_LIMIT","Coordinate outside PDB limits")
                lines.append(f'ATOM  {n:5d} {name:4s} {s.seq[i]:>3s} {chain}{i-offset+1:4d}    {coords}  1.00  0.00          {a[0]:>2s}')
        offset+=length
        lines.append("TER")
    return '\n'.join(lines)+'\nEND\n'

def assess_probe(s,xyz,policy="off",tools=None):
    """Probe bad overlaps ≤ −0.4 Å, excluding hydrogen bonds. Never feeds the force field."""
    if policy not in ("off","auto","on"):raise ValueError("invalid Probe policy")
    if policy=="off":return dict(status="disabled")
    tools=tools or os.environ.get("HPOLISH_PROBE_DIR")
    paths={k:str(Path(tools,k).resolve()) if tools else shutil.which(k) for k in ("reduce","probe")}
    if not all(v and os.access(v,os.X_OK) for v in paths.values()):
        if policy=="auto":return dict(status="unavailable")
        raise SafetyError("PROBE_UNAVAILABLE","Supply a local directory with Reduce and Probe")
    env=os.environ.copy()
    het=Path(paths["reduce"]).parent/"reduce_wwPDB_het_dict.txt"
    if het.exists():env["REDUCE_HET_DICT"]=str(het)
    with tempfile.TemporaryDirectory(prefix="hp-probe-") as work:
        def run(key,args,data):
            out=subprocess.run([paths[key],*args,'-'],input=data,text=True,cwd=work,env=env,
                               timeout=150,capture_output=True)
            if out.returncode:
                raise SafetyError("PROBE_EXECUTION",out.stderr[-320:])
            return out.stdout
        h=run('reduce',['-quiet','-oh','-his','-flip','-keep','-allalt','-limit120','-pen9999'],_pdb(s,xyz))
        total=sum(line.startswith(('ATOM  ','HETATM')) for line in h.splitlines())
        flags=['-q','-mc','-het']
        audit=run('probe',flags+['-dumpatominfo','ogt10 not water'],h)
        found=re.search(r'atoms selected:\s*(\d+)',audit)
        if total<=s.n_rna or not found or int(found[1])!=total:
            raise SafetyError("PROBE_COVERAGE","Incomplete hydrogenation or atom coverage")
        result=run('probe',['-u',*flags,'-once','-NOVDWOUT','-CON','ogt10 not water','ogt10'],h)
    hb=set();bad={}
    for line in result.splitlines():
        if not line.strip():continue
        fields=line.split(':')
        if len(fields)<8:raise SafetyError("PROBE_PARSE","Unexpected Probe output")
        key=tuple(sorted(fields[3:5]))
        if fields[2]=='hb':hb.add(key)
        if fields[2]=='bo' and float(fields[7])<=-.4:
            bad[key]=max(-float(fields[7]),bad.get(key,0.))
    hits=bad.keys()-hb
    return dict(status='checked',atoms=total,added_H=total-s.n_rna,clashes=len(hits),
                clashscore=1000*len(hits)/total,worst=max((bad[k] for k in hits),default=0.))
