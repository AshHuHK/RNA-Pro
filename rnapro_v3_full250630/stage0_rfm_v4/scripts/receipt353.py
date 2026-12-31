"""Optional Stage 1 receipt preflight. Use on rank 0 before any output write.
Keep only a fully checked prefix on in-place resume. Never replace a
nonempty file on a fresh launch. Preserve original bytes before truncation.
"""
import hashlib,json,os,tempfile
from pathlib import Path
from prefixcheck351 import check_prefix

def require(ok,message):
    if not ok:raise ValueError(message)

def _save(parent,payload):
    with tempfile.NamedTemporaryFile(dir=parent,prefix='.receipt353.',delete=False) as f:
        p=Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            p.unlink(missing_ok=True)
            raise
    return p

def _restore_point(path,original):
    backup=path.with_name(path.name+'.before_resume.'+hashlib.sha256(original).hexdigest())
    if not backup.exists():
        tmp=_save(path.parent,original)
        try:os.link(tmp,backup)
        finally:tmp.unlink(missing_ok=True)
    require(backup.read_bytes()==original,'backup mismatch')
    return backup

def prepare(path,*,resume,step,slots,tape,smoke=False):
    path=Path(path)
    require(not path.is_symlink(),'symlinked receipts')
    if not path.exists():
        # A new continuation segment may deliberately start in a new output folder.
        return dict(action='new_segment' if resume else 'new',first_step=step+1)
    original=path.read_bytes()
    if not original and not resume:return dict(action='empty')
    require(resume and not smoke,'existing receipts on fresh launch or smoke')
    require(0<step<=3500,'invalid resume step')
    kept=[];seen={};n_tail=0;n_dup=0;torn=False
    raw=original.splitlines(keepends=True)
    for j,line in enumerate(raw):
        if not line.strip():continue
        try:r=json.loads(line)
        except (json.JSONDecodeError,UnicodeDecodeError):
            if j!=len(raw)-1 or line.endswith(b'\n'):raise
            torn=True
            continue
        idx=r['slot_idx']
        require(type(idx)is int and 0<=idx<len(slots) and slots[idx]['slot_idx']==idx,'slot index')
        s=slots[idx]
        require(r['tape_sha256']==tape and r['step']==s['step'] and r['slot_sha256']==s['slot_sha256'] and r['rank']==s['rank_owner'] and r['pdb_id']==s['pdb_id'],'wrong tape or slot')
        if r['step']>step:
            n_tail+=1
            continue
        if idx in seen:
            require(r==seen[idx],'conflicting duplicate')
            n_dup+=1
            continue
        seen[idx]=r
        kept.append(line if line.endswith(b'\n') else line+b'\n')
    candidate=b''.join(kept)
    tmp=_save(path.parent,candidate)
    try:
        n=check_prefix(slots,step,tmp,tape)
        if candidate==original:return dict(action='checked',retained=n)
        backup=_restore_point(path,original)
        require(path.read_bytes()==original,'receipts changed during preflight')
        os.replace(tmp,path)
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        return dict(action='recovered',retained=n,backup=str(backup),discarded_tail=n_tail,identical_duplicates=n_dup,partial=torn)
    finally:
        tmp.unlink(missing_ok=True)
