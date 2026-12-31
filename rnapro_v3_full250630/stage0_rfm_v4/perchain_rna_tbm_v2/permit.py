"""Limit Python-side artifact writes to the isolated run and bar sealed data paths."""
from pathlib import Path
import os,sys
S=Path(__file__).resolve().parent
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=os.fsdecode(args[0])
    c=p.casefold()
    if any(word in c for word in ('d_2025h2','/e_2026/','sealed71','lockbox','mc-blindtest','rfam15.1','rfam_15.1','rfam 15.1','banned_template_pdbs_250630.json')):
        raise PermissionError('out-of-scope source')
    if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
        if p=='/dev/null' or p.startswith('/dev/nvidia') or p.startswith('/dev/shm/'):return
        if not Path(p).resolve().is_relative_to(S):raise PermissionError('write outside stress run: '+p)
sys.addaudithook(guard)
