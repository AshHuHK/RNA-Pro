import sys,os
from pathlib import Path
if not __debug__:raise RuntimeError('optimization disabled')
root=Path(__file__).resolve().parents[1]
if root.name!='nodeC_wave1':raise RuntimeError('bad working root')
def guard(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=os.fsdecode(args[0])
    c=p.casefold()
    if any(word in c for word in ('d_2025h2','/e_2026/','sealed71','lockbox','mc-blindtest','mc_blindtest','rfam15.1','rfam_15.1','rfam 15.1','banned_template','ban_future','/sharc','/tb-seq','/tb_seq','/rfm_v4_full_export/','/rfm_v4_runs/full/','/perchain_rna_tbm_v2/')):
        raise PermissionError('out-of-scope source')
    if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
        if p=='/dev/null' or p.startswith('/dev/nvidia') or p.startswith('/dev/shm/'):return
        if not Path(p).resolve().is_relative_to(root):raise PermissionError('write outside Wave-1: '+p)
sys.addaudithook(guard)
