"""RNA-only Reduce/Probe with no reference or target data, using the local validation executables."""
from pathlib import Path
import os,subprocess,re
D=Path(__file__).resolve().parent
TOOLS=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/v2_overnight/mc3d_phase0_data/validation_tools')
def pdb_string(x,seq):
    lines=[]
    for n,((i,a),(px,py,pz)) in enumerate(sorted(x.items()),1):
        name=((' '+a).ljust(4) if len(a)<4 else a)
        lines.append(f'ATOM  {n:5d} {name:4s} {seq[i]:>3s} A{i+1:4d}    {px:8.3f}{py:8.3f}{pz:8.3f}  1.00  0.00          {a[0]:>2s}')
    return '\n'.join(lines)+'\nTER\nEND\n'
def assess_probe(x,seq):
    env=dict(os.environ,REDUCE_HET_DICT=str(TOOLS/'reduce_wwPDB_het_dict.txt'))
    def invoke(name,flags,inp):
        q=subprocess.run([str(TOOLS/name),*flags,'-'],input=inp,text=True,capture_output=True,cwd=D,env=env,timeout=150)
        if q.returncode:raise ValueError(q.stderr[-320:])
        return q.stdout
    hyd=invoke('reduce',['-quiet','-oh','-his','-flip','-keep','-allalt','-limit120','-pen9999'],pdb_string(x,seq))
    n=sum(r.startswith(('ATOM  ','HETATM')) for r in hyd.splitlines())
    assert n>len(x)
    flags=['-q','-mc','-het']
    check=invoke('probe',flags+['-dumpatominfo','ogt10 not water'],hyd)
    assert n==int(re.search(r'atoms selected:\s*(\d+)',check)[1])
    text=invoke('probe',['-u',*flags,'-once','-NOVDWOUT','-CON','ogt10 not water','ogt10'],hyd)
    hbond=set();bad={}
    for line in text.splitlines():
        if not line.strip():continue
        f=line.split(':')
        assert len(f)>=8
        pair=tuple(sorted(f[3:5]))
        if f[2]=='hb':hbond.add(pair)
        elif f[2]=='bo' and float(f[7])<=-.4:
            bad[pair]=max(-float(f[7]),bad.get(pair,0.))
    pairs=bad.keys()-hbond
    return dict(probe_atoms=n,added_H=n-len(x),probe_clashes=len(pairs),clashscore=1000*len(pairs)/n,
                probe_worst=max([bad[p] for p in pairs]+[0.]))
if __name__=='__main__':
    import numpy as np
    q=np.load(D.parent/'b03_panel_audit/replica1/native.npz')
    x={(int(i),str(a)):p for i,a,p in zip(q['token'],q['atom_name'],q['xyz'][0])}
    seq=''.join(v for i,v in sorted(dict(zip(q['token'],q['res_name'])).items()))
    print(assess_probe(x,seq))
