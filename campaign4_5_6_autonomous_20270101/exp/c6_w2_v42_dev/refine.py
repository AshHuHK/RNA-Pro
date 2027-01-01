from pathlib import Path
D=Path('pkg_hpolish_rna_v020/hpolish_rna')
p=D/'energy_v31.py'
s=p.read_text().replace('rr<SOFT_END+2*CAP+.02','rr<getattr(self,"shell_range",SOFT_END)+2*CAP+.02')
s=s.replace('    info=dict(skipped=',"""    if 'protein' in fixed and not fixed['protein']['ok']:
        why.extend('protein_'+key for key in ('new_clashes','bond_bad','stereo_bad','plane_bad')
                   if fixed['protein'][key])
        if fixed['protein']['sidechain_max']>.35:why.append('protein_displacement')
    info=dict(skipped=""")
p.write_text(s)
p=D/'energy_v42.py'
s=p.read_text().replace('from .energy_v31 import F, dist, length, polish','''from types import SimpleNamespace
from .energy_v31 import F, dist, length, polish, Geometry as Heavy''')
s=s.replace('    protein_cap=.35\n    def configure(self,s,sidechain):\n        self.clean=clean_atoms(self)\n        self.contact,self.limit=shell(self,s)','''    protein_cap=.35
    shell_range=3.38

    def __init__(self,coords,seq,token,names,elements,bond_table,ideal,ligand=None,
                 *,sidechain=False,res_names=None,**kwargs):
        super().__init__(coords,seq,token,names,elements,bond_table,ideal,ligand,**kwargs)
        if sidechain and self.n_protein and (res_names is None or len(res_names)!=len(coords)):
            raise ValueError("Protein residue names are required for side-chain mode")
        s=SimpleNamespace(token=token,atom_name=names,element=elements,res_name=res_names)
        self.clean=clean_atoms(self)
        self.contact,self.limit=shell(self,s)''')
s=s.replace('        from .energy_v31 import Geometry as Heavy\n','')
p.write_text(s)
p=D/'polish.py'
s=p.read_text().replace('    g=MODES[mode].Geometry(','''    options={}
    if MODES[mode] is energy_v42:
        options.update(res_names=s.res_name,sidechain=mode=='v42_rnp')
    g=MODES[mode].Geometry(''').replace('n_ions=s.n_ions)\n    if MODES[mode] is energy_v42:\n        g.configure(s,sidechain=mode==\'v42_rnp\')','n_ions=s.n_ions,**options)')
p.write_text(s)
p=D/'safety.py'
s=p.read_text().replace('    report["safe_with_pb"]=', '''    if report.get("protein",{}).get("enabled"):
        report["scope"]="RNA and interfaces plus moving protein side chains relative to input"
    report["safe_with_pb"]=''')
p.write_text(s)
