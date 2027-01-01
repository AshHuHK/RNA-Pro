from pathlib import Path as P
D=P('pkg_hpolish_rna_v020/hpolish_rna')
def edit(name,*edits):
    p=D/name
    s=p.read_text()
    for a,b in edits:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    p.write_text(s)
for file in ['__init__.py','../pyproject.toml']:
    edit(file,('0.1.0','0.2.0'))
edit('energy_v4_riding_h.py',('self.rot=self._rotamers(x,two)','self.two=two\n            self.rot=self._rotamers(x,two)'))
edit('energy_v31.py',
('assert torch.equal(x[end:].contiguous().view(torch.uint8),self.ref[end:].contiguous().view(torch.uint8))','''frozen=getattr(self,'frozen',slice(end,None))
        assert torch.equal(x[frozen].contiguous().view(torch.uint8),self.ref[frozen].contiguous().view(torch.uint8))'''),
('frozen_move=high(delta[end:])','frozen_move=high(delta[frozen])'),
('        return report\n\ndef polish','''        if hasattr(self,'protein_check'):
            self.protein_check(x,report)
        return report

def polish'''))
edit('cif_io.py',('def render(self, xyz: np.ndarray) -> bytes:', '''def render(self, xyz: np.ndarray, *, sidechain=None) -> bytes:'''),
('        _check(not changed[stop:].any(), "FROZEN_COORDINATES", "protein and ions must stay fixed")','''        frozen = changed.copy()
        if sidechain is not None:
            allowed = np.asarray(sidechain, dtype=np.int64)
            _check(bool(((allowed >= stop) & (allowed < stop+self.n_protein)).all()) and
                   not np.isin(self.atom_name[allowed], ["N","CA","C","O","OXT","CB"]).any(),
                   "FROZEN_COORDINATES", "invalid movable side chain selection")
            frozen[allowed] = False
        _check(not frozen[stop:].any(), "FROZEN_COORDINATES", "frozen protein and ions must stay fixed")'''))
edit('polish.py',('from . import energy_v31, energy_v4_riding_h','from . import energy_v31, energy_v4_riding_h, energy_v42'),
("'v4_allh':energy_v4_riding_h}","'v4_allh':energy_v4_riding_h,'v42_allh':energy_v42,'v42_rnp':energy_v42}"),
('    g.solver_device=device','''    if MODES[mode] is energy_v42:
        g.configure(s,sidechain=mode=='v42_rnp')
    g.solver_device=device'''),
("def polish_bytes(raw,*,mode='v31'","def polish_bytes(raw,*,mode='v42_allh'"),
("    report=dict(operation='polish'","    if mode.startswith('v42_') and device!='cpu':raise ValueError('V4.2 requires CPU')\n    report=dict(operation='polish'"),
("            out=s.render(chosen)","            out=s.render(chosen,sidechain=getattr(g,'movable',None))"))
edit('cli.py',("cmd.add_argument('--mode',choices=tuple(MODES),default='v31')","""cmd.add_argument('--mode',choices=tuple(MODES),default=None)
        cmd.add_argument('--rnp-sidechain',choices=['off','on'],default=None,
                         help='Permit bounded CB-distal motions in V4.2 (default off)')"""),
('            options.update(mode=a.mode,device=a.device)',"""            mode=a.mode or 'v42_allh'
            if a.rnp_sidechain is not None:
                if not mode.startswith('v42_') or (mode=='v42_rnp' and a.rnp_sidechain=='off'):
                    raise ValueError('Incompatible --mode and --rnp-sidechain settings')
                mode='v42_rnp' if a.rnp_sidechain=='on' else 'v42_allh'
            options.update(mode=mode,device=a.device)"""))
