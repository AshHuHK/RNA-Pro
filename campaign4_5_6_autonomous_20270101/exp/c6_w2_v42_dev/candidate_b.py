from pathlib import Path
p=Path('pkg_hpolish_rna_v020/hpolish_rna/energy_v42.py')
s=p.read_text().replace('HYDROGEN = 9.0','''HYDROGEN = 6.0
SHELL = 6.0

def shell(g,s):
    """Keep other residues out of the anchoring atoms' soft contact shells.

    Suppress repulsion across the phosphodiester graph through 1-3 and
    shorten the N/O contact shell to allow base hydrogen bonds.
    """
    radii=torch.tensor([{'C':1.75,'O':1.45,'P':1.80,'N':1.55}[str(e).upper()]
                        for e in s.element[:g.r]],dtype=F)
    i,j=g.rr
    a,b=g.hydrogen.two
    take=~torch.isin(i*g.r+j,a*g.r+b)
    i,j=i[take],j[take]
    limit=radii[i]+radii[j]-.22
    both_polar=(radii[i]<=1.55)&(radii[j]<=1.55)
    limit=torch.where(both_polar,limit.clamp_max(2.64),limit)
    return torch.stack((i,j)),limit''').replace('self.clean=clean_atoms(self)','self.clean=clean_atoms(self)\n        self.contact,self.limit=shell(self,s)').replace('        z=z+ANCHOR*','        z=z+SHELL*(self.limit-dist(x,self.contact)).relu().square().sum()\n        z=z+ANCHOR*')
p.write_text(s)
