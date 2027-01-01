"""Single-pose blind CPU minimization. No reference reads or per-target branches."""
import time
START=time.perf_counter()
import os,sys,re,itertools,random,hashlib,json,argparse,importlib.metadata,traceback
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['OPENMM_CPU_THREADS']=='1'
plugin=Path(os.environ['OPENMM_PLUGIN_DIR'])
assert {p.name for p in plugin.iterdir()}=={'libOpenMMCPU.so'}
import numpy as np
import openmm as mm
from openmm import app,unit
CPU=mm.Platform.getPlatformByName('CPU')
PROPS={'Threads':'1','DeterministicForces':'true'}
for key,val in PROPS.items():CPU.setPropertyDefaultValue(key,val)
PLATFORMS=[mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
assert set(PLATFORMS)=={'Reference','CPU'}
DATA=Path(app.__file__).resolve().parent/'data'
XML=['amber14/protein.ff14SB.xml','amber14/RNA.OL3.xml']
SEED=20270101
MAX_ITER=200
K=4184.0
TOL=10.
def sha(b):
    return hashlib.sha256(b).hexdigest()
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.tmp')
    tmp.write_bytes(data)
    os.replace(tmp,path)
def parse(raw):
    """Protenix-format CIF only. Retain all byte ranges except coordinates."""
    lines=raw.splitlines(keepends=True)
    tags=[i for i,row in enumerate(lines) if row.strip().lower().startswith(b'_atom_site.')]
    assert tags and tags==list(range(tags[0],tags[-1]+1))
    fields=[lines[i].strip().decode().lower().split('.',1)[1] for i in tags]
    assert len(fields)==len(set(fields))
    xyz=[]; info=[]; spans=[]
    offset=sum(map(len,lines[:tags[-1]+1]))
    for line in lines[tags[-1]+1:]:
        if line.strip().startswith(b'#') or not line.strip():break
        ms=list(re.finditer(rb'\S+',line))
        assert len(ms)==len(fields),'only one complete atom row per line is supported'
        def get(k):
            s=ms[fields.index(k)].group().decode()
            if len(s)>1 and s[0] in '\'"' and s[-1]==s[0]:s=s[1:-1]
            return s
        assert get('group_pdb') in ('ATOM','HETATM') and get('pdbx_pdb_model_num')=='1'
        assert get('label_alt_id') in ('.','?') and get('pdbx_pdb_ins_code') in ('.','?')
        assert float(get('occupancy'))==1 and get('type_symbol').upper() not in ('H','D','T')
        rid=get('label_seq_id')
        if rid in ('.','?'):rid=get('auth_seq_id')
        info.append((get('label_asym_id'),rid,get('label_comp_id'),get('label_atom_id'),get('type_symbol')))
        xyz.append([float(get('cartn_'+k)) for k in 'xyz'])
        for k in 'xyz':
            m=ms[fields.index('cartn_'+k)]
            spans.append((offset+m.start(),offset+m.end()))
        offset+=len(line)
    xyz=np.asarray(xyz,dtype=np.float32)
    assert len(info)==len(set(p[:4] for p in info))>0 and np.isfinite(xyz).all()
    return info,xyz,spans

def render(raw,info,coords,spans):
    chunks=[];p=0
    for (start,end),q in zip(spans,coords.ravel(),strict=True):
        chunks.extend([raw[p:start],format(q,'.9g').encode()])
        p=end
    chunks.append(raw[p:])
    b=b''.join(chunks)
    meta,x,_=parse(b)
    assert info==meta and coords.tobytes()==x.tobytes()
    return b

def prepare(info,x):
    top=app.Topology()
    order=[];caps=[];added=[]
    def atom(r,i):
        chain,rid,res,name,elem=info[i]
        a=top.addAtom(name,app.Element.getBySymbol(elem),r,id=str(i+1))
        order.append(i)
        return a
    seen=set()
    for cid,t in itertools.groupby(range(len(info)),key=lambda i:info[i][0]):
        assert cid not in seen
        chain=top.addChain(cid)
        seen.add(cid)
        for j,((rid,name),ix) in enumerate(itertools.groupby(t,key=lambda i:info[i][1:3])):
            ids=list(ix);cap=None
            if j==0 and name in ('A','C','G','U'):
                op=[i for i in ids if info[i][3]=='OP3']
                if op:
                    assert len(op)==1
                    r=top.addResidue('OHE',chain,id='0')
                    cap=atom(r,op[0])
                    ids.remove(op[0])
                    caps.append(cid)
            r=top.addResidue(name,chain,id=rid)
            atoms={info[i][3]:atom(r,i) for i in ids}
            if cap is not None:added.append((cap,atoms['P']))
    assert sorted(order)==list(range(len(info)))
    top.createStandardBonds()
    for pair in added:top.addBond(*pair)
    pos=unit.Quantity(x[order].tolist(),unit.angstrom)
    pos=unit.Quantity([mm.Vec3(*row) for row in x[order].tolist()],unit.angstrom)
    top.createDisulfideBonds(pos)
    variants=[[('HOP3','OP3')] if r.name=='OHE' else None for r in top.residues()]
    return app.Modeller(top,pos),order,caps,variants

def minim(raw,rec):
    rec['stage']='read'
    info,x,spans=parse(raw)
    rec.update(n_heavy=len(x),xyz32_sha=sha(x.tobytes()))
    rec['stage']='topology'
    model,order,caps,variants=prepare(info,x)
    rec.update(ohe_chains=caps,heavy_mapping_sha=sha(np.array(order,dtype='<i8').tobytes()))
    rec['stage']='forcefield'
    ff=app.ForceField(*(str(DATA/k) for k in XML))
    random.seed(SEED);np.random.seed(SEED)
    rec['stage']='parameterize_h'
    t=time.perf_counter()
    chosen=model.addHydrogens(forcefield=ff,pH=7.0,variants=variants,platform=CPU)
    rec['hydrogens_s']=time.perf_counter()-t
    rec['variants']={str(i):v for i,v in enumerate(chosen) if v is not None}
    rec['stage']='parameterize_system'
    system=ff.createSystem(model.topology,nonbondedMethod=app.NoCutoff,constraints=app.HBonds,
                           rigidWater=True,removeCMMotion=False)
    rec['stage']='mapping'
    heavy=[a for a in model.topology.atoms() if a.element.atomic_number!=1]
    assert len(heavy)==len(info)
    force=mm.CustomExternalForce('0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)')
    force.addGlobalParameter('k',K)
    for key in ('x0','y0','z0'):force.addPerParticleParameter(key)
    for atom,j in zip(heavy,order,strict=True):
        cid,rid,rname,aname,elem=info[j]
        assert atom.name==aname and atom.element.symbol.upper()==elem.upper()
        assert atom.residue.chain.id==cid
        assert (rname==atom.residue.name and rid==atom.residue.id) or (aname=='OP3' and atom.residue.name=='OHE')
        force.addParticle(atom.index,[v*.1 for v in x[j].tolist()])
    system.addForce(force)
    rec.update(n_all=system.getNumParticles(),n_constraints=system.getNumConstraints())
    rec['stage']='context'
    integrator=mm.VerletIntegrator(.001)
    context=mm.Context(system,integrator,CPU,PROPS)
    rec['platform']=context.getPlatform().getName()
    rec['context_properties']={k:CPU.getPropertyValue(context,k) for k in PROPS}
    assert rec['platform']=='CPU' and rec['context_properties']==PROPS
    context.setPositions(model.positions)
    rec['stage']='minimize'
    e0=context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert np.isfinite(e0)
    rec['energy_before_kj_mol']=float(e0)
    t=time.perf_counter()
    mm.LocalEnergyMinimizer.minimize(context,TOL,MAX_ITER)
    rec['minimize_s']=time.perf_counter()-t
    st=context.getState(getEnergy=True,getPositions=True)
    e1=st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    assert np.isfinite(e1)
    rec['energy_after_kj_mol']=float(e1)
    y=st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    assert np.isfinite(y).all()
    xyz=np.empty_like(x)
    xyz[order]=y[[a.index for a in heavy]]
    rec.update(output_xyz32_sha=sha(xyz.tobytes()),stage='render')
    return render(raw,info,xyz,spans)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('input',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('receipt',type=Path)
    arg=ap.parse_args()
    assert len({x.resolve() for x in (arg.input,arg.output,arg.receipt)})==3
    assert not arg.receipt.exists() and not arg.output.exists()
    rec=dict(platform_requested='CPU',allowed_platforms=PLATFORMS,context_defaults=PROPS,
        precision='OpenMM native CPU kernels; FP32 heavy coordinate input/output',
        cpu_supports_double=CPU.supportsDoublePrecision(),python=sys.executable,
        openmm=importlib.metadata.version('openmm'),openmm_full=mm.version.full_version,
        np_version=np.__version__,seed=SEED,forcefield=XML,
        xml_sha={k:sha((DATA/k).read_bytes()) for k in (*XML,'residues.xml','hydrogens.xml')},
        restraint_k_kj_mol_nm2=K,restraint_k_kcal_mol_A2=10.,max_iterations=MAX_ITER,
        tolerance_kj_mol_nm=TOL,nonbonded='NoCutoff',constraints='HBonds',pH=7.,
        method_sha=sha(Path(__file__).read_bytes()),startup_s=time.perf_counter()-START)
    try:
        raw=arg.input.read_bytes()
        rec['input_sha']=sha(raw)
        out=minim(raw,rec)
        save(arg.output,out)
        rec.update(status='success',stage='done',output_sha=sha(out))
    except Exception as exc:
        param=rec.get('stage') in ('parameterize_h','parameterize_system') and isinstance(exc,ValueError)
        rec.update(status='param_fail' if param else 'crash',error_type=type(exc).__name__,error=str(exc),
                   traceback=traceback.format_exc())
    rec['elapsed_s']=time.perf_counter()-START
    save(arg.receipt,(json.dumps(rec,indent=2,sort_keys=True,allow_nan=False)+'\n').encode())
    print(rec['status'],rec.get('stage'),rec.get('error',''),flush=True)
    return {'success':0,'param_fail':2,'crash':1}[rec['status']]
if __name__=='__main__':
    sys.exit(main())
