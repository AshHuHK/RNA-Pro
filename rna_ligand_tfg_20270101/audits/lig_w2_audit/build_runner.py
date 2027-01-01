"""Only change the input, layout and execution matrix around the sealed W0 pairing and gate code."""
from pathlib import Path
import os,ast,csv,sys,hashlib
X=Path(__file__).resolve().parent;T=X.parents[1];E=T/'exp';B=E/'lig_w0_v1def'
ion=sys.argv[1]=='ion';assert sys.argv[1] in ['ion','confirm']
W=E/('lig_w2_ion_d2' if ion else 'lig_w2_confirm_v1def')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (W/'src/SHA256SUMS').exists()
assert sha(B/'SHA256SUMS')=='88cfccbfb5901ff65058ea112446fd374752151b99a8680f9aff05617b5a42c2'
for row in (B/'src/SHA256SUMS').read_text().splitlines():
    h,s=row.split('  ',1);assert sha(B/'src'/s)==h
    if Path(s).name!='run_lig.py':assert sha(W/'src'/s)==h
inp='ion_inputs.tsv' if ion else 'confirm_inputs.tsv'
rows=list(csv.DictReader((W/inp).open(),delimiter='\t'))
assert len(rows)==len({r['id'] for r in rows})>0 and set(rows[0])==({'id','seq'} if ion else {'id','seq','ccd'})
s=(B/'src/run_lig.py').read_text()
def block(a,b,v):
    global s
    i=s.index(a);j=s.index(b,i);s=s[:i]+v+s[j:]
s='"""Wave 2 raw inference. Input whitelist only. Fixed seed pairing."""\n'+s[s.index('import csv'):]
block('SENT=W/','SRC_NAME=',f"""assert FLAVOR=={('v2' if ion else 'v1def')!r}
RESULTS=W/'results'
INPUT=W/{inp!r}
INPUT_SHA={sha(W/inp)!r}
FIRST=20270111
""")
s=s.replace("if not p.is_relative_to(TEAM):return","if p.suffix.lower() in ('.pdb','.cif','.mmcif','.parquet','.ent') and p.name!='components.cif':raise PermissionError(p)\n    if not p.is_relative_to(TEAM):return")
s=s.replace("in (INPUT,W/'expected.json')","==INPUT").replace('RESULTS,SENT,','RESULTS,')
if ion:
    block('    assert 0<r<end','def extend_pair',"""    assert 0<r==end and lig is None
    assert all(seq[t]==base for t,base in zip(arr['token'][:r],arr['res_name'][:r]))
    assert all(e.upper()=='MG' for e in arr['element'][end:]) and all(c=='MG' for c in arr['res_name'][end:])
    assert len(set(arr['chain_id']))==1+nmg and len(set(arr['chain_id'][:r]))==1
    assert not (set(arr['element'])&{'H','D'})
    assert torch.isfinite(feat['ref_pos']).all()
    return arr,dict(n_rna=r,n_lig=0,n_mg=nmg,atoms_sha={k:digest(v) for k,v in arr.items()})
""")
block("    assert len(rows)==", "    JOB.mkdir()",f"""    assert len(rows)==len({{r['id'] for r in rows}})=={len(rows)}
""")
block('    for r in (rows[:1]','                check_stop()',"""    for ix,r in enumerate(rows):
        name,seq,lig=r['id'],r['seq'],r.get('ccd')
        for seed in range(FIRST,FIRST+3):
            sentinel=ix==0 and seed==FIRST
            group=RESULTS/name/str(seed)
            group.mkdir(parents=True)
            for arm,nmg in """+("[('RNA',0),('RNA_MG2',2)]" if ion else "[('L0',0)]")+":\n")
if ion:
    block("                desc=describe","                if nmg:desc", "                desc=describe('rna_ion',seq)\n")
block("                if sentinel and SINGLE:", "                print('DONE'",'')
block("            if sentinel:\n                write(SENT","    write(JOB/'verified.json'",f"    assert len(inventory)=={len(rows)*(6 if ion else 3)}\n")
ast.parse(s)
with (W/'src/run_panel.py').open('x') as f:f.write(s)
print(inp,len(rows),sha(W/inp),sha(W/'src/run_panel.py'))
