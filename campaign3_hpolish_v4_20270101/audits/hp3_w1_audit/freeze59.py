from c3 import *
def lock():
    stop();assert not (D/'locked.json').exists()
    for f in ('protocol.sha256',):verify(D,name=f)
    vals=dict(time=stamp(),package=verify(PK),dev=verify(A))
    vals['physics']=verify(A,'50c864a9041a5da78d37935a19fa6c260ce318642e9b76fb5e189d895b291bcc','physics_frozen.sha256')
    vals['n_source']=0
    for line in (PK/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1);q=PK/n
        if not q.is_relative_to(M) or q.suffix not in ('.py','.json'):continue
        prior=A/q.relative_to(T)
        if prior.exists():assert sha(prior)==h
        vals['n_source']+=1
    assert vals['n_source']>=10 and sha(M/'energy_v4_riding_h.py')=='ecf32effa49d36dd5f04d01b86eba666130692b88d29db1a0222d63c0bc02019'
    assert sha(M/'energy_v31.py')=='66ecc1f8a6bc396d051758b7a01ae8b400206b16fe89e4b8d1c7dadc85c9d976'
    ids={q['target'][:4] for q in load(D/'inventory.json')}|{q['id'][:4] for q in read(U/'lig_b43_review/w0_inputs.tsv')}
    audit=[]
    for f in sorted(M.glob('*.py')):
        v=ast.parse(f.read_text())
        for n in ast.walk(v):
            if isinstance(n,ast.Constant) and isinstance(n.value,str):
                assert not any(k.upper() in n.value.upper() for k in ids),(f,n.lineno,n.value)
            if not isinstance(n,ast.Call):continue
            name=ast.unparse(n.func)
            if name.split('.')[-1] in ('open','read_text','read_bytes','load','run','exec','__import__','eval','urlopen','audit_cif','_reference'):
                audit.append(dict(module=f.name,line=n.lineno,call=name,expr=ast.unparse(n)[:210]))
                assert not f.name.startswith('energy_')
    vals['completion']=stamp()
    table(D/'io_calls.tsv',audit);put(D/'locked.json',vals);print(vals,flush=True)
if __name__=='__main__':lock()
