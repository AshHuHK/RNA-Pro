"""Post-hoc, protocol-matched TwoStage diagnostics requested in §11. Disjoint from the primary grid."""
from run_gpu1 import D,S,T,w,h,guard,sha,json,sys
def checked():
    guard();w.guard()
    for line in (D/'extra_inputs.sha256').read_text().splitlines():
        digest,p=line.split('  ',1)
        assert sha(D/p)==digest
@h.torch.no_grad()
def run():
    checked()
    label=sys.argv[1]
    assert label.isalnum()
    job=D/label;job.mkdir()
    net,state,info=w.load_host(job,1)
    assert info['verified_before']==4092
    g=job/'gate';g.mkdir();w.gate(net,state,g,info)
    k='7SXP';s=20261231
    ref=w.ref_for(k,s);base=S.parent/'results'/k/str(s)
    root=D/'two_stage'/k/str(s)
    root.mkdir(parents=True,exist_ok=True)
    ctx=w.capture_sample(net,k,s,'RNA',ref,root)
    kw,atoms,src,z,tape,top,seq=ctx
    scores=[]
    for label0 in ('Arm2','Jrev','Jswap'):
        checked()
        arm=label0+'_TwoStage'
        f=root/('RNA_'+arm+'_a12')
        if not w.complete(f):
            f.mkdir(exist_ok=True)
            rings,stems=w.read_hint(k,arm)
            meta=dict(src,name=k,seed=s,entity='RNA',arm=arm,eff_amp=.12,budget=.12,oracle=True,
                batch=ref.parent.parent.name,sha_native=sha(ref/'native.npz'),rna_tape_sha=sha(ref/'tape.npz'),
                src_sha=sha(S/'SHA256SUMS'),rings=rings,stems=stems,hint_sha=sha(w.HINT))
            guide=w.build_v2(top,seq,rings,stems,'Arm2_TwoStage')
            w.paired(net,ctx,guide,meta,f,ref)
        assert w.complete(f) and w.verify(net,state)==4092
        m=json.loads((f/'meta.json').read_text())
        assert m['arm']==arm and m['vjps']==66 and m['tail_slots']==40 and m['seed']==s
        if label0=='Arm2':
            for field in ('raw.npz','polished.npz','tail.json','step_stats.json','raw_conf.json','polished_conf.json'):
                assert sha(f/field)==sha(base/f.name/field),field
        scores.append([arm,sha(f/'raw.npz'),sha(f/'polished.npz')])
    checked()
    w.write(job/'verified.json',dict(verified_after=w.verify(net,state),endpoints=scores))
    w.seal(job);print('COMPLETE',label,'TwoStage',len(scores))
if __name__=='__main__':run()
