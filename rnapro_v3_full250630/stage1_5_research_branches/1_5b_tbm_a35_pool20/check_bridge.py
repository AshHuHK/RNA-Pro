"""CPU test of native frozen host and real template blocks. No diffusion/training claim."""
from host15b import *

def main():
    cpu_only()
    tr=runtime()
    torch.set_num_threads(1)
    model,cfg,bridges=host_setup(tr,torch.device('cpu'))
    print('native host ready')
    micro_loss(tr)
    frozen=frozen_digest(model)
    pool=Pool()
    source=frozen_draws(pool)
    op=load_v2().features111_v2
    event=[]
    for i in (0,16):
        d=source[i]
        p=d['p']
        r=pool.catalog[p]
        axes,loc,rna,asym=crop_for(load_assembly(r),r,d['tag'])
        plan=pool.select(p,d['tag'],axes)
        require(plan['status']=='active',p)
        ifd=pool.attach(dict(asym_id=torch.from_numpy(asym)),p,plan,loc,rna,asym)
        L=len(rna)
        support=torch.zeros((L,L),dtype=torch.bool)
        different=0
        forced=0
        for b in ifd['rna_tpl_blocks']:
            cols=b['cols']
            for k in b['slots']:
                f,mask,*_=op(ifd,k,b)
                zero,*_=fixed111(op)(ifd,k,b,zero_geom=True)
                require(torch.equal(f[...,39:104],zero[...,39:104]) and torch.equal(f[...,107:],zero[...,107:]),'control drift')
                require(not zero[...,0:39].count_nonzero() and not zero[...,104:107].count_nonzero(),'geometry not zero')
                different+=int((mask & ~f[...,107].bool()).sum())
                support[cols[:,None],cols[None,:]] |= mask
                # Challenge the old implementation on a separate in-memory copy with one missing frame.
                test_mask=ifd['rna_tpl_frame_mask'].clone()
                row=int(torch.where(mask.diagonal())[0][0])
                test_mask[k,cols[row]]=False
                changed=dict(ifd,rna_tpl_frame_mask=test_mask)
                actual,*_=op(changed,k,b)
                masked,*_=fixed111(op)(changed,k,b,zero_geom=True)
                legacy,*_=op(changed,k,b,zero_geom=True)
                require(torch.equal(actual[...,107],masked[...,107]) and
                        not masked[row,:,107].count_nonzero() and legacy[row,:,107].count_nonzero(),'missing-frame col107')
                forced+=int((masked[...,107]!=legacy[...,107]).sum())
        require(forced>0 and support.any(),'missing direction test')
        z=torch.randn(L,L,128)
        target=torch.randn_like(z)
        derivatives={}
        for arm,bridge in bridges.items():
            bridge.zero_grad(set_to_none=True)
            def delta():
                return bridge.compute_delta_fp32(model.host.template_embedder,dict(ifd,rna_tpl_zero_geom=arm=='zero_geom'),
                             z,z,g_ctx=torch.tensor(1.),n_cycle=4,depth_feat=0.,record_support_mask=True)
            out=delta()
            require(torch.equal(bridge.last_support_mask,support) and torch.count_nonzero(out)==0,'support/zero start')
            (out*target).sum().backward()
            grad=vector(bridge.parameters())
            require(torch.isfinite(grad).all() and grad.norm()>0 and bridge.W0.weight.grad.norm()>0, 'W0 derivative')
            derivatives[arm]=grad
            with torch.no_grad():
                bridge.W0.weight.copy_(model.host.template_embedder.linear_no_bias_u.weight*.1)
                changed=delta()
                require(not changed[~support].count_nonzero() and changed[support].count_nonzero(),'off-block leakage')
                ratio=float(changed[support].square().mean().sqrt()/z[support].square().mean().sqrt())
                require(ratio<=.015001,'RMS limit')
                bridge.W0.weight.zero_()
            event.append(dict(pdb=p,slot=i,arm=arm,valid_pairs=int(support.sum()),native_col107_zero_under_valid_D=different,missing_frame_test_differences=forced,
                              gradient_norm=float(grad.norm()),probe_ratio=ratio,cap_hits=bridge.cap_hits))
        require(not torch.equal(*derivatives.values()),'arms unidentifiable')
    require(frozen_digest(model)==frozen and not torch.cuda.is_initialized(),'host drift')
    report=dict(status='PASS',scope='CPU V1 host template embedder, real crops, synthetic context and objective, no diffusion',
                bridge_parameters=15301,host=HOST_SHA,frozen_sha256=frozen,frozen_drift=0,checks=event)
    emit(HERE/'cpu_checks/bridge.json',report)
    print(report)

if __name__=='__main__':
    main()
