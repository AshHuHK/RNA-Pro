"""Compare the rounding behavior of candidate addcdiv implementations on fixed pre-update weights."""
from replay_coverage import *
def replay(a,m,v,beta1=.9,beta2=.999,t=3,lr3=3.e-6,eps=1e-8):
    step=float(torch.tensor(-lr3/(1-beta1**t),dtype=torch.float32))
    correction=math.sqrt(1-beta2**t)
    c32=float(torch.tensor(correction,dtype=torch.float32))
    vroot=v.double().sqrt().float()
    for tag,d in [("nearest_root",vroot/correction+eps),
            ("nearest_each",(vroot.double()/c32).float()+eps),
            ("nearest_scalar64",(vroot.double()/correction).float()+eps)]:
        yield tag+'.div_fma',(a.double()+(m.double()/d.double()).float().double()*step).float()
    for tag,d in [('divide',v.sqrt()/math.sqrt(1-beta2**t)+eps),
                  ('multiply',v.sqrt()*(1/math.sqrt(1-beta2**t))+eps)]:
        q=m/d
        yield tag+'.cpu_addcdiv',torch.addcdiv(a,m,d,value=step)
        yield tag+'.div_mul_add',a+q*step
        yield tag+'.div_fma',(a.double()+q.double()*step).float()
        yield tag+'.mul_div_add',a+(m*step)/d
        yield tag+'.mul_div_add64',(a.double()+m.double()*step/d.double()).float()
        yield tag+'.reciprocal',a+m*(step/d)
        yield tag+'.reciprocal_fma',(a.double()+m.double()*(step/d).double()).float()
def main():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES') and Path.cwd()==O,'scope')
    torch.set_num_threads(1);os.nice(8)
    seals=pinned(DRY,SEALED)
    for name in ['head_0002.pt','head_0003.pt']:check(sha(DRY/name)==seals[name],'seal')
    c2=raw(DRY/'head_0002.pt');c3=raw(DRY/'head_0003.pt')
    variants=defaultdict(Counter)
    for i,(k,w3)in enumerate(c3['live'].items()):
        s3=c3['optimizer']['state'].get(i)
        if s3 is None:continue
        w2=c2['live'][k]
        m,v=s3['exp_avg'],s3['exp_avg_sq']
        for method,r in replay(w2,m,v):
            err=bits(r,w3);mask=bits(w2,r)!=bits(w2,w3)
            a=variants[method]
            a['abs_max']=max(a['abs_max'],maxabs(r-w3))
            a['bit_mismatch']+=count(err)
            a['mask_mismatch']+=count(mask)
            a['bit_mismatch_zero_v']+=count(err&(v==0))
            a['mask_mismatch_zero_v']+=count(mask&(v==0))
            a['mask_mismatch_multiply_first_zero']+=count(mask&(m*float(-3e-6/(1-.9**3))==0))
    emit(O/'order.json',variants)
    for k,v in sorted(variants.items(),key=lambda x:x[1]['bit_mismatch']):print(k,dict(v))
if __name__=='__main__':main()
