"""Score every sealed prediction. Never uses a metric to assign a rank or select a model."""
from cif62 import *
from physical62 import *
from shape62 import *
def runjob(job):
    base,k,s=job;stop()
    v=tag(base,k,s);prefix=D/'measure'/v
    assert ready(*job)
    r=cases[k];a=load(D/'masks'/(k+'.json'));mask=a['mask']
    y={(h,i,n):np.array(p,float) for h,i,n,p in a['data']}
    raw,inputs=original(*job);checks=[];allrows=[]
    items=[('raw',raw,None,dict(status='raw',reasons=[],pose=inputs['source'],prot_move=0.,max_move=0.,changed=0))]
    for m in MODES[1:]:
        items.append((m,*readout(base,k,s,m,raw,inputs)))
    for m,t,receipt,special in items:
        x=dict(zip(t['keys'],t['xyz'],strict=True))
        geo,details=measure(x,r['seq'])
        sid=v+'_'+m
        put(D/'lw_input'/(sid+'.json'),dict(id=sid,**ann(k,x,mask)))
        geom,diff=shape(x,y,r,mask)
        put(prefix/(m+'.json'),dict(maskhash=sha(D/'masks'/(k+'.json')),cif=special['pose'],**details,**diff))
        if receipt:
            checks.append(concordance(raw_geo,receipt['before']))
            checks.append(concordance(geo,receipt['after']))
            for label in ['pp15','pp20','p15','p30','ca','n_common','pairs_i15','n_contacts']:
                assert first.get(label)==(geo|geom).get(label),label
            if special['status']=='accepted':assert geo['safe_narrow']
            if special['status']=='unchanged':assert geo['safe']
            if special['status']=='rollback':assert special['pose']==inputs['source']
        else:raw_geo=geo;first=geo|geom
        row=dict(**info(k),id=sid,base=base,seed=s,mode=m,**inputs,**special,**geo,**geom,meta_hash=t['cat_sha'],text_hash=t['byte_sha'],frozen_hash=t['fixed_sha'])
        allrows.append(row)
    assert len({a['meta_hash'] for a in allrows})==len({a['text_hash'] for a in allrows})==1 and sum(checks)==88
    put(prefix/'three.json',allrows)
    return v,[row['safe'] for row in allrows],[row['probe_clashes'] for row in allrows]
def main(wait):
    todo=list(itertools.product(PRED,cases,SEEDS));done=0
    with ProcessPoolExecutor(max_workers=3) as pool:
        while todo:
            stop()
            available=[t for t in todo if ready(*t)]
            if not available:
                if not wait:return
                time.sleep(4);continue
            for job,res in zip(available,pool.map(runjob,available),strict=True):
                todo.remove(job);done+=1;print(done,*res,stamp(),flush=True)
    print('Complete',done,stamp())
if __name__=='__main__':main('follow' in sys.argv)
