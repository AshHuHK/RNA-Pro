"""Exercise cache integrity, pairing and crop support, including negative cases."""
from train_stage15b_tbm_3arms import *

SCHEDULE_SHA='19fe7aafe7a98e5ff1c98ee445856557ad9052ad3d4c4420c8835751e02aa73d'

def main():
    cpu_only()
    tr=runtime()
    torch.set_num_threads(1)
    slots,steps,u=read_schedule(SCHEDULE_SHA)
    receipts=cache_receipts(slots)
    ledger=list(rows(HERE/'cpu_checks/inputs24.jsonl'))
    require(len(ledger)==len(receipts)==24,'input coverage')
    pool=Pool()
    counts=Counter()
    op=load_v2().features111_v2
    fixed=fixed111(op)
    for i,(rec,event) in enumerate(zip(receipts,ledger,strict=True)):
        sample,cond,info=from_cache(slots[i],rec)
        require(all(info[k]==v for k,v in event.items() if k!='seconds'),('CPU replay',i))
        require(info['length']<=512 and info['msa_rows']>0,'shape')
        ifd=sample['input_feature_dict']
        require(len(ifd['token_index'])==len(cond['s_mask'])==info['length'],'token axis')
        counts['protein_templates']+=info['template']['selected']
        counts['rnet2']+=int(info['rnet'])
        counts['rfm']+=int(sample['cond_2d']['rfm_used'])
        counts['active']+=int(ifd['rna_tpl_has'])
        counts['input_replay']+=1
        if ifd['rna_tpl_has']:
            require(ifd['rna_tpl_anchor'].shape[0]==4,'more than four slots')
            used=set()
            for b in ifd['rna_tpl_blocks']:
                cols=b['cols']
                require(used.isdisjoint(cols.tolist()) and (ifd['asym_id'][cols]==b['aid']).all(),'block ownership')
                used.update(cols.tolist())
                require(len(b['slots'])<=4 and len(set(b['orig_pos'].tolist()))==len(cols),'unique residues')
                for k in b['slots']:
                    real,mask,c,valid=op(ifd,k,b)
                    zero,zmask,*_=fixed(ifd,k,b,zero_geom=True)
                    require(qualified(c[valid].numpy()) and torch.equal(mask,zmask),'anchor geometry')
                    require(torch.equal(real[...,39:104],zero[...,39:104]) and torch.equal(real[...,107:],zero[...,107:]),'107 control')
                    require(not zero[...,:39].count_nonzero() and not zero[...,104:107].count_nonzero(),'nonzero control')
                    counts['features']+=1
        del ifd,sample,cond
    for n in range(21):
        q={'pdb':'cpu','aid':2,'query_sha256':'a'*64,'pool_k':n}
        require(picks(q,'eval',False)[1]==list(range(min(4,n))),'top4')
        for t in range(100):
            mode,idx=picks(q,str(t))
            require(idx==sorted(set(idx)) and all(0<=j<n for j in idx) and
                    ((not n and not idx) or 1<=len(idx)<=min(4,n)) and (mode,idx)==picks(q,str(t)),'deterministic K')
            if mode=='prefix':
                require(idx==list(range(len(idx))),'prefix')
    tests={}
    for name,a in dict(two=[[0,0,0],[1,0,0]],repeated=[[0,0,0],[0,0,0],[1,0,0]],
                       collinear=[[0,0,0],[1,1,1],[2,2,2]],nonfinite=[[0,0,0],[0,1,0],[1,0,np.nan]]).items():
        tests[name]=not qualified(np.array(a))
    public=PublicOnly({'safe':date(2024,1,1),'late':date(2025,7,1),'none':None})
    tests['positive_date']='safe' not in public and all(x in public for x in ('late','none','unknown'))
    def rejected(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    fixture=dict(pdb_id='safe',query_release_date='2025-01-01',cutoff='2024-11-02',n_selected=1,
                 selected_templates=[dict(pdb='safe',release_date='2024-01-01')])
    parent=dict(pdb_id='safe',release_date='2025-01-01')
    tests['self']=rejected(lambda:public.audit([fixture],parent))
    tests['cut']=rejected(lambda:public.audit([dict(fixture,cutoff='2024-11-03')],parent))
    tests['tamper']=rejected(lambda:from_cache(slots[0],dict(receipts[0],byte_sha='0'*64)))
    tests['bad_K']=rejected(lambda:picks(dict(q,pool_k=21),'bad'))
    tests['parent_step']=rejected(lambda:load_parent(None,Path('ckpt_step_2500/ema_eval.pt'),'a'*64))
    tests['stale']=rejected(lambda:pool.attach({'rna_tpl_has':False},'',None,None,None,None))
    require(all(tests.values()),tests)
    require(not torch.cuda.is_initialized() and counts['active']==5 and counts['protein_templates']>0 and counts['rfm'] and counts['rnet2'],'preflight')
    report=dict(status='PASS',scope='real CPU slots and independent prefetch replay, no GPU execution',cache=CACHE_SHA,
                schedule=SCHEDULE_SHA,updates=u,counts=counts,checks=tests,draw_tests=2100,first3=steps[:3])
    emit(HERE/'cpu_checks/inputs.json',report)
    print(report)

if __name__=='__main__':
    main()
