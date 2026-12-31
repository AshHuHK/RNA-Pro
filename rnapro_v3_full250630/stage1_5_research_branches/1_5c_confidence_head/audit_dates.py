"""Scan all signed C1 fit/evaluation PKLs plus the dual-date auxiliary cases. No other coordinates."""
from contract import *
import gzip,pickle,numpy as np
def run():
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    os.nice(6)
    x=plan()
    aux={k['pdb_id']:k for k in rows(F/'onehop_final.jsonl')}
    dual={k:a for k,a in aux.items()if a['release_date']!=a['input_release_date']}
    slots={s['pdb_id']:s for s in x['training']+x['panel']}
    seen={}
    for key,s in {**dual,**slots}.items():
        pub=dt.date.fromisoformat(s['release_date'])
        inp=dt.date.fromisoformat(aux[key]['input_release_date']) if key in aux else pub
        check(max(pub,inp)<=CUT,'source date')
        path=Path(s['bioassembly_pkl'])
        raw=path.read_bytes()
        check(digest(raw)==s['pkl_sha256'],'PKL SHA')
        b=pickle.loads(gzip.decompress(raw))
        actual=dt.date.fromisoformat(str(b['release_date']))
        check(b['pdb_id'].lower()==key and actual<=CUT and len(b['token_array'])==s['n_tokens'],'metadata '+key)
        mask=b['atom_array'].is_resolved.astype(bool)
        check(int(mask.sum())>0 and np.isfinite(b['atom_array'].coord[mask]).all(),'no experimental labels')
        if actual!=inp:print('PKL date mismatch',s['domain'],key,pub,inp,actual,flush=True)
        seen[key]=dict(pdb=key,path=str(path),sha256=s['pkl_sha256'],release_date=pub.isoformat(),
                input_release_date=inp.isoformat(),pkl_release_date=actual.isoformat(),
                template_cutoff=(min(pub,inp,actual)-dt.timedelta(days=60)).isoformat(),
                domain=s['domain'],slot_idx=s.get('slot_idx'),step=s.get('step'),atoms=len(mask),resolved=int(mask.sum()))
        del b,raw
        if len(seen)==len(dual):
            data=[seen[k]for k in dual]
            emit(Z/'date_audit.json',dict(role='all signed auxiliary metadata disagreements',aux_pool=len(aux),
                pinned_source=str(F/'onehop_final.jsonl'),sha256=PINS[F/'onehop_final.jsonl'],
                n_dual=len(dual),n_fit=sum(k in slots for k in dual),records=data))
            print('dual dates',len(dual),'verified',flush=True)
        if len(seen)%250==0:print('PKLs',len(seen),flush=True)
    check(len(seen)==len(set(slots)|set(dual)) and len(slots)==2212,'coverage')
    emit(Z/'cpu_pkls.json',dict(source_plan=signature(x),n_checked=len(seen),n_fit=2188,n_panel=24,
         n_dual_nonfit=len(set(dual)-set(slots)),records=list(seen.values())))
    print('PKL check PASS',len(seen))
if __name__=='__main__':run()
