"""Conservative template cutoffs for every discrepant C1 input, keeping signed public dates."""
from contract import *
def run():
    pl=plan()
    a=json.loads((Z/'cpu_pkls.json').read_text())
    check(a['source_plan']==signature(pl) and len(a['records'])==2244,'coverage')
    slots={k['pdb_id']:k for k in pl['training']+pl['panel']}
    sources={k['pdb_id']:k for file in ['catalog.jsonl','onehop_final.jsonl'] for k in rows(F/file)}
    delta=[]
    for row in a['records']:
        k=row['pdb'];src=sources[k]
        pub=src['release_date']
        actual=row['pkl_release_date']
        check(pub==row['release_date'] and row['sha256']==src['pkl_sha256'] and row['path']==src['bioassembly_pkl'],'identity')
        check(max(dt.date.fromisoformat(pub),dt.date.fromisoformat(actual))<=CUT and row['resolved']>0,'labels/date')
        check(actual==src.get('input_release_date',actual),'different input release date')
        q=min(pub,actual)
        check(row['template_cutoff']==(dt.date.fromisoformat(q)-dt.timedelta(days=60)).isoformat(),'cutoff')
        if pub!=actual:
            r=dict(row)
            if k not in slots:role='auxiliary_unselected'
            elif slots[k]['step']==0:role='mechanism'
            elif src['domain']==AUX:role='auxiliary_fit'
            else:role='main_fit'
            if src['domain']!=AUX:r.pop('input_release_date')
            delta.append(dict(r,query=q,role=role,source='catalog.jsonl' if src['domain']!=AUX else 'onehop_final.jsonl'))
    out=dict(rule='No deletion. Public date unchanged. Use min(public, PKL) - 60 days for templates. For auxiliary PKLs check against explicit input_release_date.',
        note='cpu_pkls.json input_release_date for main is an audit comparison placeholder equal to release_date. Only auxiliary manifest records have this field.',
        n=len(delta),roles=dict(Counter(k['role'] for k in delta)),domains=dict(Counter(k['domain'] for k in delta)),
        pkl_earlier=sum(k['pkl_release_date']<k['release_date']for k in delta),n_checked=len(a['records']),
        evidence=sha(Z/'cpu_pkls.json'),signed_plan=signature(pl),pinned=pl['pins'],records=delta)
    emit(Z/'dual_dates_full.json',out)
    print(out['roles'],out['domains'],out['pkl_earlier'],sha(Z/'dual_dates_full.json'))
if __name__=='__main__':run()
