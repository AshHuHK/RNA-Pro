"""Check early and late integrated RMS by sigma band, no pose or score input."""
from lock import *
rows=[]
for q in csv.DictReader((D/'ranks.tsv').open(),delimiter='\t'):
    k,s,a=q['target'],q['seed'],q['arm']
    if a=='NoForce':continue
    tag='Diag_Oracle_cWW_NC17_TFG' if a=='Diag_EarlyMid_Oracle_2D' else 'Diag_J_2D_shuf'
    early=load(D/'poses/v2'/k/s/a/'steps.json')['steps']
    late=load(D.parent/'lig_w1_d4_tfg/poses/v2'/k/s/tag/'steps.json')['steps']
    assert [x['t'] for x in early[74:]]==[x['t'] for x in late]
    assert all(x['eff_amp']==.1 for x in early+late)
    assert len(early)==140 and len(late)==66
    val={}
    for name,g in [('all',early),('high',early[:74]),('overlap',early[74:]),('late',late)]:
        val[name]=sum(t['actual_rms'] for t in g)
        val[name+'_normalized']=sum(t['actual_rms']/t['t'] for t in g)
        val[name+'_zero']=sum(t['actual_rms']==0 for t in g)
    val['ratio']=val['all']/val['late']
    val['normalized_ratio']=val['all_normalized']/val['late_normalized']
    rows.append(dict(target=k,seed=s,arm=a,**val))
assert len(rows)==12
write('bands.tsv',rows)
for key in val:
    x=[r[key] for r in rows]
    print(key,min(x),st.mean(x),max(x))
