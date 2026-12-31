"""Incremental date rule. Only the protein-template query gets the earlier public date."""
from cpu15b import *
import cpu15b as cpu

DATE_SHA='06b2d9e6269c10ecef7b95124682b7615b21affe18a1d005ddd9b12a01f520d5'
DATES=HERE/'dates'

def date_index():
    check(DATES/'SHA256SUMS',DATE_SHA)
    db={d['pdb']:d for d in rows(check(DATES/'pdb_dates.jsonl','a027d637e3417920681c4a370d7b5f59949a2c800011701d6e9539f359d985cb'))}
    require(len(db)==1446,'date roster')
    for r in db.values():
        dt=min(date.fromisoformat(r['first']),date.fromisoformat(r['pkl']))
        require(dt.isoformat()==r['query'] and (dt-timedelta(days=60)).isoformat()==r['cutoff'],'date minimum')
    return db

class DualDates(PublicOnly):
    def __init__(self,parsed):
        super().__init__(parsed)
        self.db=date_index()

    def audit(self,records,assembly):
        d=self.db[assembly['pdb_id']]
        require(d['first']==assembly['release_date'] and d['pkl_sha256']==assembly['pkl_sha256'],'query provenance')
        summary=super().audit(records,dict(assembly,release_date=d['query']))
        require(summary['cutoff']==d['cutoff'],'cutoff drift')
        return summary

def init_dual():
    cpu.init_worker()
    tf=cpu.feat.template_featurizer
    dates=DualDates(tf._release_dates_parsed)
    # Apply the tighter date BEFORE calling the existing source manager, filter or sampler.
    original=tf.make_template_features
    def make_features(bioassembly_dict,selected_token_indices,entity_to_asym_id_int):
        p=bioassembly_dict['pdb_id'].lower()
        d=dates.db[p]
        require(bioassembly_dict['release_date']==d['pkl'],'physical date changed')
        require(cpu.reader.catalog[p]['release_date']==d['first'],'signed first public date changed')
        return original(dict(bioassembly_dict,release_date=d['query']),selected_token_indices,entity_to_asym_id_int)
    tf.make_template_features=make_features
    tf.banned_template_pdbs=dates
    cpu.dates=dates

def actual_evidence(records,d,slot):
    selected=[]
    for rec in records:
        require(rec['pdb_id']==d['pdb'] and rec['query_release_date']==d['query'] and rec['cutoff']==d['cutoff'],'date mismatch')
        for t in rec['selected_templates']:
            require(t['pdb']!=d['pdb'] and t['release_date']<=d['cutoff'],'late or self-hit')
            selected.append([t['pdb'],t['release_date']])
    return dict(slot=slot,pdb=d['pdb'],cutoff=d['cutoff'],first=d['first'],pkl=d['pkl'],selected=selected,
                count=len(selected),max_selected=max((t[1] for t in selected),default=None),
                chains=len(records),audit=sha(canon(records).encode()))
