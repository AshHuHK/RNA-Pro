"""Re-parse exactly the two archived mmCIF copies of each of the 12 nominated PDBs."""
from common32 import *
import gemmi
from datetime import date
def audit():
    locations=[Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset/mmcif'),
               T.parent/'RFMcoFold_data_recovery_20261202/raw_mmcif_10825']
    pins={Path(s):h for h,s in (x.split('  ',1) for x in (B3/'inputs.sha256').read_text().splitlines())}
    roster={r['id']:r for r in rows(B3/'Post21.tsv')}
    folds={r['id']:r for r in rows(B15/'oof_scope.tsv')}
    assert set(roster)==set(cand)==set(jobs)==set(IDS) and set(folds)==set(IDS)-{'8FYH'}
    assert len(IDS)==len({k[:4] for k in IDS})==12 and not ({'8VV2','9HRD','9HRF','9HRG'}&{k[:4] for k in IDS})
    for k in IDS:
        r=roster[k];got=[]
        for base in locations:
            path=base/(k[:4].lower()+'.cif')
            assert path in pins and sha(path)==pins[path]
            b=gemmi.cif.read(str(path)).sole_block()
            assert b.find_value('_entry.id').upper()==k[:4]
            hist=b.find('_pdbx_audit_revision_history.',['ordinal','revision_date'])
            first,=[date.fromisoformat(x[1]) for x in hist if int(x[0])==1]
            assert first==min(date.fromisoformat(x[1]) for x in hist)
            assert date(2021,9,30)<first<=date(2025,6,30)
            assert str(first)==r['ordinal1']
            got.append(pins[path])
        f=folds.get(k)
        if f:
            assert f['ordinal1']==r['ordinal1'] and f['same_pdb']=='False' and f['fold']==r['teacher']
            later=json.loads(f['later_panel']);family=json.loads(f['same_panel_family'])
            assert all(roster[x]['ordinal1']>r['ordinal1'] for x in later)
            assert all(roster[x]['family']==r['family'] for x in family)
        else:later=family=None
        yield dict(id=k,PDB=k[:4],ordinal=1,release=r['ordinal1'],family=r['family'],method=r['method'],
                   fold=r['teacher'],clean18=r['clean18'],shared18=r['shared18'],later_training=later,
                   same_family_training=family,copies=len(got),copy_sha=got)
if __name__=='__main__':
    data=list(audit())
    assert sum(bool(r['later_training']) for r in data)==10
    assert sum(r['clean18']=='True' for r in data)==7
    assert sum(bool(r['same_family_training']) and r['clean18']=='True' for r in data)==1
    print(len(data),'PDBs',sum(r['copies'] for r in data),'copies, verified')
    out('release',data)
