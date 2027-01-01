"""Archive pre-matching controls untouched, selected by dose logs only."""
import json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
assert not (D/'ranks.tsv').exists() and not (D/'calibration').exists()
moves=[]
for p in sorted((D/'poses/v2').glob('*/*/Blind_RFM_PurePre21_TFG/steps.json')):
    x=json.loads(p.read_bytes())
    inactive=[q['i'] for q in x['steps'] if q['actual_rms']==0]
    if not inactive:continue
    for a in ['NonSpec_Compress','J_2D_shuf']:
        src=p.parent.parent/a
        if not (src/'meta.json').exists():continue
        y=json.loads((src/'steps.json').read_bytes())
        if inactive!=[q['i'] for q in y['steps'] if q['actual_rms']==0]:
            ratio=sum(q['actual_rms'] for q in x['steps'])/sum(q['actual_rms'] for q in y['steps'])
            dest=D/'calibration'/src.relative_to(D/'poses')
            print(src.relative_to(D),ratio,inactive)
            moves.append((src,dest))
assert len(moves)==4
for src,dest in moves:
    dest.parent.mkdir(exist_ok=True,parents=True)
    src.rename(dest)
