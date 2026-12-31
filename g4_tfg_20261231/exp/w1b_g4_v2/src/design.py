"""Predeclared schedule. No structures or model needed."""
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[2]/"w1_pilot/src"))
from routes import A,B
MAIN=('7Q48','7SXP','8Q4O','8U5R_A')
SUPP=('8TNS','8FYH')
ALL=MAIN+SUPP+tuple(n for n in A+B if n not in MAIN+SUPP)
SEEDS=(20261231,20261232,20261233)
IONS=('7SXP','7Q48')
def design(queue):
    if queue=='sentinel':
        yield '7Q48',SEEDS[0],'RNA',[('Arm2_HogOnly',.12)]
        return
    if queue in ('main','all','decoys'):
        for n in ALL:
            if queue=='decoys':
                if n in MAIN+('8TNS',):
                    yield n,SEEDS[0],'RNA',[(j,a) for j in ('Jrev_HogOnly','Jswap_HogOnly') for a in (.12,.16)]
                continue
            arms=[('RepairOnlyV2',0.)]
            if n in MAIN:arms.append(('Arm1_C1UndirV2',.12))
            if n in MAIN+('8TNS',):arms+=[(j,a) for j in ('Arm2_HogOnly','Arm2_TwoStage') for a in (.12,.16)]
            if n in ('8Q4O','8TNS'):arms.append(('Arm_AntiTrapV2',.16))
            yield n,SEEDS[0],'RNA',arms
    if queue in ('ions','all','decoys'):
        for n in IONS+tuple(k for k in ALL if k not in IONS):
            for seed in (SEEDS if n in IONS else SEEDS[:1]):
                if queue=='decoys':
                    if n in IONS:yield n,seed,'K2',[(j,.12) for j in ('Jrev_CoordHog','Jswap_CoordHog')]
                    continue
                if seed!=SEEDS[0]:yield n,seed,'RNA',[('RepairOnlyV2',0.)]
                for e in ('K2','LI2'):
                    arms=[('NoForceV2',0.)]
                    if n in IONS:
                        arms.append(('ExplicitCoord',.12))
                        if e=='K2':arms.append(('CoordHog',.12))
                    yield n,seed,e,arms
if __name__=='__main__':
    from collections import Counter
    for queue,total in [('all',92),('decoys',32),('sentinel',1)]:
        jobs=[(n,s,e,name,a) for n,s,e,arms in design(queue) for name,a in arms]
        assert len(jobs)==len(set(jobs))==total
        print(queue,total,Counter((e,name,a) for n,s,e,name,a in jobs))
