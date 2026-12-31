"""Fixed Wave 1C design, old/new seeds are disjoint. No input labels."""
from collections import Counter
NEW=tuple(range(20261234,20261239))
OLD=tuple(range(20261231,20261234))
TARGETS=('7Q6L','7QA2','8U5R_A','8Q4O')
GROUPS=(('RNA',('NoForceV2','HogOnly','TwoStage')),
        ('K2',('NoForceV2','ExplicitCoord','HogOnly','CoordHog','CoordTwoStage')),
        ('LI2',('NoForceV2','HogOnly','CoordHog')))
AUX=('CoordTwoStage','NoForce_Restart','CoordTwoStage_Restart')
def jpair(modes):
    return tuple(j+'_'+m for j in ('Jrev','Jswap') for m in modes)
def design(queue):
    if queue=='sentinel':
        yield '7Q48',NEW[0],'K2',('CoordHog',)
    if queue in ('all','factor','decoys'):
        for seed in NEW:
            if queue=='decoys':
                yield '7Q48',seed,'K2',jpair(('HogOnly','CoordHog','CoordTwoStage'))
            else:
                for e,arms in GROUPS:
                    yield '7Q48',seed,e,arms
    if queue in ('all','restart','decoys'):
        for name in TARGETS+('7Q48',):
            for seed in OLD if name=='7Q48' else OLD[:1]:
                yield name,seed,'K2',jpair(('CoordTwoStage','CoordTwoStage_Restart')) if queue=='decoys' else AUX
def amp(arm):
    return 0. if arm.startswith('NoForce') else .12
if __name__=='__main__':
    for queue,expected in [('factor',55),('restart',21),('all',76),('decoys',58),('sentinel',1)]:
        jobs=[(n,s,e,k) for n,s,e,arms in design(queue) for k in arms]
        assert len(jobs)==len(set(jobs))==expected
        print(queue,len(jobs),Counter((e,k) for n,s,e,k in jobs))
