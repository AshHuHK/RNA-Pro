"""Disambiguate Oracle slots and directly verify supplemental sugar stereochemistry."""
from tables import *
from scale39 import coordinates
def examine():
    ideal=load(B12/'ideal_signs.json')
    slots=[("C1'","O4'","C2'","N9"),("C2'","C1'","C3'","O2'"),("C3'","C2'","C4'","O3'"),("C4'","C3'","C5'","O4'")]
    for section in ['a','b','oracle']:
        b=read_result([section]);tab=rows(D/(section+'_sugar_precision.tsv'))
        assert len(tab)==len(b)
        for ((v,k,s,e,t),r),line in zip(b.items(),tab):
            assert (k,s,e,t)==(line['id'],int(line['seed']),line['entity'],line['stage'])
            x,_=coordinates(r);q=seq(k);events=[];c=[0]*4
            def sign(i,names):
                p,a,b,d=[np.asarray(x[i,n if n!='N9' or q[i] in 'AG' else 'N1'],float) for n in names]
                return float((a-p).dot(np.cross(b-p,d-p)))
            for i,u in enumerate(q):
                for j,entry in enumerate(slots):
                    val=sign(i,entry)
                    if val*ideal[u][entry[0]]<=0:
                        events.append([i+1,u,entry[0],val]);c[j]+=1
            assert c==[int(line['bad'+str(i+1)]) for i in range(4)]
            g20=(sign(19,slots[3]) if k=='8F0N_A' else '')
            if g20!='':assert q[19]=='G'
            yield dict(scope=section,slot=v,id=k,seed=s,entity=e,stage=t,source=r['source'],centers=4*len(q),unexpected=sum(c),events=events,G20_C4=g20,ideal_G_C4=ideal['G']["C4'"])
if __name__=='__main__':
    check_process();z=list(examine());out('stereo_review',z)
    print(len(z),sum(r['centers'] for r in z),sum(r['unexpected'] for r in z))
    for r in z:
        if r['unexpected'] or (r['id']=='8F0N_A' and r['seed']==20261241 and r['entity']=='K2'):print(r)
