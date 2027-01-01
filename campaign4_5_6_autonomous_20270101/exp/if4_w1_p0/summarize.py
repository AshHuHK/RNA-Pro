"""Post hoc effect and coverage interpretation, without modifying frozen adjudication."""
from common import *
from statistics import median
import csv,json
from collections import defaultdict
from decimal import Decimal
def rows(name):
    with open(D/'diagnostic'/name) as f:yield from csv.DictReader(f,delimiter='\t')
def save(name,items):
    with open(D/name,'x') as f:
        w=csv.DictWriter(f,list(items[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(items)
def a():
    basic=defaultdict(list);s=defaultdict(list);anchor={}
    for r in rows('p0a.tsv'):
        if r['arm']!='TrueForce':continue
        id=r['id'];dom=r['domain'];kind=r['kind']
        if kind not in ('rigid','flex'):anchor[id,dom,kind]=r;continue
        basic[dom].append(r)
        if r['hard']=='0' and float(r['lrms'])<2:s[id,dom].append(r)
    for dom,rr in basic.items():
        clean=[r for r in rr if r['hard']=='0']
        top=max(clean,key=lambda r:Decimal(r['peak']))
        print('A',dom,'clean / all',len(clean),len(rr),'coverage peak >1e-4',sum(Decimal(r['peak'])>Decimal('.0001') for r in clean),
              'max observed ortho peak/angle',top['peak'],top['theta'],'angle>=85',sum(float(r['theta'])>=85 for r in clean))
    data=[]
    def noint(x):return Decimal(x['E'])-Decimal(x['I'])
    for key,raw in anchor.items():
        ident,dom,kind=key
        if kind!='real':continue
        cry=anchor[ident,dom,'crystal'];p=s[ident,dom]
        data.append(dict(id=ident,domain=dom,lrms=raw['lrms'],hard_crystal=cry['hard'],hard_raw=raw['hard'],
            n_near=len(p),I_raw=raw['I'],I_crystal=cry['I'],E_raw=raw['E'],E_crystal=cry['E'],
            median_E_near=median([Decimal(x['E']) for x in p]) if p else None,
            raw_E_minus_I=noint(raw),crystal_E_minus_I=noint(cry),near_E_minus_I=median([noint(x) for x in p]) if p else None))
    save('anchor_costs.tsv',data)

def b():
    data={};b=defaultdict(dict)
    for r in rows('p0b.tsv'):
        key=(r['id'],r['kind'],r['idx'])
        b[r['arm']][key]=r
    truth=b['TrueForce'];summ=[]
    for name,cells in b.items():
        assert cells.keys()==truth.keys()
        for domain in ['all','nohard','both_clean','real_miss','real_hit']:
            selected=[]
            for key,row in cells.items():
                raw=truth[key];real=key[1]=='real'
                miss=Decimal(truth[key[0],'real','1']['lrms'])>=2
                if domain.startswith('real') and (not real or miss!=(domain=='real_miss')):continue
                if not domain.startswith('real') and real:continue
                if domain in ['nohard','both_clean'] and row['hard']!='0':continue
                if domain=='both_clean' and (raw['hard_after']!='0' or row['hard_after']!='0'):continue
                selected.append((raw,row))
            down=lambda r:int(r['accepted']=='1' and Decimal(r['dl'])<0)
            q=dict(arm=name,domain=domain,n=len(selected),common_hard=sum(int(x['hard']) for x,y in selected),
               truth_down=sum(down(x) for x,y in selected),arm_down=sum(down(y) for x,y in selected),
               true_only=sum(down(x)>down(y) for x,y in selected),arm_only=sum(down(x)<down(y) for x,y in selected),
               accepted=sum(int(y['accepted']) for x,y in selected),after_hard=sum(int(y['hard_after']) for x,y in selected),
               median_Datt=median(Decimal(y['Datt']) for x,y in selected),
               median_dl=median(Decimal(y['dl']) for x,y in selected),
               max_D=max(Decimal(y['D']) for x,y in selected))
            summ.append(q)
            if name=='RepulsionOnly':print('B',q)
    save('effect.tsv',summ)
    required={'J_perm_DA','J_shift_stack','NonSpec_Compress'}
    for r in rows('b/doses.tsv'):
        k=(r['id'],r['kind'],r['idx'])
        data.setdefault(k,set())
        if r['identifiable']=='1':data[k].add(r['arm'])
    assert data.keys()==truth.keys()
    print('Joint dose pass',sum(required<=q for q in data.values()),len(data),'real',sum(required<=q for k,q in data.items() if k[1]=='real'))
    print('RNA max',max(Decimal(y['rna_move']) for cells in b.values() for y in cells.values()),'D max',max(q['max_D'] for q in summ))
    for i in sorted(set(k[0] for k in truth)):
        print('DL',i,*(round(Decimal(truth[i,'real',str(j)]['dl']),6) for j in [1,2,3]))
if __name__=='__main__':
    check()
    verify('diagnostic/phase_a.sha256');verify('diagnostic/phase_b.sha256')
    a();b()
