"""Describe paired within-tape loss sensitivity. Never use training losses for production selection."""
from collections import Counter, defaultdict
from statistics import fmean
from reader15b import *

def sensitivity(paired,dominant):
    values=defaultdict(list)
    for x in paired:
        if x['active']:
            values[x['root']].append(x['loss'])
    require(values,'no active assemblies')
    def group(rows):
        if not rows:
            return None
        means={a:fmean(x[a] for x in rows) for a in ARMS}
        return dict(**means,true_minus_zero=means['true_geom']-means['zero_geom'],
                    true_minus_off=means['true_geom']-means['off'],zero_minus_off=means['zero_geom']-means['off'])
    roots={k:group(v) for k,v in values.items()}
    natural=group([x for r in values.values() for x in r])
    balanced=group(list(roots.values()))
    excluded={k:group([x for g,rows in values.items() if g!=k for x in rows])
              for k in sorted(set(roots)|{'4e8k','1a34'}|set(dominant))}
    flips=[]
    for k,metrics in [('root_equal',balanced),*excluded.items()]:
        if not metrics:
            continue
        for metric in ('true_minus_zero','true_minus_off','zero_minus_off'):
            if natural[metric]*metrics[metric]<0:
                flips.append([k,metric])
    return dict(scope='Active training examples, matched inputs. No generalization or causal claims.',
                natural=natural,root_equal=balanced,roots=roots,without_each_root=excluded,
                actual_max_gradient_roots=sorted(set(dominant)),flips=flips,decision='HOLD_CLOSED_PARENT')

def paired_summary(receipts):
    out=[]
    for x in sorted(receipts,key=lambda r:r['slot']):
        results=x['arms']
        require(set(results)==set(ARMS),'missing arm')
        for k in ('slot_idx','slot_sha256','input_sha256','msa_rows','n_cycle','L','n_atoms','prior','rfm_used','rnet2_used'):
            require(len({r[k] for r in results.values()})==1,('trajectory disagreement',x['slot'],k))
        losses={a:v['loss'] for a,v in results.items()}
        if not x['active'] or x['slot']<8:
            require(len(set(losses.values()))==1,('bypass/zero-start disagreement',x['slot'],losses))
        require(x['cpu']['input_sha']==results['off']['input_sha256'] and x['cpu']['sha']==results['off']['slot_sha256'],'input receipt')
        out.append(dict(slot=x['slot'],pdb=x['cpu']['pdb'],root=x['root'],active=x['active'],loss=losses,
                        status=x['cpu']['status'],input_sha=x['cpu']['input_sha']))
    require([x['slot'] for x in out]==list(range(len(out))),'receipt order or duplication')
    return out
