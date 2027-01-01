"""Reference coverage and exact FoldBench input ordering for fresh evaluation. No crop or completion."""
from fold import *
import re
SELECT=['8UPT','9G7C','8FB3','8THQ','7YEY','8EY7','8H1B','8WZC','7WKP']
def identity(a,b):
    align=Align.PairwiseAligner(mode='global',match_score=1,mismatch_score=-1,open_gap_score=-3,extend_gap_score=-.5)
    x=align.align(a,b)[0];return x.counts().identities/max(len(a),len(b))
def audit():
    catalog=load(D/'fb_detail.json')
    assert len(catalog)==85 and len({r['tag'] for r in catalog})==85
    table0={r['pdb']:r for r in catalog if r['pdb'] in SELECT}
    assert len(table0)==len(SELECT)
    source=load(U/'b06_p0_and_kernel_audit/ccd.json')['atoms']
    accept=[];pairs=[];why=[]
    for k in SELECT:
        r=table0[k];b,day,h=public(k);assert h==r['source_sha'] and day==r['ordinal1']
        assert r['status']=='review' and not (r['mods'] or r['errors'] or r['badlinks'] or r['closed'] or r['same_pdb'] or r['same_rna'] or r['common20'])
        assert r['rna_anchor_rank']==3 and r['total']<=350 and set(r['rna'])<=OKRNA
        pos=r['chain_types'];c=r['chains'];rna=c[pos.index('rna')];prot=c[pos.index('protein')] if 'protein' in pos else ''
        group='RNP' if prot else 'RNA'
        protein=r['protein'];s=r['rna']
        if prot:
            assert r['protein_anchor_rank']==3 and r['ca']>0 and r['RP_res']>=10 and min(r['RP5'],r['verified_atoms'])>0
            assert r['mismatch']==r['omitted']==r['max_A']==0
            f=check(RNP/(r['tag']+'.cif'),r['ref_sha']);local=r['local_chains']
            z=gemmi.cif.read_file(str(f)).sole_block()
        else:f=MM/(k+'.cif');local={'rna':rna};z=b
        d,_=coords(z,list(local.values()));v=d[local['rna']]
        for t,src in [('rna',s),('protein',protein)]:
            if not src:continue
            for (i,a),(point,name) in d[local[t]].items():
                assert 1<=i<=len(src) and src[i-1]==(name if t=='rna' else seq1(name))
        miss=[];observed=[]
        for i,name in enumerate(s,1):
            want={t for edge in source[name] for t in edge}-{'OP3'}
            if i==1:want-={'P','OP1','OP2'}
            present={a for (j,a) in v if i==j}
            if not present:continue
            if (i,"C1'") in v:observed.append(i)
            if want-present:miss.append([i,sorted(want-present)])
        assert observed and len(observed)==r['c1'] and not set(range(min(observed),max(observed)+1))-set(observed)
        status={'7WKP':'incomplete_RNA_reference','8FB3':'W0_family_related'}.get(k,'primary')
        if k!='7WKP':assert r['c1']==len(s)
        # Require a complete biological sequence even where coordinates are absent. No inferred truth.
        assert 'X' not in protein
        order=','.join(pos)
        accept.append(dict(id=k,tag=r['tag'],foldbench_index=r['index'],panel=group,stratum=status,family=r['family'],ordinal1=day,
              assembly=1,source_rna=rna,source_protein=prot,order=order,seq=s,protein=protein,n_rna=len(s),n_protein=len(protein),n_total=r['total'],
              reference=str(f.relative_to(BASE)),ref_rna=local['rna'],ref_protein=local.get('protein',''),ref_sha=sha(f),source_sha=h,
              n_c1=r['c1'],n_ca=r['ca'],rna_observed=observed,rna_partial_atoms=miss,missing_C1=r['missing']['rna'],missing_CA=r['missing'].get('protein',[]),
              inter_residue_contacts_5A=r.get('RP_res'),n_extra_polymer=len(r['extra_chains']),alt_sites=r['alt_sites']))
        print(k,group,status,len(s),len(protein),r['c1'],r['ca'],len(miss),r.get('RP_res'))
    def words(s):return {s[i:i+20] for i in range(len(s)-19)}
    for p,q in itertools.combinations(accept,2):
        assert p['family']!=q['family'] and p['seq']!=q['seq'] and not words(p['seq'])&words(q['seq'])
        pid=None
        if p['protein'] and q['protein']:
            pid=identity(p['protein'],q['protein']);assert pid<.4
        pairs.append(dict(a=p['id'],b=q['id'],global_protein=pid,global_RNA=identity(p['seq'],q['seq'])))
    print('largest protein match',max(x['global_protein'] or 0 for x in pairs))
    for q in catalog:
        k=q['pdb'];reasons=[]
        if k in SELECT:reasons=[next(x['stratum'] for x in accept if x['id']==k)]
        else:
            if q['status']!='review':reasons.append(q['status'])
            for key in ('mods','same_pdb','common20','closed','badlinks','errors'):
                if q.get(key):reasons.append(key)
            if q.get('c1',q['n_rna'])<q['n_rna']:reasons.append('incomplete_RNA')
            if q['family'] in {x['family'] for x in accept}:reasons.append('duplicate_family')
            if not reasons:reasons=['outside_selection']
        why.append({t:q[t] for t in ['tag','index','kind','pdb','ordinal1','source_sha','total','n_rna','n_protein','family']}|dict(selected=k in SELECT,reasons=reasons))
    for z in accept:
        assert re.fullmatch('[ACGU]+',z['seq']) and re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]*',z['protein'])
    table(D/'foldbench_w2_manifest.tsv',accept);table(D/'fb_pairs.tsv',pairs);table(D/'fb_disposition.tsv',why)
    # Prediction launch input isolated from the reference registry.
    predict=[]
    for r in accept:
        chains=[]
        for part in r['order'].split(','):
            if part=='rna':chains.append({'rnaSequence':{'sequence':r['seq'],'count':1}})
            else:chains.append({'proteinChain':{'sequence':r['protein'],'count':1}})
        predict.append(dict(name='fb'+str(len(predict)+1).zfill(2),sequences=chains))
    put(D/'foldbench_inputs.json',predict)
if __name__=='__main__':audit()
