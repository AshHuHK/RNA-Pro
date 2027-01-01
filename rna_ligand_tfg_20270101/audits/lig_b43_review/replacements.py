from crystal import *
if __name__=='__main__':
    d=[];z=[]
    for r in csv.DictReader((A/'draft.tsv').open(),delimiter='\t'):
        if r['panel']=='D1' and r['pdb'] in ('8D28','8KHH'):
            a,b=go(r,'C');d.append(a);z.extend(b);print(a)
        elif r['panel']=='D1' and r['tier']=='single':
            a,b=go(r)
            old=next(q for q in csv.DictReader((D/'crystal.tsv').open(),delimiter='\t') if q['pdb']==r['pdb'])
            assert {k:str(v) for k,v in a.items()}==old
    out('backfill.tsv',d);out('backfill_contacts.tsv',z)
