"""Optional CPU-only helper proposed for use AFTER the RFM lock. Never import into a GPU or RFM process."""
import argparse,csv,hashlib,json,os
from pathlib import Path
from wrong_set import checked_set
t=Path(__file__).resolve().parents[2]
p=t/'audits/b03_panel_audit'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def tab(name):
    f=p/name;h=sha(f)
    assert set((h+'  ./'+name,h+'  '+name))&set((p/'SHA256SUMS').read_text().splitlines())
    with f.open() as r:return {x['id']:x for x in csv.DictReader(r,delimiter='\t')}
def main():
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    a=argparse.ArgumentParser()
    a.add_argument('--rfm-lock',type=Path,required=True,help='existing RFM selection SHA256SUMS file')
    a.add_argument('--out',type=Path,required=True,help='new directory strictly inside team/work or team/exp')
    x=a.parse_args();f=x.rfm_lock.resolve(strict=True);d=x.out.resolve()
    assert any(z in d.parents for z in (t/'work',t/'exp')) and not d.exists()
    assert t in f.parents and f.is_file() and f.stat().st_size>0
    # Caller has verified the RFM selection. Only hash its manifest for order/provenance.
    src=sha(f)
    rows=tab('Post21.tsv');ext=tab('extended_reference.tsv');seqs=tab('runlist_Post21.tsv')
    assert rows.keys()==seqs.keys() and len(rows)==12 and len(ext)==4
    def flat(k,rings):
        v=sorted(i for q in rings for i in q)
        checked_set(seqs[k]['sequence'],v)
        return v
    a1={};m={}
    for k,r in rows.items():
        assert '2021-09-30'<r['ordinal1']<='2025-06-30'
        v=json.loads(ext[k]['Q'] if k in ext else r['rings0'])
        a1[k]=flat(k,v);m[k]=len(v)
    assert sum(m.values())==34 and sum(i==2 for i in m.values())==2
    s8={'7Q48':flat('7Q48',json.loads(rows['7Q48']['rings0']))}
    assert len(s8['7Q48'])==8 and set(s8['7Q48'])<set(a1['7Q48'])
    d.mkdir()
    files=[]
    for name,obj in [('A1_ext.json',a1),('m.json',m),('A1_7Q48_8.json',s8)]:
        s=d/name
        with s.open('x') as stream:stream.write(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
        files.append(s)
    with (d/'rfm_parent.sha256').open('x') as stream:stream.write(src+'  '+str(f.relative_to(t))+'\n')
    files.append(d/'rfm_parent.sha256')
    with (d/'SHA256SUMS').open('x') as stream:
        for s in files:stream.write(sha(s)+'  '+s.name+'\n')
    print('simulated membership only',sha(d/'SHA256SUMS'))
if __name__=='__main__':main()
