"""Cold-process timings. Use precisely the same 30 RNP input bytes as the classical baseline."""
import csv,hashlib,json,os,sys,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from pathlib import Path as P
D=P(__file__).resolve().parent
T=D.parents[1]
def read(p):return list(csv.DictReader(open(p),delimiter='\t'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
os.environ.update(PYTHONPATH=str(D/'runtime'/'installed_repeat')+':'+str(T/'audits/lig_w0_triage/runtime/pb'))
assert (D/'runtime/installed_repeat/hpolish_rna/__init__.py').is_file()
def job(z):
    r,m=z
    assert not any((T/a).exists() for a in ('STOP','PAUSE'))
    assert sha(T/r['raw'])==r['sha256']
    sub=P(m)/r['base']/r['target']/r['seed']
    work=D/'cold'/sub;work.mkdir(exist_ok=False,parents=True)
    cif=work/'output.cif';rec=work/'report.json'
    start=time.perf_counter()
    q=subprocess.run([sys.executable,'-B','-m','hpolish_rna','polish','--mode',m,'--in',str(T/r['raw']),'--out',str(cif),'--audit-json',str(rec),'--pb','on','--probe','off'],capture_output=True,cwd=work)
    wall=time.perf_counter()-start
    assert q.returncode in [0,1],q.stderr
    assert sha(cif)==sha(D/'poses'/sub/'polished.cif') and sha(rec)==sha(D/'poses'/sub/'receipt.json')
    assert q.stdout==rec.read_bytes()
    return dict(mode=m,base=r['base'],target=r['target'],seed=r['seed'],status=json.loads(rec.read_text())['status'],seconds=wall,sha256=sha(cif))
if __name__=='__main__':
    rs=[r for r in read('manifest.tsv') if r['panel']=='rnp']
    modes=['v42_allh','v42_rnp']
    assert len(rs)==30
    tasks=[(r,m) for i,r in enumerate(rs) for m in (modes if i%2==0 else modes[::-1])]
    rows=[]
    with ThreadPoolExecutor(max_workers=6) as ex:
        for row in ex.map(job,tasks):
            rows.append(row)
            if len(rows)%10==0:print(len(rows),time.ctime())
    with open('cold.tsv','x') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
    for m in modes:
        vals=[r['seconds'] for r in rows if r['mode']==m]
        print(m,len(vals),median(vals),min(vals),max(vals))
