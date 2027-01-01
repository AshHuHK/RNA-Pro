"""Bounded independent cold CLI executions. Each input retains its denominator."""
from pathlib import Path
import argparse,csv,os,time,hashlib,json,io,signal,sys,subprocess,fcntl

D=Path(__file__).resolve().parent
TEAM=D.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
    if any((TEAM/name).exists() for name in ('PAUSE','STOP')):
        raise InterruptedError
def write(p,b):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_bytes(b)
    os.replace(tmp,p)
def put(p,d):write(p,(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())
def table(p,rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    write(p,f.getvalue().encode())
def finalize(out,key,row,wall,rc):
    receipt=out/'receipt.json';result=out/'out.cif'
    if not receipt.exists():
        put(receipt,dict(status='crash',stage='worker_exit',exitcode=rc,elapsed_s=wall,
                          input_sha=row['input_sha'],method_sha=sha(D/'minimize.py')))
    data=json.loads(receipt.read_text())
    assert data['input_sha']==row['input_sha']==sha(D/row['input'])
    assert data['method_sha']==sha(D/'minimize.py')
    assert data['status'] in ('crash','param_fail','success')
    ok=data['status']=='success'
    if ok:
        assert rc==0 and result.exists() and sha(result)==data['output_sha']
        assert data['platform']=='CPU' and data['context_properties']=={'Threads':'1','DeterministicForces':'true'}
    item=dict(**row,status=data['status'],elapsed_s=wall,
              output=result.relative_to(D).as_posix() if ok else '',output_sha=sha(result) if ok else '',
              receipt=receipt.relative_to(D).as_posix(),receipt_sha=sha(receipt),
              process_s=data['elapsed_s'],minimize_s=data.get('minimize_s',''),exitcode=rc,
              stage=data['stage'],error_type=data.get('error_type',''))
    put(out/'entry.json',item)
    return item
def execute(jobs,repeat):
    where=D/('repeat' if repeat else 'results')
    name='repeat' if repeat else 'manifest'
    rows=list(csv.DictReader((D/'inputs.tsv').open(),delimiter='\t'))
    assert len(rows)==len({r['case_id'] for r in rows})==65
    wait=[]; done={}; running={}
    for row in rows:
        key=row['case_id'];out=where/key
        assert sha(D/row['input'])==row['input_sha']
        record=out/'entry.json'
        if record.exists():
            item=json.loads(record.read_text())
            assert all(item[k]==v for k,v in row.items())
            assert sha(D/item['receipt'])==item['receipt_sha']
            assert json.loads((D/item['receipt']).read_text())['method_sha']==sha(D/'minimize.py')
            if item['status']=='success':assert sha(D/item['output'])==item['output_sha']
            done[key]=item
        else:
            wait.append(row)
    wait.sort(key=lambda row:(row['panel']=='w0',(D/row['input']).stat().st_size))
    def completed():return [done[r['case_id']] for r in rows if r['case_id'] in done]
    try:
        while wait or running:
            guard()
            for key,(p,row,t,log) in list(running.items()):
                rc=p.poll()
                if rc is not None:
                    wall=time.perf_counter()-t
                    guard()
                    log.close()
                    done[key]=finalize(where/key,key,row,wall,rc)
                    table(D/(name+'.partial.tsv'),completed())
                    del running[key]
                    print(len(done),key,done[key]['status'],f'{wall:.3f}',flush=True)
            while wait and len(running)<jobs:
                row=wait.pop();key=row['case_id']
                out=where/key
                out.mkdir(exist_ok=True,parents=True)
                for f in ('receipt.json','out.cif'):
                    (out/f).unlink(missing_ok=True)
                log=(out/'worker.log').open('wb')
                cmd=['bash',str(D/'openmm_cpu.sh'),str(D/row['input']),str(out/'out.cif'),str(out/'receipt.json')]
                t=time.perf_counter()
                p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                running[key]=(p,row,t,log)
            time.sleep(.04)
    finally:
        for p,_,_,log in running.values():
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
            p.wait();log.close()
    assert len(done)==65
    guard()
    table(D/(name+'.tsv'),completed())
if __name__=='__main__':
    guard()
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,choices=range(1,7),default=6)
    ap.add_argument('--repeat',action='store_true')
    args=ap.parse_args()
    with (D/'runtime/batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.jobs,args.repeat)
