"""Track both local folds through validation. Publish only on a verified pair."""
import datetime,fcntl,json,math,os,statistics,subprocess,sys,time,traceback
from collections import deque
from pathlib import Path
from finish import R,H,P,grid,read,write,validate_contract,validate_update,file_sha
C=R.parent
B=H/'bus/nodeC_stage0_channel'
def stamp(t=None):
    return datetime.datetime.fromtimestamp(time.time() if t is None else t,datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
def check_sums(d,listing):
    subprocess.run(['sha256sum','--quiet','--strict','-c',str(listing)],cwd=d,check=True)
def record(name,x):
    write(R/name,json.dumps(x,allow_nan=False,indent=2,ensure_ascii=False)+'\n')
def log(text):
    print(stamp(),text,flush=True)

class Fold:
    def __init__(self,f):
        self.f=f
        self.name='fold'+str(f)
        self.d=R/self.name
        self.pid=int((R/(self.name+'.pid')).read_text())
        self.exit=R/(self.name+'.exit')
        self.contract=read(self.d/'contract.json')
        validate_contract(f,self.contract)
        assert read(self.d/'thermo_fit.json')==self.contract['fit']
        with open(self.contract['manifest_path']) as m:
            self.ids={r['id']:r['source'] for r in map(json.loads,m)}
        assert len(self.ids)==self.contract['n_rows']
        self.updates=self.d/'updates.jsonl'
        self.last=time.monotonic()
        self.secs=0
        self.offset=self.step=self.peak=self.longest=self.max_grad=0
        self.loss=deque(maxlen=200)
        self.grad=deque(maxlen=100)
        self.verified={}
        self.finished=None
        self.rc=None
        self.previous=-1
    def poll(self):
        with self.updates.open('rb') as data:
            assert os.fstat(data.fileno()).st_size>=self.offset, 'updates truncated'
            data.seek(self.offset)
            while True:
                line=data.readline()
                if not line.endswith(b'\n'): break
                row=json.loads(line)
                validate_update(row,self.step+1)
                self.step+=1
                k=self.step
                assert k<=14000
                target=3.e-4*k/500 if k<=500 else 1.e-5+2.9e-4*(1+math.cos(math.pi*(k-500)/13500))/2
                assert math.isclose(row['lr'],target,rel_tol=1.e-10,abs_tol=1.e-12)
                self.offset=data.tell()
                self.last=time.monotonic()
                self.secs+=row['seconds']
                self.grad.append(row['grad_norm'])
                self.max_grad=max(self.max_grad,row['grad_norm'])
                self.peak=max(self.peak,row['peak_gib'])
                for slot in row['slots']:
                    assert self.ids[slot['id']]==slot['source']
                    self.loss.append(slot['loss'])
                    self.longest=max(self.longest,slot['L'])
        if self.exit.is_file() and self.exit.stat().st_size:
            self.rc=int(self.exit.read_text())
            if self.rc: raise RuntimeError(f'{self.name} trainer rc={self.rc}')
        elif not Path(f'/proc/{self.pid}').exists() and time.monotonic()-self.last>40:
            raise RuntimeError(f'{self.name} trainer disappeared')
        for n in grid:
            p=self.d/f'step{n}.pt'
            if n not in self.verified and p.is_file():
                if not p.stat().st_size: raise RuntimeError(f'{p} empty')
                self.verified[n]=file_sha(p)
                log(f'{self.name} {p.name} sha256={self.verified[n]}')
            if self.step>n+4 and n not in self.verified: raise RuntimeError(f'{self.name} missing step{n}.pt')
        if not self.finished and self.rc==0 and (self.d/'SHA256SUMS').is_file():
            self.final()
        if not self.finished and time.monotonic()-self.last>360:
            raise RuntimeError(f'{self.name} no new update or pending final audit >6 minutes at step {self.step}')
        avg=self.secs/max(1,self.step)
        result=dict(fold=self.f,device=self.f-1,trainer_pid=self.pid,exit_code=self.rc,step=self.step,steps=14000,
              percent=round(self.step/140,2),mean_seconds=round(avg,5),eta_utc=stamp(time.time()+avg*(14000-self.step)) if self.step and self.step<14000 else None,
              peak_gib=self.peak,longest=self.longest,max_grad=self.max_grad,
              last100_mean_slot_loss=round(statistics.mean(self.loss),6) if self.loss else None,
              last100_median_grad=round(statistics.median(self.grad),6) if self.grad else None,
              checkpoint_sha256=self.verified,passed=bool(self.finished))
        if self.step//500!=self.previous:
            log(json.dumps(result,allow_nan=False))
            self.previous=self.step//500
        return result
    def final(self):
        check_sums(self.d,self.d/'SHA256SUMS')
        assert self.step==14000 and self.offset==self.updates.stat().st_size
        assert self.peak<=70 and self.max_grad>0 and self.longest<=1024
        audit=read(self.d/'final_audit.json')
        assert audit['fold']==self.f and audit['status']=='PASS' and audit['updates']==14000 and audit['slots']==28000
        assert audit['checked_inputs']==file_sha(R/'inputs.sha256')
        assert sorted(self.verified)==grid and {v['step']:v['sha256'] for v in audit['checkpoints']}==self.verified
        t=read(self.d/'summary.json')['nomsa_telemetry']
        assert t==audit['nomsa'] and t['clean_files_opened']>0
        assert [t[k] for k in ('msa_files_opened','msa_arrays_loaded','msa_nonzero_mask_count','msa_nonzero_value_count')]==[0]*4
        self.finished=audit
        log(f'{self.name} verified')

def main():
    assert __debug__
    check_sums(R,R/'inputs.sha256')
    folds=[Fold(1),Fold(2)]
    assert folds[0].pid!=folds[1].pid
    while True:
        stats=[f.poll() for f in folds]
        done=all(f.finished for f in folds)
        record('progress.json',dict(utc=stamp(),state='VERIFIED' if done else 'RUNNING',folds=stats))
        if done: break
        time.sleep(20)
    check_sums(R,R/'inputs.sha256')
    if '--handoff' in sys.argv:
        subprocess.run([sys.executable,'-B',str(R/'handoff.py'),'--deliver'],cwd=C,check=True)
        log('§7 handed off')
if __name__=='__main__':
    with (R/'supervise.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(R/'supervise.pid',str(os.getpid())+'\n')
        try:
            main()
        except BaseException:
            record('alert.json',dict(utc=stamp(),trace=traceback.format_exc()))
            raise
