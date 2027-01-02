"""CPU-only regression guards for autocast recycling and process-local cleanup."""
import ast
import ctypes
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from audit_common import ROOT, key, lock_cpu, need, reject
from audit_baseline import host_delta, entries


def source():
    h=(ROOT/"host.py").read_bytes()
    old=entries()["host.py"]
    host_delta(h,old)
    token=b",cache_enabled=False"
    for bad in (h.replace(token,b""),h.replace(token,b",cache_enabled=True"),
                h+b"\n",h.replace(token,b"")+b"# "+token+b"\n"):
        reject(lambda:host_delta(bad,old),"host changes outside precise delta")
    p=ROOT/"launch_v4.sh"
    subprocess.run(["bash","-n",str(p)],check=True)
    lines=p.read_text().splitlines()
    k=[i for i,s in enumerate(lines) if "NUMPY_MADVISE_HUGEPAGE" in s]
    need(len(k)==1 and lines[k[0]]=="export NUMPY_MADVISE_HUGEPAGE=0" and
         k[0]<min(i for i,s in enumerate(lines) if '"$PY"' in s),"launcher THP export")
    tree=ast.parse((ROOT/"train_ddp.py").read_bytes())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main")
    def has(body,name):
        return any(isinstance(n,ast.Call) and ast.unparse(n.func)==name for v in body for n in ast.walk(v))
    need(any(isinstance(n,ast.Try) and has(n.body,"samples") and has(n.finalbody,"batches.close")
             for n in ast.walk(main)),"prefetch must close in training finally")
    return dict(host_negatives=4,launch_before_python=True,training_finally=True)


def bf16():
    import torch
    import host
    from protenix.model import protenix
    real=torch.autocast
    def probe(inject):
        calls=[]
        def hook(device,**kwargs):
            need(device=="cpu" and kwargs==dict(dtype=torch.bfloat16,enabled=False,cache_enabled=False),
                 "actual trunk flags")
            calls.append(1)
            # The CPU production flag disables autocast. Exercise the exact context in BF16 on CPU.
            kwargs["enabled"]=True
            if inject:
                kwargs.pop("cache_enabled")
            return real("cpu",**kwargs)
        lin=torch.nn.Linear(4,3)
        with torch.no_grad():
            lin.weight.copy_(torch.arange(1.,13.).reshape(3,4))
            lin.bias.fill_(1.)
        x=torch.arange(1.,9.).reshape(2,4).requires_grad_()
        def cycle(ifd,N_cycle,**kw):
            need(N_cycle==2 and torch.is_autocast_enabled("cpu") and
                 torch.is_autocast_cache_enabled()==inject,"wrong BF16 mode")
            vals=[]
            for n in range(N_cycle):
                with torch.set_grad_enabled(n==1):
                    vals.append(lin(x))
                    ifd["_v4_depths"].append(1)
            need(not vals[0].requires_grad and vals[1].requires_grad and
                 vals[1].dtype==torch.bfloat16 and torch.equal(*vals),"BF16 forward")
            return x,vals[0],vals[1]
        fake=SimpleNamespace(relative_position_encoding=SimpleNamespace(generate_relp=lambda q:q),
                             get_pairformer_output=cycle)
        with patch.object(protenix,"update_input_feature_dict",lambda d:d),patch.object(torch,"autocast",hook):
            y=host.trunk(fake,{"ref_pos":x},2)[-1]
        y.sum().backward()
        need(calls==[1] and torch.equal(x.grad,lin.weight.detach().sum(0).expand_as(x)),"input derivative")
        if inject:
            need(lin.weight.grad is None and lin.bias.grad is None,"missing cache regression signal")
        else:
            need(torch.equal(lin.weight.grad,x.detach().sum(0).expand_as(lin.weight)) and
                 torch.equal(lin.bias.grad,torch.full_like(lin.bias,2.)),"wrong restored gradient")
        return y.detach()
    with torch.random.fork_rng(devices=[]):
        bad=probe(True)
        good=probe(False)
    need(torch.equal(good,bad),"forward changed")
    return dict(device="cpu",cycles=2,forward=key(good.tolist()),input_grad_both=True,
                cached_trainable_grads=0,uncached_exact_grads=2)


def thp():
    need(sys.platform.startswith("linux"),"expected Linux")
    return ctypes.CDLL(None,use_errno=True).prctl(42,0,0,0,0)


def await_file(p):
    end=time.monotonic()+120
    while not p.is_file():
        need(time.monotonic()<end,"worker synchronization timeout")
        time.sleep(.01)


def work(item,base):
    import torch
    idx=item["slot_idx"]
    path=Path(base)
    need(thp()==1 and os.environ.get("NUMPY_MADVISE_HUGEPAGE")=="0" and
         not torch.cuda.is_initialized() and os.environ.get("CUDA_VISIBLE_DEVICES")=="","spawn THP or GPU")
    (path/f"worker{idx}").write_text(str(os.getpid()))
    if not idx:
        await_file(path/"worker1")
        if item["scenario"]=="error":
            raise TypeError("injected by audit_guard365")
    elif item["scenario"]!="drain":
        time.sleep(40)
    buf=io.BytesIO()
    torch.save(dict(meta=dict(slot_idx=idx)),buf)
    return buf.getvalue()


def pool(scenario):
    import prefetch_v4 as pf
    created=[]
    original=pf.ProcessPoolExecutor
    def watch(**k):
        need(k["mp_context"].get_start_method()=="spawn" and k["initializer"] is pf.pool_start,
             "production initializer")
        instance=original(**k)
        raw=instance.shutdown
        def teardown(*a,**kw):
            created.append((tuple(instance._processes.values()),instance._executor_manager_thread,
                            kw,time.monotonic()))
            return raw(*a,**kw)
        instance.shutdown=teardown
        return instance
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as folder:
        path=Path(folder)
        jobs=[dict(slot_idx=i,scenario=scenario) for i in range(3)]
        with patch.object(pf,"ProcessPoolExecutor",watch),patch.object(pf,"_packed",work):
            g=pf.samples(jobs,[path]*3,path,workers=2)
            try:
                if scenario=="error":
                    try:
                        next(g)
                    except TypeError as exc:
                        need(str(exc)=="injected by audit_guard365","wrong exception")
                    else:
                        raise ValueError("worker exception was hidden")
                elif scenario=="close":
                    need(next(g)[0]==jobs[0],"order")
                    await_file(path/"worker2")
                else:
                    need([q for q,_ in g]==jobs,"drain order")
            finally:
                g.close()
        need(len(created)==1,"expected one shutdown")
        workers,manager,kw,start=created[0]
        dt=time.monotonic()-start
        print("pool",scenario,"mode",sys.flags.optimize,"seconds",round(dt,4),flush=True)
        expect=dict(wait=True) if scenario=="drain" else dict(wait=False,cancel_futures=True)
        need(len(workers)==2 and kw==expect and dt<5 and not manager.is_alive(),"teardown failed")
        seen={int(p.read_text()) for p in path.glob("worker[012]")}
        pids={w.pid for w in workers}
        need(seen==pids,"unfinished task coverage")
        for child in workers:
            need(not child.is_alive() and child.exitcode is not None,"prefetch process still running")
            try:
                os.waitpid(child.pid,os.WNOHANG)
            except ChildProcessError:
                continue
            raise ValueError("prefetch worker not reaped")
        return dict(spawned=2,thp=1,reaped=2,manager_stopped=True,under_5s=True,
                    blocked={"drain":0,"close":2,"error":1}[scenario])


def exercise():
    import contracts
    import torch
    lock_cpu()
    contracts.setup()
    need(thp()==1 and os.environ["NUMPY_MADVISE_HUGEPAGE"]=="0","parent THP")
    receipt=dict(source=source(),bf16=bf16(),parent_thp=thp(),
                 prefetch={name:pool(name) for name in ("close","error","drain")})
    need(not torch.cuda.is_initialized(),"GPU access")
    return receipt


if __name__=="__main__":
    lock_cpu()
    sys.path.insert(0,str(ROOT))
    import contracts
    contracts.setup()
    import torch
    torch.set_num_threads(1)
    print(exercise())

