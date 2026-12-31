"""Synchronized CUDA stream elapsed and total wall time. No GPU calls on CPU controls."""
from contract import *
import time, contextlib

class Timer:
    def __init__(self,torch,dev,action):
        self.dev=dev
        self.cu=torch.cuda if dev.type=='cuda' else None
        self.started=time.monotonic()
        self.action=action
        self.items=[]
        if self.cu:
            check('H800' in self.cu.get_device_name(dev),'H800 required')
            self.cu.reset_peak_memory_stats(dev)
    @contextlib.contextmanager
    def record(self,name,target='',steps=0,n=0):
        if self.cu:
            a=self.cu.Event(enable_timing=True)
            b=self.cu.Event(enable_timing=True)
            self.cu.synchronize(self.dev)
            a.record()
        before=time.monotonic()
        yield
        if self.cu:
            b.record();b.synchronize()
        self.items.append(dict(label=name,target=target,steps=steps,draws=n,
               wall_seconds=time.monotonic()-before,cuda_event_seconds=a.elapsed_time(b)/1000 if self.cu else None))
    def save(self,folder):
        if self.cu:self.cu.synchronize(self.dev)
        emit(folder/'timing.json',dict(action=self.action,wall_seconds=time.monotonic()-self.started,
            clock='CUDA events include idle intervals on the stream. Wall time includes serialization and CPU work.',
            gpu=self.cu.get_device_name(self.dev) if self.cu else None,
            max_allocated=self.cu.max_memory_allocated(self.dev) if self.cu else None,
            max_reserved=self.cu.max_memory_reserved(self.dev) if self.cu else None,events=self.items))
