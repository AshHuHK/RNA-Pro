"""Serialize the shared single-ligand measurement cache during parallel grading."""
from score59 import *
import fcntl
previous=ev.metrics
def guarded(job):
    p,h,k=job
    with (D/'runtime'/(h+'.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        return previous(job)
ev.metrics=guarded
if __name__=='__main__':run('final')
