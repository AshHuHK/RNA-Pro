"""Tied-score AP, micro-F1, and thresholds strictly selected within the 31 allowed development structures."""
import numpy as np
from network import LW,REV
def curve(s,y):
    s=s.ravel();y=y.ravel().astype(np.int32)
    assert len(s)==len(y)>0 and np.isfinite(s).all() and y.max()<=1
    order=np.argsort(-s,kind='stable');scores=s[order];ranked=y[order]
    end=np.r_[np.flatnonzero(scores[1:]!=scores[:-1]),len(s)-1]
    hits=ranked.cumsum()[end];total=int(hits[-1]);n=end+1
    ap=float(np.sum(np.diff(np.r_[0,hits])*(hits/n))/max(1,total))
    f=2*hits/(n+total);i=int(f.argmax())
    return dict(ap=ap,f1=float(f[i]),thr=float(scores[end[i]]),tp=int(hits[i]),n_pred=int(n[i]),n_true=total,n_total=len(s))
def assess(s,y):
    assert s.shape==y.shape and s.shape[1]==18
    c=curve(s[:,0],y[:,0]);nc=curve(s[:,1:],y[:,1:])
    any_nc=curve(s[:,1:].max(1),y[:,1:].max(1))
    return dict(cww=c,nc17=nc,nc_any=any_nc,selection=.5*c['f1']+.25*nc['ap']+.25*nc['f1'])
def extra(s,y):
    cols={k:curve(s[:,j],y[:,j]) for j,k in enumerate(LW)}
    nonempty=[cols[k]['ap'] for k in LW[1:] if cols[k]['n_true']]
    return dict(lw=cols,nc17_macro_ap=float(np.mean(nonempty)),supported=len(nonempty))
def validate():
    s=np.array([.8,.8,.1,.5,.5]);y=np.array([1,0,1,1,0])
    q=curve(s,y);assert q['n_true']==3 and abs(q['ap']-(.5+.5+.6)/3)<1.e-7 and q['f1']==.75
if __name__=='__main__':validate()
