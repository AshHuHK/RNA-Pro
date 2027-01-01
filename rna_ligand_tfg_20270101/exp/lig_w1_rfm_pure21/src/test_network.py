from network import *
assert os.environ['CUDA_VISIBLE_DEVICES']==''
torch.manual_seed(119)
rows=[('GCUUUCGCGCGACGAUA',),('CGGCAUC','GAUGCCGU')]
samples=[]
for seqs in rows:
    n=sum(map(len,seqs))
    sample,_=fields(dict(seq=seqs,id='synthetic',sha_cif='none'),torch.zeros(n,n),
                 dict(valid=list(range(n)),joint=[(0,n-1,'cWW')],rna=[(0,n-1,'cWW'),(1,n-3,'cWH')],fr=[(0,n-1,'cWW')],id='synthetic',sha='none'))
    samples.append(sample)
net=Pure().eval()
k=sum(p.numel() for p in net.parameters());print('params',k)
q=batch(samples,'cpu');a=net(q,False)
loss=objective(a,q);print('loss',float(loss.detach()))
assert torch.isfinite(loss)
loss.backward()
assert net.net.nt_embed.weight.grad.norm()>0 and net.oriented[-1].weight.grad.norm()>0
P=probabilities(a,q).detach()
assert torch.equal(P,P.transpose(1,2)[...,REV])
assert not P[~q['mask']].any()
q['p'].fill_(1)
assert torch.equal(P,probabilities(net(q,False),q).detach())
assert not torch.equal(P,probabilities(net(q,True),q).detach())
assert not torch.cuda.is_initialized()
print('noBPP input ignored, BPP active, orientation and mask OK')
