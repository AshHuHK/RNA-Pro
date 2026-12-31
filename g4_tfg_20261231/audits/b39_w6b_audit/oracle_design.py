"""Wave 6B. Export graph indices only, exclusively to the Oracle process."""
from common39 import *
check_process()
assert (E/'src/SHA256SUMS').exists() and not (E/'graphs.json').exists()
assert sha(B3/'oracle_decoys.json')=='287cf7479d165d20858a62f4f53b17c6983f1475dd51f8448be0fbb02c3eda20'
arch=load(B3/'oracle_decoys.json')
graphs={k:decoys(k) for k in TWO}
for k,z in graphs.items():
    assert arch[k]['Q']==z['Q'] and arch[k]['Jrev']==z['Jrev'] and all(seq(k)[i]=='G' for i in sum(z['Q'],[]))
    print(k,'swap',z['Q'][0][0],z['Q'][1][1])
with (E/'graphs.json').open('x') as f:f.write(dumps(graphs)+'\n')
