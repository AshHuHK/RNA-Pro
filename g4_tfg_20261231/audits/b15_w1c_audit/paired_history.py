"""Diagnostic of the identical 49 active steps before restart in three independent arms per seed."""
from common15 import *
def main():
    rows=[]
    for k,s in extras():
        for p in ('',)+js:
            q='decoys' if p else 'restart'
            left=folder((q,k,s,'K2',p+S));right=folder((q,k,s,'K2',p+SR))
            for d in (left,right):checked(d)
            a,b=[load(d/'step_stats.json') for d in (left,right)]
            u,v=[load(d/'forces.json') for d in (left,right)]
            for row in u+v:row.pop('force_s',None)
            assert len(u)==len(a)==66 and len(v)==len(b)==83
            assert a[:49]==b[:49] and u[:49]==v[:49]
            assert [r['i'] for r in b[:49]]==list(range(94,143))
            assert all(r['pass2'] for r in b[49:66]) and not any(r['pass2'] for r in b[:49]+b[66:])
            assert [r['i'] for r in b[49:66]]==list(range(126,143))
            assert [r['i'] for r in b[66:]]==list(range(143,160))
            m,n=[load(d/'meta.json') for d in (left,right)]
            for key in ('rings','hint_sha','tape_sha','rna_tape_sha','eff_amp','budget','entity','seed','name'):
                assert m[key]==n[key]
            assert n['restart_sha']==sha(A14/'results'/k/str(s)/'tape_restart.npz')
            rows.append(dict(id=k,seed=s,guide=p+S,pre_equal=49,added=17,rejoined=17,first_replay_t=b[49]['t'],
                last_replay_t=b[65]['t'],first_rejoin_t=b[66]['t'],restart_sha=n['restart_sha']))
    assert len(rows)==21
    output('paired_history',rows)
    print('PASS common prefix',len(rows),sum(r['pre_equal'] for r in rows))
if __name__=='__main__':main()
