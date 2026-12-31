"""7SXP matched TwoStage controls, separate from §10 admission and the 124 primary samples."""
from common12 import *
def main():
    gate(E12/'posthoc1')
    checked(E12,'extra_inputs.sha256')
    out=[]
    k='7SXP';s=S0
    base=A11/'results'/k/str(s)/'RNA_Arm2_TwoStage_a12'
    src=E12/'two_stage'/k/str(s)
    assert sha(src/'input.json')==sha(base.parent/'input.json')
    for tag,graph in [('Arm2','Q'),('Jrev','Jrev'),('Jswap','Jswap')]:
        arm=tag+'_TwoStage';f=src/('RNA_'+arm+'_a12')
        checked(f)
        m=load(f/'meta.json')
        assert m['src_sha']==PIN and m['seed']==s and m['arm']==arm and m['name']==k and m['entity']=='RNA'
        assert m['tape_sha']==m['rna_tape_sha']==sha(p0(k,s)/'tape.npz')
        assert m['oracle'] and m['rings']==GRAPH[k][graph] and m['stems']==GRAPH[k]['stems']
        assert m['hint_sha']==sha(HINT) and m['eff_amp']==.12 and m['vjps']==66 and m['tail_slots']==40
        if graph=='Q':
            for which in ('raw.npz','polished.npz','step_stats.json','tail.json','raw_conf.json','polished_conf.json'):
                assert sha(f/which)==sha(base/which)
        forces=load(f/'forces.json');steps=load(f/'step_stats.json')
        tt=temps(p0(k,s)/'tape.npz')
        assert len(forces)==len(steps)==66
        for i,(z,w) in enumerate(zip(forces,steps),94):
            assert z['arm']==TWO and z['t']==w['t']==float(tt[i]) and w['i']==i and w['eff_amp']==.12
            assert set(z['terms'])==({'hog','plan','pore_minr'} if z['t']<=12 else {'hog'})
            assert same(w['requested_rms'],.12*z['t']*env(z['t']),1e-12)
        assert [x['i'] for x in load(f/'tail.json')]==list(range(160,200))
        for st in STAGES:
            r=score9.measure(k,s,arm,.12,st,f,m,'posthoc')
            r.update(vjps=66,tail_slots=40)
            out.append(r)
            print(arm,st,r['hits'],r['valid'],r['safe_valid'],r['safe_path'],round(r['rms_core_AA'],3),round(r['clashscore'],2))
    output('twostage_posthoc',out,DETAIL);dump('twostage_posthoc',out)
if __name__=='__main__':main()
