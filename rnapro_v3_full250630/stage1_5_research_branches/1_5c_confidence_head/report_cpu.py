"""Consolidate engineering controls without treating any as performance evidence."""
from contract import *
from verify_eval import validate
from verify_run import read

def main():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU only')
    pl=plan()
    model=read(Z/'cpu_model.json')
    sources=read(Z/'cpu_contracts.json')
    gradients=read(Z/'cpu_gloo.json')
    panel=read(Z/'cpu_panel.json')['records']
    slotfile=read(Z/'cpu_inputs.json')
    rs=slotfile['records']
    steps=rs[:26]
    opt=read(Z/'optional_cpu.json')
    dates=read(Z/'dual_dates_full.json')
    check(len(rs)==31 and len(panel)==24 and slotfile['worker']==sha(Z/'cpu_worker.py'),'input scope')
    check(all(r['slot']==i and r['pdb']==pl['training'][i]['pdb_id'] for i,r in enumerate(steps)),'first three')
    check({r['pdb']for r in rs[26:]}=={'6dta','5una','4tvx','6ne0','6jbg'},'date tests')
    check(all(r['query']==min(r['date'],r['pkl_date']) and
              (dt.date.fromisoformat(r['query'])-dt.timedelta(days=60)).isoformat()==r['cutoff'] for r in rs),'dates')
    check(model['optimizer_registered_elements']==12901966 and model['gradient_elements']==12901888 and
          model['optimizer_steps']==0 and model['generator_unchanged'] and model['head_unchanged'],'CPU scopes')
    check(gradients['ranks_identical'] and gradients['resume']['bitwise_same_through_step']==250 and
          gradients['missing_on_one_rank']['max_abs_error']==0 and gradients['both_empty_rejected'],'Gloo')
    check(sources['same_backward_all_revisions'] and len(sources['negative'])==7,'contract checks')
    bank=validate(Z/'cpu_bank')
    replay=validate(Z/'cpu_bank/replay')
    check(replay['bank_sha256']==bank['bank_sha256'] and replay['head_sidecar_sha256']=='native-identical-control','native control')
    check(sha(Z/'cpu_pkls.json')==dates['evidence'] and dates['n_checked']==2244 and dates['n']==93,'source coverage')
    check(len(opt['records'])==8 and all(sum(r['tbm']['tbm_has']for r in opt['records'] if r['window']==w)==2 for w in [512,640]),'A35')
    record=dict(status='CPU_CONTROLS_PASS_ONLY',gpu=None,trained_parent_loaded=False,tape=signature(pl),
        fit=dict(quotas=pl['counts'],n_distinct=len(pl['training']),aux_weight=pl['average_aux_weight'],aux_steps=pl['n_aux_steps']),
        date_evidence=dict(roles=dates['roles'],earlier_PKL=dates['pkl_earlier'],later_PKL=dates['n']-dates['pkl_earlier'],
                verified=dates['n_checked'],sha=sha(Z/'dual_dates_full.json')),
        cpu_features=dict(slots=len(steps),extra_dual_date_controls=len(rs)-len(steps),templates=sum(s['templates']for s in steps),
            max_msa=max(s['msa']for s in steps),max_rna_nonq=max(s['rna_nonq'] for s in steps),
            rfm_present=sum(s['rfm_used']for s in steps),rnet2_present=sum(s['rnet'].get('has_rnet2',False)for s in steps),
            mechanism_panel=len(panel),panel_templates=sum(s['templates']for s in panel),
            optional_bridge_cases=len(opt['records']),top4_prefix_cases=opt['top4_prefix_cases']),
        actual_cpu_c10_s4_20_backward=dict(pdb=model['slot']['pdb'],means=model['objective']['means'],grad_norm=model['grad_norm'],
            registered=model['optimizer_registered_elements'],grad_elements=model['gradient_elements'],grad_tensors=model['gradient_tensors'],
            inactive=model['no_gradient'],inactive_elements=model['no_gradient_elements'],optimizer_steps=0,frozen_intact=True,
            native_head_sha=model['model']['native_head'],denoised_draw_steps=model['rollout']['denoised_draw_steps']),
        synthetic_two_rank_gloo=dict(n_steps=gradients['n_steps'],rank_hashes_equal=gradients['ranks_identical'],
            missing_gradient_global_denominator=gradients['missing_on_one_rank']['global_denominator'],
            missing_gradient_max_error=gradients['missing_on_one_rank']['max_abs_error'],
            whole_rank_empty=gradients['whole_rank_empty'],both_empty_rejected=True,restore=gradients['resume'],
            ema_abs_error=gradients['ema_reference_max_abs']),
        cpu_identical_head_control=dict(v1_RNA=sources['initial_comparison'],MIXED_bank=bank,MIXED_replay=replay),
        synthetic_scoring=read(Z/'cpu_score_controls.json'),
        pending=['Dual-H800 dry run, exact changed count, peak memory and wall-clock ETA',
            'Optional GPU sidecar trajectory replay and RNP timing',
            'Signed parent and fit endpoint are unavailable. Ranking and teacher decisions remain undetermined.'])
    emit(Z/'CPU_REPORT.json',record)
    print(record['status'],sha(Z/'CPU_REPORT.json'))
if __name__=='__main__':main()
