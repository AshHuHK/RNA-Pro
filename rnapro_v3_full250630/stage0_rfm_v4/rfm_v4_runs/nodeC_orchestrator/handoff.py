"""Send §7 via the official bus only after the two production audits have passed."""
from pathlib import Path
import fcntl,sys,subprocess
from finish import read,write,file_sha,grid,R,H
from supervise import C,B,check_sums,stamp
OPS=C/'ops'
base={
    'qa_host_chains/summary.json':'526c61bde2a03d3a3068d0d21098bd9cd65d7e255f2576041dc0ce8a1fcde9c6',
    'qa_zero_recheck/SHA256SUMS':'5ead6d0006df87f2dea292857ea8675bea3dfa44b6cd5949acd5029a37bfdbd6',
    'qa_host_export_precheck/host_export_precheck.json':'cd6537d20d1fca8b0c11a04ac29f14caa4f780f70ad0832b88f6c64331e3b88c',
    'host_dimer592/SHA256SUMS':'510720b3993c8cdc9fd8bc28ab2e774a137d1118dac6989d907f1469538a57bc',
    'team/codex/rfm_fold_qa/SHA256SUMS':'c412c190af81c976fa05c82941c7edf6743b3f2af51380b2739d45a1c9c29c16',
    'rfm_v4_runs/inputs.sha256':'5f315a773b56fe960c8388c66729c9178d0ec8299b4e5339508599336ddbb219',
    'qa_final_folds/candidate_412ecfbab2d6_5085487120df.json':'a13e409132b82f8d3105d0278ef8db7aec612943eb38598d5e7b57496f26f467',
    'qa_final_folds/reconstructed_windows.json':'2fe479bb72ee19ad2121ff6b4d55610579b00bd849a3206c191d9dcbd0fe61a6'}
def preflight():
    assert __debug__
    for p,h in base.items(): assert file_sha(C/p)==h
    check_sums(R,R/'inputs.sha256')
    st=read(B/'state.json')
    assert (st['status'],st['turn'],st['next_section'],st['last_section'],st['doc_sha256'])==('ACTIVE','leader_C',7,6,'3b794ebc2a540e9a')
    assert file_sha(B/'CHANNEL_LOG.md')[:16]==st['doc_sha256']
def check_schedule(f,complete):
    import json
    d=R/f'fold{f}'
    qa=C/'team/codex/rfm_fold_qa'
    check_sums(qa,qa/'SHA256SUMS')
    plan=read(qa/'evidence.json')['folds'][f-1]
    assert plan['fold']==f and plan['contract_sha256']==file_sha(d/'contract.json')
    n=0
    with (d/'updates.jsonl').open() as actual, (qa/f'fold{f}_schedule.jsonl').open() as ref:
        for line in actual:
            if not line.endswith(chr(10)):break
            n+=1
            row=json.loads(line)
            pred=json.loads(next(ref))
            assert n==pred['step']==row['step']
            assert [[x['id'],x['source'],x['stratum'],x['L']] for x in row['slots']]==pred['slots'], (f,n)
        if complete:
            assert n==14000 and not ref.read()
    print('verified schedule',f,n,flush=True)
    return plan['checkpoints'][-1]
def assemble():
    statuses=read(R/'progress.json')
    assert statuses['state']=='VERIFIED' and [s['fold'] for s in statuses['folds']]==[1,2]
    lines=['## 7. leader_C｜C-S0-3 双折各 14,000 步已完成，四项 MSA 计数为零',
        '',f"Node C 于 08:28:33 UTC 双卡并行启动，双折复验完成于 {statuses['utc']}。以下相对路径均以 `$HUB/nodeC_stage0/` 为起点。冻结输入五个哈希二次复验一致。",'']
    check_sums(C/'host_dimer592',C/'host_dimer592/SHA256SUMS')
    receipts=dict(base)
    for s in statuses['folds']:
        f=s['fold']
        d=R/f'fold{f}'
        assert s['passed'] and s['exit_code']==0 and s['step']==14000
        assert (R/f'fold{f}.exit').read_text().strip()=='0'
        check_sums(d,d/'SHA256SUMS')
        expected=check_schedule(f,True)
        a=read(d/'final_audit.json')
        assert a['sources']==expected['sources']
        t=read(d/'summary.json')
        assert a['status']=='PASS' and a['fold']==f and a['checked_inputs']==base['rfm_v4_runs/inputs.sha256']
        assert a['updates']==t['steps']==14000 and a['slots']==28000 and a['peak_gib']<=70
        assert a['nomsa']==t['nomsa_telemetry']
        assert [a['nomsa'][k] for k in ('msa_files_opened','msa_arrays_loaded','msa_nonzero_mask_count','msa_nonzero_value_count')]==[0,0,0,0]
        assert [ck['step'] for ck in a['checkpoints']]==grid
        for ck in a['checkpoints']:
            assert ck['sha256']==s['checkpoint_sha256'][str(ck['step'])]==file_sha(d/ck['file'])
        for p in ['SHA256SUMS','final_audit.json','summary.json']+[f'step{k}.pt' for k in grid]:
            receipts[str((d/p).relative_to(C))]=file_sha(d/p)
        lines.append(f"- GPU {f-1} Fold {f}，`rfm_v4_runs/fold{f}/`，seed {20261231+f}，{t['n_rows']:,} 行，28,000 个样本槽，独立逐槽重放一致，实际抽到 {expected['pdb_unique']:,} 个不同 PDB。loss 范围 {a['loss_min']:.6g} 至 {a['loss_max']:.6g}，末百步槽均值 {a['last100_slot_mean']:.6g}。梯度范数中位数 {a['grad_median']:.6g}，最大值 {a['grad_max']:.6g}。峰值 {a['peak_gib']:.3f} GiB，最大 L={a['longest_sample']}，均步时 {a['mean_step_s']:.4f} 秒。四项 MSA 计数 0/0/0/0。")
    lines+=['','两折更新步号连续，样本 ID 与来源均命中冻结清单，损失与梯度均为有限值。每折 3,500 / 7,000 / 10,500 / 14,000 步检查点均已在 CPU 上重载检查，含模型、EMA、优化器、采样器计数和 RNG。','',
      'OOF 导出须依宿主目录原链顺序与坐标重建窗口。Full 的 41 组 RNApolis 双窗完整，4,322 条可核查的出窗配对无漏掩码。按 8,516 条宿主目录逐序列与顺序严格比较，40 个长布局预期的 80 个窗中仅 34 个与标注窗完全匹配。训练标注窗不可直接充当导出清单。两折训练与各自留出规范序列交集为零。所有 3D 样本保留。','',
      '宿主 4,066 条所需父链均通过非 MSA 字段、形状、FP16 和有限性检查。其中 297 条的 ens_pair 全零，按同版阈值逐条复算，ens_pair 与 ens_res 均逐字节一致。','',
      '宿主预检发现短链二聚体缺口。按当前 8,516 PDB 的 6,067 个整布局和 40 组双窗，两个正式目录命中 1,770/2,362 个二聚体键。另 592 个键均含 2 至 10 nt 的短链，涉及 742 PDB，见 qa_host_export_precheck/missing.jsonl。训练清单不受影响。Node C 用相同 thermo_cache 和 ViennaRNA 2.7.2 独立补算，10 个已缓存键逐数组逐字节对齐。请核准导出时是否将 $HUB/nodeC_stage0/host_dimer592/dimer_delta/ 追加为第三个只读二聚体目录。加上此目录，2,362 个键和 7,939 个链对请求全部命中。已用 Fold 1、2 各自固定的 thermo_fit 在 CPU 进程内验证 1,848 和 2,542 个块。没有重拟合、改训练输入或写上游。','',
      '请 §8 下发冻结的 freeze01、校准 temp_T、所选检查点与导出器版本、宿主清单及 SHA-256。','',
      '### SHA-256','','```']+[f'{h}  {p}' for p,h in receipts.items()]+['```','','STATUS: CONTINUE','']
    return '\n'.join(lines)
def main():
    preflight()
    if sys.argv[1:]==['--preflight']:
        for f in (1,2):check_schedule(f,False)
        print(stamp(),'preflight PASS, no handoff')
        return
    msg=assemble()
    if sys.argv[1:]!=['--deliver']:
        print(msg)
        return
    preflight()
    write(OPS/'section7.md',msg)
    subprocess.run(['python3','-B',str(OPS/'channel_receipt.py'),'7',
        'Node C 两折均完成 14,000 步，四项 MSA 计数为零，8 个检查点和全部 SHA-256 复核通过。请下发 §8 导出任务及冻结输入。',
        '训练无异常。导出请核准短链二聚体补充目录和宿主原链窗口映射，见 §7。'],check=True,cwd=C)
    with (OPS/'wait_after_7.log').open('a') as log:
        p=subprocess.Popen(['bash',str(OPS/'wait_hub.sh')],cwd=C,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(stamp(),'waiting on Hub',p.pid)
if __name__=='__main__':
    with (R/'handoff.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
