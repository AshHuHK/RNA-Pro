"""Re-open signed local run artifacts, check pairing and report internal per-case deltas."""
from run_baseline import *
from scipy.spatial.distance import cdist

def read_run(tag,arm):
    need(arm in ARMS and re.fullmatch('[a-z0-9_]{1,48}',tag),'run identity')
    d=E/'runs'/('NON_PRODUCTION_DEBUG_'+tag+'_'+arm)
    need(d.resolve()==d,'no aliases')
    receipt='NON_PRODUCTION_DEBUG_receipt.json'
    manifest=sums((d/'SHA256SUMS').read_bytes())
    need(set(manifest)=={receipt}|{f'NON_PRODUCTION_DEBUG_{p}.npz' for p in PANEL},'complete panel')
    data=strict(exact(d/receipt,manifest[receipt]))
    need(data['scope']==SCOPE and data['arm']==arm and data['profile']==[10,5,200] and data['head_sha256']==HEAD_SHA
         and data['panel_sha256']==PANEL_SHA and data['host_sha256']==HOST_SHA and data['unrepaired'] is True and
         data['tbm'] is False and data['tf32'] is False and data['dtype']=='fp32' and data['script_sums_sha256']==file_sha(E/'SHA256SUMS'),'receipt metadata')
    if arm.startswith('ema'):need(data['ema']['step']==int(arm[3:]),'EMA endpoint')
    else:need(data['ema'] is None,'unexpected checkpoint')
    need([x['pdb_id']for x in data['records']]==list(PANEL),'nonblind panel order')
    panel=strict(exact(E/'diagnostics.json',PANEL_SHA))
    archives=[]
    for i,r in enumerate(data['records']):
        check_inputs(r['feature_receipt'],panel['records'][i],arm!='native')
        k=r['archive']
        need(k==f'NON_PRODUCTION_DEBUG_{PANEL[i]}.npz' and manifest[k]==r['archive_sha256'],'archive identity')
        pred=r['forward'];ad=pred['audit']
        need(ad['rfm'] is (arm!='native') and ad['s_only'] is (arm!='native') and ad['tbm'] is False,'arm contamination')
        need(len(ad['msa_shapes'])==10 and pred['timing_forward_s']>0,'cycle count or timing')
        if arm!='native':
            need(len(ad['rnet2_cycles'])==10 and ad['depth_received']==[[j,r['feature_receipt']['depth_hex']]for j in range(10)],'condition tracing')
        with np.load(io.BytesIO(exact(d/k,manifest[k])),allow_pickle=False) as z:
            coords=z['coordinates'];rs=z['ranking_scores']
            need(coords.shape==(5,panel['records'][i]['n_atoms'],3) and np.isfinite(coords).all() and
                 rs.shape==(5,) and rs.tolist()==pred['ranking_scores'] and z['draw_id'].tolist()==list(range(5)) and
                 pred['top1_idx']==int(np.argmax(rs)) and sha(coords.tobytes())==pred['xyz_sha256'],'raw coordinates or ranking')
            archives.append(coords)
    return data,archives,file_sha(d/'SHA256SUMS')

def paired(tag,other_tag,other):
    need(other!='native','two distinct arms')
    a,x,ha=read_run(tag,'native')
    b,y,hb=read_run(other_tag,other)
    rows=[]
    for p,i,j,u,v in zip(PANEL,a['records'],b['records'],x,y):
        left=i['forward'];right=j['forward']
        need(i['feature_receipt']['shared_input_sha256']==j['feature_receipt']['shared_input_sha256'],'input mismatch')
        for k in ('msa_rng_sha256','diffusion_rng_sha256','msa_shapes'):
            need(left['audit'][k]==right['audit'][k],'random state or MSA rows differ')
        topa,topb=left['top1_idx'],right['top1_idx']
        if other=='conditioned_step0':
            need(np.array_equal(u,v) and left['ranking_scores']==right['ranking_scores'] and
                 all(w['residual_rms']==0 for w in right['audit']['rnet2_cycles']),'zero initialization parity')
        rows.append(dict(pdb_id=p,top1_idx=[topa,topb],forward_s=[left['timing_forward_s'],right['timing_forward_s']],
             max_all_draw_abs_delta_A=float(np.max(np.abs(u-v))),
             top1_rna_plddt_delta=right['rna_mean_plddt'][topb]-left['rna_mean_plddt'][topa],
             top1_c1_lddt_delta=right['post_selection']['c1_lddt_30A']-left['post_selection']['c1_lddt_30A'],
             top1_o3p_outside_145_178=[d['post_selection']['o3p_outside_145_178']for d in (left,right)]))
    return dict(scope=SCOPE,arms=['native',other],evidence_sums=[ha,hb],paired=True,rows=rows)

if __name__=='__main__':
    setup();boundary=Boundary()
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('other_tag');a.add_argument('other',choices=ARMS[1:])
    args=a.parse_args()
    result=paired(args.tag,args.other_tag,args.other)
    output=E/'runs'/f'NON_PRODUCTION_DEBUG_compare_{args.tag}_{args.other_tag}_{args.other}'
    need(output.resolve()==output,'unsafe output')
    output.mkdir(exist_ok=False)
    b=encode(result)
    (output/'comparison.json').write_bytes(b)
    (output/'SHA256SUMS').write_text(f'{sha(b)}  comparison.json\n')
    print(b.decode())

