"""Deterministic synthetic head plugs and two independent fake components, CPU."""
from contract import *
import torch
from ml_collections import ConfigDict
import scoring as sc
from summaries import report
from engine import statehash

def run():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU')
    torch.manual_seed(53304)
    cfg=ConfigDict(dict(metrics=dict(clash=dict(af3_clash_threshold=1.1)),loss=dict(resolved={},
       plddt=dict(min_bin=0,max_bin=1.,no_bins=50),pae=dict(min_bin=0,max_bin=32,no_bins=64),pde=dict(min_bin=0,max_bin=32,no_bins=64))))
    results=[]
    for domain in ['RNA','RNP','MIXED']:
        n=12
        tokens=torch.arange(n)
        prot=(tokens>=6) if domain!='RNA' else torch.zeros(n,dtype=torch.bool)
        rna=~prot
        a=tokens.repeat_interleave(3)
        rep=torch.arange(len(a))%3==0
        f=dict(is_rna=rna[a].long(),is_protein=prot[a].long(),is_dna=torch.zeros_like(a),is_ligand=torch.zeros_like(a),
               atom_to_token_idx=a,plddt_m_rep_atom_mask=rep,has_frame=torch.ones(n,dtype=torch.bool),token_index=tokens,
               asym_id=prot.long(),frame_atom_index=torch.arange(len(a)).reshape(n,3),pae_rep_atom_mask=rep,
               distogram_rep_atom_mask=rep,ref_pos=torch.zeros(len(a),3))
        state=dict(input_feature_dict=f)
        topo=dict(anchors=dict(atom_is_rna=rna[a],n_tokens=n,rna_tok_indices=tokens[rna],rna_c1_atoms=tokens[rna]*3,
                  prot_tok_indices=tokens[prot],prot_ca_atoms=tokens[prot]*3),graph=dict(asym_id=prot[a].long(),res_id=a,
                  ref_space_uid=a,covalent_o3p_pairs=torch.zeros((0,2),dtype=torch.long)),
                  bonds={k:torch.zeros((0,2),dtype=torch.long)for k in ('bonds_12_set','bonds_13_set')})
        contact=torch.rand(n,n)
        gt=dict(mask=torch.ones(len(a)),x=torch.randn(len(a),3)*3)
        gt['mask'][2]=0
        x=torch.randn(5,len(a),3)*3
        x[0,18:]+=40.
        initial=statehash(x)
        class Plug(torch.nn.Module):
            def __init__(self,version):
                super().__init__();self.version=version
            def forward(self,**kw):
                i=int(abs(float(kw['x_pred_coords'][0,0,0]))*1000)
                rng=torch.Generator().manual_seed(8122+self.version+i)
                return [torch.randn(*shape,generator=rng)for shape in ((1,len(a),50),(1,n,n,64),(1,n,n,64),(1,len(a),2))]
        scalars={};preds={}
        for i,h in enumerate(('F','C')):
            scalars[h],preds[h]=sc.predictive(Plug(i).eval(),state,x,topo,contact,cfg)
        geom=sc.geometry(x,topo)
        truth=sc.quality(state,x,gt,domain)
        labels=sc.calibration(cfg,state,x,gt,preds)
        for steps,k in [(20,4),(200,5),(200,4)]:
            arms=sc.rank(scalars,geom,domain,k)
            abilities=[z['utility']for z in truth[:k]]
            for arm,val in arms.items():
                j=val['selected']
                val.update(quality=truth[j],geometry=geom[j],regret=max(abilities)-abilities[j],calibration=labels[arm[0]][j])
            results.append(dict(component=domain,target='mock_'+domain,seed=SEED,S=k,steps=steps,L=n,
                domain=domain,arms=arms,draws=list(range(k)),mean=sum(abilities)/k,oracle=max(abilities),
                measures=truth[:k],geometry=geom[:k],calibration={h:q[:k]for h,q in labels.items()}))
        check(initial==statehash(x),'changed coordinates')
    z=report(results)
    check(all(z[f'C10_S{n}_{t}']['global_metrics']['n_components']==3 for n,t in ((4,20),(5,200),(4,200))),'bootstrap')
    emit(Z/'cpu_score_controls.json',dict(scope='synthetic controls only, no bank or measured data',keys=sorted(z),
        ranking_arms=sorted(results[0]['arms']),sets=len(results),bootstrap=z['resamples'],report_sha=signature(z)))
    print('CPU synthetic scoring PASS',flush=True)
if __name__=='__main__':run()
