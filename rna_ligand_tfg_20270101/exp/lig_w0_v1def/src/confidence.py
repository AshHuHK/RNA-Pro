"""Native v2 comparison confidence on one saved trajectory, including any ion tokens."""
import math
from functools import partial
from unittest.mock import patch
import torch
from protenix.model import sample_confidence as sc


def _private(x):
    if isinstance(x, torch.Tensor):
        if x.is_floating_point() and x.dtype != torch.float32:
            raise TypeError(f"Expected FP32, got {x.dtype}")
        return x.detach().clone()
    if isinstance(x, dict):
        return {k: _private(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_private(v) for v in x)
    return x


def _json(x):
    if torch.is_tensor(x):
        return _json(x.detach().cpu().tolist())
    if isinstance(x, dict):
        return {k: _json(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_json(v) for v in x]
    # An ion chain can lack the reference frames needed for a chain metric.
    return None if isinstance(x, float) and not math.isfinite(x) else x


@torch.no_grad()
@torch.autocast(device_type="cuda", enabled=False)
def native_confidence(net, kw, z, xyz):
    """Use the unprojected pairformer z. pLDDT is 0–100, atom pLDDT 0–1.

    PDE and PAE are arithmetic means over the full token matrices in Å,
    including the diagonal. Native contact-weighted gPDE is separate.
    """
    cfg = net.configs
    assert not net.training and cfg.skip_amp.confidence_head
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    feat = _private(kw["input_feature_dict"])
    z, coords = _private(z), _private(xyz)
    if coords.ndim == 2:
        coords = coords.unsqueeze(0)
    assert coords.shape == (1, len(feat["atom_to_token_idx"]), 3)
    contacts = sc.compute_contact_prob(
        distogram_logits=net.distogram_head(z),
        **sc.get_bin_params(cfg.loss.distogram),
    )
    lddt, pae, pde, _ = net.run_confidence_head(
        input_feature_dict=feat, s_inputs=_private(kw["s_inputs"]),
        s_trunk=_private(kw["s_trunk"]), z_trunk=z, pair_mask=None,
        x_pred_coords=coords, triangle_multiplicative=cfg.triangle_multiplicative,
        triangle_attention=cfg.triangle_attention, inplace_safe=False,
        chunk_size=cfg.infer_setting.chunk_size,
    )
    assert all(v.dtype == torch.float32 for v in (contacts, lddt, pae, pde))
    # sample_confidence.py:707 defaults to ones(dtype=float), i.e. float64.
    # Explicit FP32 unit weights keep this auxiliary chain statistic in FP32.
    chain_pae = partial(sc.calculate_chain_pair_pae, contact_probs=torch.ones_like(contacts))
    with patch.object(sc, "calculate_chain_pair_pae", chain_pae):
        summaries, data = sc.compute_full_data_and_summary(
            configs=cfg, pae_logits=pae, plddt_logits=lddt, pde_logits=pde,
            contact_probs=contacts, token_asym_id=feat["asym_id"],
            token_has_frame=feat["has_frame"], atom_coordinate=coords,
            atom_to_token_idx=feat["atom_to_token_idx"],
            atom_is_polymer=1 - feat["is_ligand"], N_recycle=net.N_cycle,
            interested_atom_mask=None, return_full_data=True, mol_id=None,
            elements_one_hot=None,
        )
    summary, full = summaries[0], data[0]
    atom = full["atom_plddt"]
    pair_pde, pair_pae = full["token_pair_pde"], full["token_pair_pae"]
    assert all(torch.isfinite(v).all() for v in (atom, pair_pde, pair_pae, summary["ranking_score"]))
    return _json(dict(
        plddt=summary["plddt"], pde=pair_pde.mean(), pae=pair_pae.mean(),
        gpde=summary["gpde"], ranking_score=summary["ranking_score"],
        summary_confidence=summary, per_atom_plddt=atom,
        pair_pae=pair_pae, pair_pde=pair_pde, token_has_frame=full["token_has_frame"],
        token_asym_id=full["token_asym_id"], atom_is_polymer=full["atom_is_polymer"],
        atom_to_token_idx=full["atom_to_token_idx"],
    ))
