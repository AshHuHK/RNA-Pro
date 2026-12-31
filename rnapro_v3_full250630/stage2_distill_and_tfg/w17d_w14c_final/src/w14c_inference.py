# Pinned W5 numerical utilities. See parent/isolate.py for source selection.
from __future__ import annotations
import ctypes
import os
import sys
if sys.platform == 'linux':
    try:
        ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
    except Exception:
        pass
P3 = '/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3'
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)
os.environ.setdefault('PROTENIX_ROOT_DIR', '/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('LAYERNORM_TYPE', 'torch')
import protenix
if not str(protenix.__file__).startswith(P3):
    raise ValueError(f'FATAL: protenix imported from {protenix.__file__}, not {P3}!')
import argparse
import contextlib
import hashlib
import json
import math
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
HUB = Path('/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229')
PHASE0 = HUB / 'phase0_full250630'
SHARED = HUB / 'shared_code'
NODEC_RNET = HUB / 'nodeC_stage0/rnet2_s_only_unit_check'
EVAL_V3_DIR = HUB / 'node4090/wave2_eval_v3'
PURE_REPAIR_DIR = HUB / 'nodeA/diag_q1_le1500/q1b_physics_v3'
ROOT_LEGACY = Path('/inspire/ssd/project/sais-bio/public/xiangwenkai_zh')
RT = Path('/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset')
V1 = ROOT_LEGACY / 'work_protenix_v1_0630_20261226'
V2 = V1 / 'v2_clean'
P2 = ROOT_LEGACY / 'work_phase2_20261225'
WORK_V2 = ROOT_LEGACY / 'work_protenix_v2_rna_20261224'
OMNI_WORK = WORK_V2 / 'omniv21_work'
T001_CODE = ROOT_LEGACY / 'work_nodeB/T001_highcap_msa_rfm/code'
CODEX2_P346 = ROOT_LEGACY / 'group_sync_20261218/work_codex2/phase0_346'
for _p in (str(PHASE0), str(NODEC_RNET), str(EVAL_V3_DIR), str(EVAL_V3_DIR / 'suite'), str(PURE_REPAIR_DIR), str(SHARED), str(T001_CODE), str(V1 / 'v1_core'), str(V1 / 'v1_eval'), str(V2 / 'core'), str(V2 / 'dev_post_waveB/flagship_v1_0630_ddp'), str(P2 / 'p2_core'), str(P2 / 'p2_data'), str(WORK_V2), str(OMNI_WORK), str(CODEX2_P346)):
    if _p not in sys.path:
        sys.path.append(_p)
import protenix.model.modules.primitives as _prims
import protenix.model.triangular.layers as _tri_layers
from protenix.model import sample_confidence as conf
from protenix.model.protenix import update_input_feature_dict
from geometry_metrics import compute_c1_lddt, compute_rg_ratio, compute_rna_tm_score
from long_target_safe_eval_v3 import assert_finite_chunked, prepare_cache_safe, sparse_encode_2d_context, sparse_prediff_refine, sparse_rfm_inject_block_
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped
from omniv21_modules import extract_rna_token_mask
import physics_repair_v3_pure as pure_rep
import prefetch_worker_v3_full250630 as pworker
from rfm_v4_provider import RFMv4PriorProvider
import rnet2_s_only_branch as rnet_s
from t001_dataset import T001BioassemblyFeaturizer, extract_o3p_covalent_and_legacy
from unified_model_v3_j2 import UnifiedFlagshipV3J2Model
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host
EVAL_ENGINE_VERSION = 'flagship_v3_j2_eval_v1.0'
EXPECTED_HOST_SHA = 'e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611'
DEFAULT_RNET2_OLD = HUB / 'nodeA/rnet2_cache_w0_46'
DEFAULT_RNET2_DELTA = PHASE0 / 'rnet2_v4_union744'
DEFAULT_RNA_MSA_IDX = PHASE0 / 'stage0_shards/rna_msa_index_v3_8515.json'
GLOBAL_CUTOFF_DATE = '2025-06-30'
FORBIDDEN_RE = re.compile('(?:^|[/_\\-.])(f0_dev_screen|f1_locked_confirm|f2_rank_fit|f0|f1|f2|2025h2|d_2025h2|e2026|2026_test|sealed71|lockbox|mc_blindtest|mc-blindtest|rfam15\\.1|rfam_15_1)(?:$|[/_\\-.])', re.IGNORECASE)

def _file_sha256(p: Optional[Path]) -> Optional[str]:
    if p is None or not Path(p).is_file():
        return None
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()

def _atomic_write_json(path: Path, obj: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, allow_nan=False) + '\n'
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', mode='w', encoding='utf-8', delete=False) as tf:
        tmp = Path(tf.name)
        tf.write(text)
        tf.flush()
        os.fsync(tf.fileno())
    os.replace(tmp, path)
    return _file_sha256(path) or ''

def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp.npz', delete=False) as tf:
        tmp = Path(tf.name)
    try:
        np.savez_compressed(tmp, **arrays)
        with tmp.open('rb') as rf:
            os.fsync(rf.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return _file_sha256(path) or ''

@contextlib.contextmanager
def _fast_host_init():
    ot, op = (_tri_layers.trunc_normal_init_, _prims.trunc_normal_init_)
    _tri_layers.trunc_normal_init_ = lambda *a, **kw: None
    _prims.trunc_normal_init_ = lambda *a, **kw: None
    try:
        yield
    finally:
        _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_ = (ot, op)

def _o3p_stats(pred: np.ndarray, pairs: np.ndarray) -> Dict[str, Any]:
    n = int(len(pairs))
    if n == 0:
        return {'n_bonds': 0, 'n_bad': 0, 'bad_frac': None}
    d = np.linalg.norm(pred[pairs[:, 0]] - pred[pairs[:, 1]], axis=1)
    bad = int(((d < 1.45) | (d > 1.78)).sum())
    return {'n_bonds': n, 'n_bad': bad, 'bad_frac': float(bad / n)}

def extract_pred_side_anchor_indices_input_only(bio: Dict[str, Any]) -> Dict[str, Any]:
    """Strictly input-topology atom & token indices for predicted-side PAE/pLDDT scalars.

    NEVER touches `atom_array.coord` or `atom_array.is_resolved`!
    """
    ta, aa = (bio['token_array'], bio['atom_array'])
    L = int(len(ta))
    A = int(len(aa))
    tok_atom_lists = ta.get_annotation('atom_indices')
    cent_idx = np.asarray(ta.get_annotation('centre_atom_index'), dtype=np.int64)
    ca = aa[cent_idx]
    tok_is_rna = np.asarray(ca.is_rna, dtype=bool)
    tok_is_prot = np.asarray(ca.is_protein, dtype=bool)
    atom_is_rna = np.asarray(aa.is_rna, dtype=bool)
    atom_names = [str(x).strip() for x in aa.atom_name]
    rna_tok_list: List[int] = []
    rna_c1_atoms: List[int] = []
    for t_i in np.flatnonzero(tok_is_rna):
        a_idxs = [int(a) for a in tok_atom_lists[int(t_i)]]
        c1 = -1
        for a_i in a_idxs:
            if atom_names[a_i] in ("C1'", 'C1*'):
                c1 = a_i
                break
        if c1 < 0:
            c1 = int(cent_idx[int(t_i)])
        rna_tok_list.append(int(t_i))
        rna_c1_atoms.append(c1)
    prot_tok_list: List[int] = []
    prot_ca_atoms: List[int] = []
    for t_i in np.flatnonzero(tok_is_prot):
        a_idxs = [int(a) for a in tok_atom_lists[int(t_i)]]
        ca_i = -1
        for a_i in a_idxs:
            if atom_names[a_i] == 'CA':
                ca_i = a_i
                break
        if ca_i < 0:
            ca_i = int(cent_idx[int(t_i)])
        prot_tok_list.append(int(t_i))
        prot_ca_atoms.append(ca_i)
    return {'n_tokens': L, 'n_atoms': A, 'atom_is_rna': atom_is_rna, 'rna_tok_indices': np.asarray(rna_tok_list, dtype=np.int64), 'rna_c1_atoms': np.asarray(rna_c1_atoms, dtype=np.int64), 'prot_tok_indices': np.asarray(prot_tok_list, dtype=np.int64), 'prot_ca_atoms': np.asarray(prot_ca_atoms, dtype=np.int64)}

@torch.no_grad()
def compute_pred_side_pae_plddt_4scalars(*, pae_logits_b: torch.Tensor, plddt_logits_b: torch.Tensor, xyz_b: torch.Tensor, cfg: Any, anchors: Dict[str, Any], contact_cutoff_a: float=12.0) -> Dict[str, Any]:
    """Compute the §32 160 B/target predicted-side 4 scalars strictly BEFORE freeing `pae_logits`!

    ZERO GT used anywhere: contact mask is computed strictly from `xyz_b` (predicted RNA C1' to
    predicted Protein CA distances <= 12.0 A) + input-only `anchors`.
    Returns lists of length B (`float`) + `pred_iface_pae_present` (`bool`).
    """
    B = int(xyz_b.shape[0])
    pae_b = conf.logits_to_score(pae_logits_b, **conf.get_bin_params(cfg.loss.pae)).float()
    plddt_b = conf.logits_to_score(plddt_logits_b, **conf.get_bin_params(cfg.loss.plddt)).float() * 100.0
    rna_atom_mask = torch.from_numpy(anchors['atom_is_rna']).to(device=plddt_b.device, dtype=torch.bool)
    rna_tok = anchors['rna_tok_indices']
    rna_c1 = anchors['rna_c1_atoms']
    prot_tok = anchors['prot_tok_indices']
    prot_ca = anchors['prot_ca_atoms']
    has_rp = len(rna_tok) > 0 and len(prot_tok) > 0
    out_iface_mean: List[float] = []
    out_iface_p25: List[float] = []
    out_rp_mean: List[float] = []
    out_rna_plddt: List[float] = []
    if has_rp:
        rna_tok_t = torch.from_numpy(rna_tok).to(device=pae_b.device, dtype=torch.long)
        prot_tok_t = torch.from_numpy(prot_tok).to(device=pae_b.device, dtype=torch.long)
        rna_c1_t = torch.from_numpy(rna_c1).to(device=xyz_b.device, dtype=torch.long)
        prot_ca_t = torch.from_numpy(prot_ca).to(device=xyz_b.device, dtype=torch.long)
    for s in range(B):
        if bool(rna_atom_mask.any().item()):
            r_pl = float(plddt_b[s][rna_atom_mask].mean().item())
        else:
            r_pl = float(plddt_b[s].mean().item())
        if not np.isfinite(r_pl):
            raise ValueError(f'Non-finite rna_mean_plddt on draw {s}')
        out_rna_plddt.append(r_pl)
        if not has_rp:
            out_iface_mean.append(0.0)
            out_iface_p25.append(0.0)
            out_rp_mean.append(0.0)
            continue
        pae_r2p = pae_b[s].index_select(0, rna_tok_t).index_select(1, prot_tok_t)
        pae_p2r = pae_b[s].index_select(0, prot_tok_t).index_select(1, rna_tok_t).transpose(0, 1)
        pae_rp = 0.5 * (pae_r2p + pae_p2r)
        rp_mean = float(pae_rp.mean().item())
        r_pts = xyz_b[s].index_select(0, rna_c1_t).float()
        p_pts = xyz_b[s].index_select(0, prot_ca_t).float()
        d_rp = torch.cdist(r_pts, p_pts, compute_mode='donot_use_mm_for_euclid_dist')
        mask12 = d_rp <= float(contact_cutoff_a)
        if bool(mask12.any().item()):
            vals = pae_rp[mask12].detach().cpu().numpy().astype(np.float64)
        else:
            k = min(32, int(d_rp.numel()))
            flat_idx = torch.topk(d_rp.reshape(-1), k=k, largest=False).indices
            vals = pae_rp.reshape(-1).index_select(0, flat_idx).detach().cpu().numpy().astype(np.float64)
        if_mean = float(np.mean(vals))
        if_p25 = float(np.percentile(vals, 25))
        if not (np.isfinite(rp_mean) and np.isfinite(if_mean) and np.isfinite(if_p25)):
            raise ValueError('W5 strict check')
        out_iface_mean.append(if_mean)
        out_iface_p25.append(if_p25)
        out_rp_mean.append(rp_mean)
    del pae_b, plddt_b
    return {'pred_iface_mean_pae': out_iface_mean, 'pred_iface_p25_pae': out_iface_p25, 'rna_prot_mean_pae': out_rp_mean, 'rna_mean_plddt': out_rna_plddt, 'pred_iface_pae_present': bool(has_rp)}

@torch.no_grad()
def forward_trunk_j2_long_safe(model: UnifiedFlagshipV3J2Model, ifd_cpu: Dict[str, Any], rna_tok_cpu: torch.Tensor, chain_cpu: torch.Tensor, cond_cpu: Optional[Dict[str, Any]], rnet2_cpu: Optional[Dict[str, Any]], *, has_protein_context: bool, n_cycle: int, depth_feat: float, enable_tbm: bool, msa_tape: Optional[Any], device: torch.device, chunk_size: Optional[int], large_token_threshold: int=800, verbose: bool=False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any], torch.Tensor, Dict[str, Any]]:
    """Memory-safe FP32 deterministic trunk forward matching `UnifiedFlagshipV3J2Model.forward_trunk` bit-for-bit!

    Supports:
      - L308 S-only `RNet2SOnlyBranch` injection (ZERO `z_rnet` anywhere!)
      - Conditional Post-MSA `V2RNATemplateBridge` FP32 write-back (when `enable_tbm=True` and `rna_tpl_has`)
      - Sparse `RFMcoFold-v4` 2D adapter + `PreDiffusionRNAPairRefiner`
      - Safe CPU offloading when `L > large_token_threshold` (`800` on 24GB 4090)
    """
    host = model.host
    base = model.base
    L = int(ifd_cpu['token_bonds'].shape[0])
    offload_large = L > int(large_token_threshold)
    inplace_safe = offload_large
    tpl_cpu: Dict[str, torch.Tensor] = {}
    ifd_dev_in: Dict[str, Any] = {}
    for k, v in ifd_cpu.items():
        if k == 'bond_mask':
            continue
        if offload_large and k.startswith('template_'):
            tpl_cpu[k] = v
        elif torch.is_tensor(v):
            ifd_dev_in[k] = v.to(device, non_blocking=False)
        elif isinstance(v, dict):
            ifd_dev_in[k] = {dk: dv.to(device, non_blocking=False) if torch.is_tensor(dv) else dv for dk, dv in v.items()}
        else:
            ifd_dev_in[k] = v
    ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(ifd_dev_in))
    rna_tok = rna_tok_cpu.to(device)
    chain = chain_cpu.to(device)
    g = base.gate(has_protein_context)
    has_2d = False
    ctx: Dict[str, Any] = {'has_2d': False, 'has_inter': 0.0, 'g': g, 'h_rfm': None, 'sparse_rfm': None}
    if base.use_rfm_branch and cond_cpu is not None and bool(cond_cpu.get('rna_2d_available', False)):
        if cond_cpu.get('rfm_pair') is not None and cond_cpu.get('rfm_valid') is not None:
            if bool((cond_cpu['rfm_valid'] > 0.5).any().item()):
                enc = sparse_encode_2d_context(base.adapter, rna_tok, cond_cpu, large_token_threshold=large_token_threshold)
                if enc.get('h_rfm') is not None or enc.get('sparse_rfm') is not None:
                    pair = rna_tok[:, None] & rna_tok[None, :]
                    inter = bool((pair & (chain[:, None] != chain[None, :])).any().item())
                    ctx = {**enc, 'has_inter': float(inter), 'has_2d': True, 'g': g}
                    has_2d = True
    packed_rnet2 = None
    if rnet2_cpu is not None:
        if not ('z_rnet' not in rnet2_cpu and 'z_mask' not in rnet2_cpu):
            raise ValueError('HARD BLOCK: Forbidden z_rnet key in S-only pack!')
    if model.use_rnet2_s_only and rnet2_cpu is not None and bool(rnet2_cpu.get('has_rnet2', False)):
        packed_rnet2 = {'s_rnet': rnet2_cpu['s_rnet'].to(device, non_blocking=False), 's_mask': rnet2_cpu['s_mask'].to(device, non_blocking=False)}
    s_inputs = host.input_embedder(ifd, inplace_safe=False, chunk_size=chunk_size)
    s_init = host.linear_no_bias_sinit(s_inputs)
    z_init = host.linear_no_bias_zinit1(s_init)[..., None, :] + host.linear_no_bias_zinit2(s_init)[..., None, :, :]
    z_init = z_init + host.relative_position_encoding(ifd['relp'])
    z_init = z_init + host.linear_no_bias_token_bond(ifd['token_bonds'].unsqueeze(dim=-1))
    if offload_large:
        relp_store = ifd.pop('relp').cpu()
        z_init_store = z_init.cpu()
        del z_init
        torch.cuda.empty_cache()
    else:
        relp_store = ifd['relp']
        z_init_store = z_init
    s = torch.zeros_like(s_init)
    z = torch.zeros((L, L, int(z_init_store.shape[-1])), dtype=s_init.dtype, device=device)
    prep_blocks = host.pairformer_stack._prep_blocks(pair_mask=None, triangle_multiplicative='torch', triangle_attention='torch', inplace_safe=inplace_safe, chunk_size=chunk_size)
    rnet2_audit: List[Dict[str, Any]] = []
    tbm_applied = False
    for c in range(int(n_cycle)):
        z_ln = host.layernorm_z_cycle(z)
        del z
        z = host.linear_no_bias_z_cycle(z_ln)
        del z_ln
        if offload_large:
            z += z_init_store.to(device, non_blocking=False)
        else:
            z = z_init_store + z
        if c == int(n_cycle) - 1:
            del z_init_store
            if offload_large:
                torch.cuda.empty_cache()
        if host.template_embedder.n_blocks > 0:
            if offload_large:
                for k, v in tpl_cpu.items():
                    ifd[k] = v.to(device, non_blocking=False)
            dt = host.template_embedder(ifd, z, triangle_multiplicative='torch', triangle_attention='torch', inplace_safe=inplace_safe, chunk_size=chunk_size)
            if offload_large:
                for k in list(tpl_cpu.keys()):
                    ifd.pop(k, None)
                z += dt
            else:
                z = z + dt
            del dt
            if offload_large:
                torch.cuda.empty_cache()
        s_ln = host.layernorm_s(s)
        del s
        s = host.linear_no_bias_s(s_ln)
        del s_ln
        if offload_large:
            s += s_init
        else:
            s = s_init + s
        if c == int(n_cycle) - 1:
            del s_init
        if model.use_rnet2_s_only:
            _mr = getattr(model, 'rnet2_max_rms_ratio', None)
            if _mr is None or isinstance(_mr, bool) or not isinstance(_mr, (int, float)) or not math.isfinite(float(_mr)) or float(_mr) <= 0.0:
                raise ValueError(f'HARD BLOCK: model.rnet2_max_rms_ratio must be positive finite (got {_mr!r})')
            s = model.rnet2_s_branch(s, packed_rnet2, cycle=c, layer='L308', audit=rnet2_audit, max_ratio=float(_mr))
        need_tbm_this_cycle = bool(enable_tbm and model.tbm_bridge is not None and bool(ifd.get('rna_tpl_has', False)))
        z_pre_msa = z.clone() if need_tbm_this_cycle else None
        msa_ctx = msa_tape.intercept_cycle(c) if msa_tape is not None else contextlib.nullcontext()
        with msa_ctx:
            z = host.msa_module(ifd, z, s_inputs, pair_mask=None, triangle_multiplicative='torch', triangle_attention='torch', inplace_safe=inplace_safe, chunk_size=chunk_size)
        if need_tbm_this_cycle and z_pre_msa is not None:
            delta_tbm = model.tbm_bridge.compute_delta_fp32(host.template_embedder, ifd, z_pre_msa, z, g_ctx=ctx['g'], n_cycle=int(n_cycle), depth_feat=float(depth_feat))
            del z_pre_msa
            if delta_tbm is not None:
                z = (z.float() + delta_tbm).to(z.dtype)
                tbm_applied = True
        elif z_pre_msa is not None:
            del z_pre_msa
        scales = base.adapter.cycle_scales(c, int(n_cycle), float(ctx['has_inter']), device, depth_feat=float(depth_feat)) if has_2d else None
        for g_idx in range(12):
            b_start = g_idx * 4
            if has_2d:
                if offload_large:
                    sparse_rfm_inject_block_(base.adapter, ctx, b_start, ctx['g'] * scales[g_idx], z)
                elif b_start in base.adapter._rfm_slot:
                    slot = base.adapter._rfm_slot[b_start]
                    delta = base.adapter.rfm_head_blocks[slot](ctx['h_rfm']) * ctx['g2']
                    z = z + (ctx['g'] * scales[g_idx]).to(dtype=z.dtype) * delta.to(dtype=z.dtype)
                    del delta
            for blk in prep_blocks[b_start:b_start + 4]:
                s, z = blk(s, z)
        s_max = assert_finite_chunked(s, f'trunk_cycle_{c + 1}_s')
        z_max = assert_finite_chunked(z, f'trunk_cycle_{c + 1}_z')
        if verbose and offload_large:
            print(f'  [j2_safe trunk cyc {c + 1}/{n_cycle}] L={L} s_max={s_max:.2f} z_max={z_max:.2f}', flush=True)
    del tpl_cpu, packed_rnet2
    if base.use_rfm_branch and has_2d:
        if offload_large:
            z = sparse_prediff_refine(base.prediff, z, rna_tok, ctx, inplace=True)
        else:
            z = base.refine_pair(z, rna_tok, ctx)
        assert_finite_chunked(z, 'post_prediff_z_diff')
    trunk_diag = {'has_2d': has_2d, 'rnet2_s_applied': bool(model.use_rnet2_s_only and rnet2_cpu is not None and bool(rnet2_cpu.get('has_rnet2', False))), 'rnet2_z_allocated': False, 'tbm_applied': tbm_applied, 'rnet2_cycle_audit': rnet2_audit}
    return (s_inputs.float(), s.float(), z.float(), ifd, ctx, relp_store, trunk_diag)

@torch.no_grad()
def run_diffusion_and_confidence_with_pae4(*, host: Any, cfg: Any, ifd: Dict[str, Any], relp_store: torch.Tensor, s_inputs: torch.Tensor, s_star: torch.Tensor, z_diff_owner: List[torch.Tensor], anchors: Dict[str, Any], schedule: torch.Tensor, diff_tape: Any, n_sample: int, n_cycle: int, chunk_size: Optional[int], large_token_threshold: int=800, row_chunk_prepare_cache: int=256) -> Tuple[np.ndarray, Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """Memory-safe FP32 diffusion + confidence head WITH §32 160 B/target predicted-side 4 PAE/pLDDT scalars!"""
    if not isinstance(z_diff_owner, list) or len(z_diff_owner) != 1:
        raise ValueError('z_diff_owner must hand off exactly one tensor')
    z_diff = z_diff_owner.pop()
    device = z_diff.device
    L = int(z_diff.shape[-2])
    offload_large = L > int(large_token_threshold)
    inplace_safe = offload_large
    draw_bs = 1 if offload_large else int(n_sample)
    chain = ifd['asym_id']
    contact = conf.compute_contact_prob(distogram_logits=host.distogram_head(z_diff), **conf.get_bin_params(cfg.loss.distogram))
    assert_finite_chunked(contact, 'contact_probs')
    pair_z = prepare_cache_safe(host.diffusion_module.diffusion_conditioning, relp_store, z_diff, inplace_safe=inplace_safe, row_chunk=row_chunk_prepare_cache, large_token_threshold=large_token_threshold)
    assert_finite_chunked(pair_z, 'diffusion_pair_z')
    ifd['relp'] = None if offload_large else relp_store
    if offload_large:
        del relp_store
        torch.cuda.empty_cache()
    p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(ref_pos=ifd['ref_pos'], ref_charge=ifd['ref_charge'], ref_mask=ifd['ref_mask'], ref_element=ifd['ref_element'], ref_atom_name_chars=ifd['ref_atom_name_chars'], atom_to_token_idx=ifd['atom_to_token_idx'], d_lm=ifd['d_lm'], v_lm=ifd['v_lm'], pad_info=ifd['pad_info'], r_l=True, z=pair_z, inplace_safe=inplace_safe)
    z_diff_cpu = None
    if offload_large:
        z_diff_cpu = z_diff.cpu()
        del z_diff
        torch.cuda.empty_cache()

    class _SlicedTape:

        def __init__(self, base_tape: Any, d0: int, d1: int):
            self.n_sample = int(d1 - d0)
            self.n_atom = base_tape.n_atom
            self.n_step = base_tape.n_step
            self.x0_std = base_tape.x0_std[d0:d1]
            self.rot = base_tape.rot[:, d0:d1]
            self.trans = base_tape.trans[:, d0:d1]
            self.eps = base_tape.eps[:, d0:d1]
    xyz_chunks: List[np.ndarray] = []
    for d0 in range(0, int(n_sample), draw_bs):
        d1 = min(int(n_sample), d0 + draw_bs)
        stape = diff_tape if d0 == 0 and d1 == int(n_sample) else _SlicedTape(diff_tape, d0, d1)
        xyz_b = sample_diffusion_taped(host, ifd, s_inputs.float(), s_star, pair_z, p_lm, c_l, schedule, stape)
        assert_finite_chunked(xyz_b, f'diffusion_xyz_draw_{d0}_{d1}')
        xyz_chunks.append(xyz_b.detach().cpu().float().numpy())
        del xyz_b
    del pair_z, p_lm, c_l
    if offload_large:
        torch.cuda.empty_cache()
        z_diff = z_diff_cpu.to(device, non_blocking=False)
        del z_diff_cpu
    all_summaries: List[Dict[str, Any]] = []
    rscores: List[float] = []
    ptms: List[float] = []
    iptms: List[float] = []
    gpdes: List[float] = []
    plddts: List[float] = []
    pif_mean_pae: List[float] = []
    pif_p25_pae: List[float] = []
    rp_mean_pae: List[float] = []
    rna_plddts: List[float] = []
    pif_present = False

    def _fval(x: Any) -> float:
        return float(x.item()) if torch.is_tensor(x) else float(x)
    for idx_b, d0 in enumerate(range(0, int(n_sample), draw_bs)):
        xyz_b = torch.from_numpy(xyz_chunks[idx_b]).to(device=device, dtype=torch.float32)
        pl, pa, pd, _ = host.run_confidence_head(input_feature_dict=ifd, s_inputs=s_inputs.float(), s_trunk=s_star, z_trunk=z_diff, pair_mask=None, x_pred_coords=xyz_b, triangle_multiplicative='torch', triangle_attention='torch', inplace_safe=inplace_safe, chunk_size=chunk_size)
        assert_finite_chunked(pl, f'conf_plddt_logits_{idx_b}')
        assert_finite_chunked(pa, f'conf_pae_logits_{idx_b}')
        assert_finite_chunked(pd, f'conf_pde_logits_{idx_b}')
        pae4 = compute_pred_side_pae_plddt_4scalars(pae_logits_b=pa, plddt_logits_b=pl, xyz_b=xyz_b, cfg=cfg, anchors=anchors)
        pif_present = bool(pae4['pred_iface_pae_present'])
        pif_mean_pae.extend(pae4['pred_iface_mean_pae'])
        pif_p25_pae.extend(pae4['pred_iface_p25_pae'])
        rp_mean_pae.extend(pae4['rna_prot_mean_pae'])
        rna_plddts.extend(pae4['rna_mean_plddt'])
        summaries_b, _ = conf.compute_full_data_and_summary(configs=cfg, pae_logits=pa, plddt_logits=pl, pde_logits=pd, contact_probs=contact, token_asym_id=chain, token_has_frame=ifd['has_frame'], atom_coordinate=xyz_b, atom_to_token_idx=ifd['atom_to_token_idx'], atom_is_polymer=1 - ifd['is_ligand'], N_recycle=n_cycle, interested_atom_mask=None, return_full_data=False, mol_id=None, elements_one_hot=None)
        for sm in summaries_b:
            rk = _fval(sm['ranking_score'])
            ptm = _fval(sm['ptm'])
            iptm = _fval(sm['iptm'])
            gpde = _fval(sm['gpde'])
            pld = _fval(sm['plddt'])
            if not all((np.isfinite(v) for v in (rk, ptm, iptm, gpde, pld))):
                raise ValueError(f'Non-finite native conf: {sm}')
            rscores.append(rk)
            ptms.append(ptm)
            iptms.append(iptm)
            gpdes.append(gpde)
            plddts.append(pld)
            all_summaries.append(sm)
        del xyz_b, pl, pa, pd
        if offload_large:
            torch.cuda.empty_cache()
    xyz_np = np.concatenate(xyz_chunks, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(xyz_np).all():
        raise ValueError('W5 strict check')
    scalar_arrays = {'ranking_scores': np.asarray(rscores, dtype=np.float64), 'ptm': np.asarray(ptms, dtype=np.float64), 'iptm': np.asarray(iptms, dtype=np.float64), 'gpde': np.asarray(gpdes, dtype=np.float64), 'plddt_mean_0_100': np.asarray(plddts, dtype=np.float64), 'pred_iface_mean_pae': np.asarray(pif_mean_pae, dtype=np.float64), 'pred_iface_p25_pae': np.asarray(pif_p25_pae, dtype=np.float64), 'rna_prot_mean_pae': np.asarray(rp_mean_pae, dtype=np.float64), 'rna_mean_plddt': np.asarray(rna_plddts, dtype=np.float64), 'pred_iface_pae_present': np.asarray(pif_present, dtype=np.bool_)}
    for k, arr in scalar_arrays.items():
        if arr.dtype != np.bool_:
            if not np.isfinite(arr).all():
                raise ValueError(f'Non-finite scalar array `{k}`!')
    return (xyz_np, scalar_arrays, all_summaries)
