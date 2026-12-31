#!/usr/bin/env python3
"""Stage 1/2/3 Unified Flagship V3 J2 Inference & Evaluation Engine (`eval_flagship_v3_j2.py`).

Production-grade FP32 deterministic evaluator strictly bridging:
  - `$HUB/phase0_full250630/unified_model_v3_j2.py` (`UnifiedFlagshipV3J2Model`, `0d1e1406...`)
  - `$HUB/phase0_full250630/rfm_v4_provider.py` (`RFMv4PriorProvider`, `d5df621e...`)
  - Node C accepted `rnet2_s_only_branch.py` (`1eac9563...`, `rnet2_drop=0.0` in eval, ZERO `z_rnet` anywhere!)
  - `$HUB/nodeA/rnet2_cache_w0_46` + `$HUB/phase0_full250630/rnet2_v4_union744` (4,549/4,549 <=1,500)
  - Unified RNA MSA (`rna_msa_index_v3_8515.json`) + future-only protein template ban (`1,399` PDBs)
  - Optional dormant/active Post-MSA `V2RNATemplateBridge` (`--enable_tbm 0|1`)
  - Loads `train_rnapro_v3_full250630_ddp.py`'s `ema_eval.pt` OR raw Protenix V1-0630 baseline (`--ckpt ""`)

Hard Scientific & Engineering Guarantees:
  1. Strict FP32 deterministic lock: `TF32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `LAYERNORM_TYPE=torch`,
     Math SDPA only, `large_token_threshold=800`, `row_chunk_prepare_cache=256`, single-owner `z_diff` offload.
  2. §32 160 B/target Predicted-Side PAE 4-Scalar Export (ZERO GT!):
     Before releasing `pae_logits` / `plddt_logits`, strictly using `pred_coords` (predicted RNA C1' to
     Protein CA `<12.0 A` contact mask) + input token/atom types, exports 4 finite `float64 [S]` scalars:
       - `pred_iface_mean_pae`
       - `pred_iface_p25_pae`
       - `rna_prot_mean_pae`
       - `rna_mean_plddt`
     plus explicit `pred_iface_pae_present` (`bool`, `False` on Pure RNA, `True` on RNP/MIXED).
  3. Primary readout is ALWAYS native un-repaired coordinates (`predictions/{tag}/{pdb}.npz`).
     Optional `--run_pure_repair 1` runs verified `physics_repair_v3_pure.py` (`local_uid`) as a strictly
     separate secondary readout under `derived_coords_pure/{tag}/` — NEVER overwrites native coordinates!
  4. Hard block against forbidden blind/sealed benchmarks (`f1`, `2025h2`, `e2026`, `sealed71`, `lockbox`,
     `mc_blindtest`, `rfam15.1`) unless explicitly authorized in a future Stage 3 release.
"""
from __future__ import annotations

import ctypes
import os
import sys

if sys.platform == "linux":
    try:
        ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)  # PR_SET_THP_DISABLE
    except Exception:
        pass

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", "/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import protenix  # noqa: E402

assert str(protenix.__file__).startswith(P3), f"FATAL: protenix imported from {protenix.__file__}, not {P3}!"

import argparse
import contextlib
import hashlib
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
SHARED = HUB / "shared_code"
NODEC_RNET = HUB / "nodeC_stage0/rnet2_s_only_unit_check"
EVAL_V3_DIR = HUB / "node4090/wave2_eval_v3"
PURE_REPAIR_DIR = HUB / "nodeA/diag_q1_le1500/q1b_physics_v3"
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
CODEX2_P346 = ROOT_LEGACY / "group_sync_20261218/work_codex2/phase0_346"

for _p in (
    str(PHASE0),
    str(NODEC_RNET),
    str(EVAL_V3_DIR),
    str(EVAL_V3_DIR / "suite"),
    str(PURE_REPAIR_DIR),
    str(SHARED),
    str(T001_CODE),
    str(V1 / "v1_core"),
    str(V1 / "v1_eval"),
    str(V2 / "core"),
    str(V2 / "dev_post_waveB/flagship_v1_0630_ddp"),
    str(P2 / "p2_core"),
    str(P2 / "p2_data"),
    str(WORK_V2),
    str(OMNI_WORK),
    str(CODEX2_P346),
):
    if _p not in sys.path:
        sys.path.append(_p)

import protenix.model.modules.primitives as _prims  # noqa: E402
import protenix.model.triangular.layers as _tri_layers  # noqa: E402
from protenix.model import sample_confidence as conf  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains, _kabsch_rmsd  # noqa: E402
from geometry_metrics import compute_c1_lddt, compute_rg_ratio, compute_rna_tm_score  # noqa: E402
from long_target_safe_eval_v3 import (  # noqa: E402
    assert_finite_chunked,
    prepare_cache_safe,
    sparse_encode_2d_context,
    sparse_prediff_refine,
    sparse_rfm_inject_block_,
)
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
import physics_repair_v3_pure as pure_rep  # noqa: E402
import prefetch_worker_v3_full250630 as pworker  # noqa: E402
from rfm_v4_provider import RFMv4PriorProvider  # noqa: E402
import rnet2_s_only_branch as rnet_s  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer, extract_o3p_covalent_and_legacy  # noqa: E402
from unified_model_v3_j2 import UnifiedFlagshipV3J2Model  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402

EVAL_ENGINE_VERSION = "flagship_v3_j2_eval_v1.0"
EXPECTED_HOST_SHA = "e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611"
DEFAULT_RNET2_OLD = HUB / "nodeA/rnet2_cache_w0_46"
DEFAULT_RNET2_DELTA = PHASE0 / "rnet2_v4_union744"
DEFAULT_RNA_MSA_IDX = PHASE0 / "stage0_shards/rna_msa_index_v3_8515.json"
GLOBAL_CUTOFF_DATE = "2025-06-30"

FORBIDDEN_RE = re.compile(
    r"(?:^|[/_\-.])(f0_dev_screen|f1_locked_confirm|f2_rank_fit|f0|f1|f2|2025h2|d_2025h2|e2026|2026_test|sealed71|lockbox|mc_blindtest|mc-blindtest|rfam15\.1|rfam_15_1)(?:$|[/_\-.])",
    re.IGNORECASE,
)


def _file_sha256(p: Optional[Path]) -> Optional[str]:
    if p is None or not Path(p).is_file():
        return None
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete=False) as tf:
        tmp = Path(tf.name)
        tf.write(text)
        tf.flush()
        os.fsync(tf.fileno())
    os.replace(tmp, path)
    return _file_sha256(path) or ""


def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp.npz", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        np.savez_compressed(tmp, **arrays)
        with tmp.open("rb") as rf:
            os.fsync(rf.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return _file_sha256(path) or ""


@contextlib.contextmanager
def _fast_host_init():
    ot, op = _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_
    _tri_layers.trunc_normal_init_ = lambda *a, **kw: None
    _prims.trunc_normal_init_ = lambda *a, **kw: None
    try:
        yield
    finally:
        _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_ = ot, op


def _o3p_stats(pred: np.ndarray, pairs: np.ndarray) -> Dict[str, Any]:
    n = int(len(pairs))
    if n == 0:
        return {"n_bonds": 0, "n_bad": 0, "bad_frac": None}
    d = np.linalg.norm(pred[pairs[:, 0]] - pred[pairs[:, 1]], axis=1)
    bad = int(((d < 1.45) | (d > 1.78)).sum())
    return {"n_bonds": n, "n_bad": bad, "bad_frac": float(bad / n)}


def extract_pred_side_anchor_indices_input_only(bio: Dict[str, Any]) -> Dict[str, Any]:
    """Strictly input-topology atom & token indices for predicted-side PAE/pLDDT scalars.

    NEVER touches `atom_array.coord` or `atom_array.is_resolved`!
    """
    ta, aa = bio["token_array"], bio["atom_array"]
    L = int(len(ta))
    A = int(len(aa))
    tok_atom_lists = ta.get_annotation("atom_indices")
    cent_idx = np.asarray(ta.get_annotation("centre_atom_index"), dtype=np.int64)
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
            if atom_names[a_i] in ("C1'", "C1*"):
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
            if atom_names[a_i] == "CA":
                ca_i = a_i
                break
        if ca_i < 0:
            ca_i = int(cent_idx[int(t_i)])
        prot_tok_list.append(int(t_i))
        prot_ca_atoms.append(ca_i)

    return {
        "n_tokens": L,
        "n_atoms": A,
        "atom_is_rna": atom_is_rna,
        "rna_tok_indices": np.asarray(rna_tok_list, dtype=np.int64),
        "rna_c1_atoms": np.asarray(rna_c1_atoms, dtype=np.int64),
        "prot_tok_indices": np.asarray(prot_tok_list, dtype=np.int64),
        "prot_ca_atoms": np.asarray(prot_ca_atoms, dtype=np.int64),
    }


@torch.no_grad()
def compute_pred_side_pae_plddt_4scalars(
    *,
    pae_logits_b: torch.Tensor,
    plddt_logits_b: torch.Tensor,
    xyz_b: torch.Tensor,
    cfg: Any,
    anchors: Dict[str, Any],
    contact_cutoff_a: float = 12.0,
) -> Dict[str, Any]:
    """Compute the §32 160 B/target predicted-side 4 scalars strictly BEFORE freeing `pae_logits`!

    ZERO GT used anywhere: contact mask is computed strictly from `xyz_b` (predicted RNA C1' to
    predicted Protein CA distances <= 12.0 A) + input-only `anchors`.
    Returns lists of length B (`float`) + `pred_iface_pae_present` (`bool`).
    """
    B = int(xyz_b.shape[0])
    # Exact official Protenix bin-center expectation formulas!
    pae_b = conf.logits_to_score(pae_logits_b, **conf.get_bin_params(cfg.loss.pae)).float()       # [B, L, L]
    plddt_b = conf.logits_to_score(plddt_logits_b, **conf.get_bin_params(cfg.loss.plddt)).float() * 100.0  # [B, A]

    rna_atom_mask = torch.from_numpy(anchors["atom_is_rna"]).to(device=plddt_b.device, dtype=torch.bool)
    rna_tok = anchors["rna_tok_indices"]
    rna_c1 = anchors["rna_c1_atoms"]
    prot_tok = anchors["prot_tok_indices"]
    prot_ca = anchors["prot_ca_atoms"]
    has_rp = (len(rna_tok) > 0) and (len(prot_tok) > 0)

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
        assert np.isfinite(r_pl), f"Non-finite rna_mean_plddt on draw {s}"
        out_rna_plddt.append(r_pl)

        if not has_rp:
            out_iface_mean.append(0.0)
            out_iface_p25.append(0.0)
            out_rp_mean.append(0.0)
            continue

        # Symmetric RNA <-> Protein cross-entity PAE block [L_rna, L_prot]
        pae_r2p = pae_b[s].index_select(0, rna_tok_t).index_select(1, prot_tok_t)
        pae_p2r = pae_b[s].index_select(0, prot_tok_t).index_select(1, rna_tok_t).transpose(0, 1)
        pae_rp = 0.5 * (pae_r2p + pae_p2r)
        rp_mean = float(pae_rp.mean().item())

        # Predicted-side C1' <-> CA distance matrix strictly from xyz_b[s] (ZERO GT!)
        r_pts = xyz_b[s].index_select(0, rna_c1_t).float()
        p_pts = xyz_b[s].index_select(0, prot_ca_t).float()
        d_rp = torch.cdist(r_pts, p_pts, compute_mode="donot_use_mm_for_euclid_dist")
        mask12 = d_rp <= float(contact_cutoff_a)
        if bool(mask12.any().item()):
            vals = pae_rp[mask12].detach().cpu().numpy().astype(np.float64)
        else:
            # Smooth finite fallback when predicted draw has >12A RNA-protein separation: top-32 closest pairs
            k = min(32, int(d_rp.numel()))
            flat_idx = torch.topk(d_rp.reshape(-1), k=k, largest=False).indices
            vals = pae_rp.reshape(-1).index_select(0, flat_idx).detach().cpu().numpy().astype(np.float64)

        if_mean = float(np.mean(vals))
        if_p25 = float(np.percentile(vals, 25))
        assert np.isfinite(rp_mean) and np.isfinite(if_mean) and np.isfinite(if_p25)
        out_iface_mean.append(if_mean)
        out_iface_p25.append(if_p25)
        out_rp_mean.append(rp_mean)

    del pae_b, plddt_b
    return {
        "pred_iface_mean_pae": out_iface_mean,
        "pred_iface_p25_pae": out_iface_p25,
        "rna_prot_mean_pae": out_rp_mean,
        "rna_mean_plddt": out_rna_plddt,
        "pred_iface_pae_present": bool(has_rp),
    }


@torch.no_grad()
def forward_trunk_j2_long_safe(
    model: UnifiedFlagshipV3J2Model,
    ifd_cpu: Dict[str, Any],
    rna_tok_cpu: torch.Tensor,
    chain_cpu: torch.Tensor,
    cond_cpu: Optional[Dict[str, Any]],
    rnet2_cpu: Optional[Dict[str, Any]],
    *,
    has_protein_context: bool,
    n_cycle: int,
    depth_feat: float,
    enable_tbm: bool,
    msa_tape: Optional[Any],
    device: torch.device,
    chunk_size: Optional[int],
    large_token_threshold: int = 800,
    verbose: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any], Dict[str, Any], torch.Tensor, Dict[str, Any]]:
    """Memory-safe FP32 deterministic trunk forward matching `UnifiedFlagshipV3J2Model.forward_trunk` bit-for-bit!

    Supports:
      - L308 S-only `RNet2SOnlyBranch` injection (ZERO `z_rnet` anywhere!)
      - Conditional Post-MSA `V2RNATemplateBridge` FP32 write-back (when `enable_tbm=True` and `rna_tpl_has`)
      - Sparse `RFMcoFold-v4` 2D adapter + `PreDiffusionRNAPairRefiner`
      - Safe CPU offloading when `L > large_token_threshold` (`800` on 24GB 4090)
    """
    host = model.host
    base = model.base
    L = int(ifd_cpu["token_bonds"].shape[0])
    offload_large = L > int(large_token_threshold)
    inplace_safe = offload_large

    tpl_cpu: Dict[str, torch.Tensor] = {}
    ifd_dev_in: Dict[str, Any] = {}
    for k, v in ifd_cpu.items():
        if k == "bond_mask":
            continue
        if offload_large and k.startswith("template_"):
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
    ctx: Dict[str, Any] = {"has_2d": False, "has_inter": 0.0, "g": g, "h_rfm": None, "sparse_rfm": None}
    if base.use_rfm_branch and cond_cpu is not None and bool(cond_cpu.get("rna_2d_available", False)):
        if cond_cpu.get("rfm_pair") is not None and cond_cpu.get("rfm_valid") is not None:
            if bool((cond_cpu["rfm_valid"] > 0.5).any().item()):
                enc = sparse_encode_2d_context(base.adapter, rna_tok, cond_cpu, large_token_threshold=large_token_threshold)
                if enc.get("h_rfm") is not None or enc.get("sparse_rfm") is not None:
                    pair = rna_tok[:, None] & rna_tok[None, :]
                    inter = bool((pair & (chain[:, None] != chain[None, :])).any().item())
                    ctx = {**enc, "has_inter": float(inter), "has_2d": True, "g": g}
                    has_2d = True

    # Physically S-only RNet2 pack (explicitly asserts ZERO z_rnet key!)
    packed_rnet2 = None
    if rnet2_cpu is not None:
        assert "z_rnet" not in rnet2_cpu and "z_mask" not in rnet2_cpu, "HARD BLOCK: Forbidden z_rnet key in S-only pack!"
    if model.use_rnet2_s_only and rnet2_cpu is not None and bool(rnet2_cpu.get("has_rnet2", False)):
        packed_rnet2 = {
            "s_rnet": rnet2_cpu["s_rnet"].to(device, non_blocking=False),
            "s_mask": rnet2_cpu["s_mask"].to(device, non_blocking=False),
        }

    s_inputs = host.input_embedder(ifd, inplace_safe=False, chunk_size=chunk_size)
    s_init = host.linear_no_bias_sinit(s_inputs)
    z_init = (
        host.linear_no_bias_zinit1(s_init)[..., None, :]
        + host.linear_no_bias_zinit2(s_init)[..., None, :, :]
    )
    z_init = z_init + host.relative_position_encoding(ifd["relp"])
    z_init = z_init + host.linear_no_bias_token_bond(ifd["token_bonds"].unsqueeze(dim=-1))

    if offload_large:
        relp_store = ifd.pop("relp").cpu()
        z_init_store = z_init.cpu()
        del z_init
        torch.cuda.empty_cache()
    else:
        relp_store = ifd["relp"]
        z_init_store = z_init

    s = torch.zeros_like(s_init)
    z = torch.zeros((L, L, int(z_init_store.shape[-1])), dtype=s_init.dtype, device=device)

    prep_blocks = host.pairformer_stack._prep_blocks(
        pair_mask=None,
        triangle_multiplicative="torch",
        triangle_attention="torch",
        inplace_safe=inplace_safe,
        chunk_size=chunk_size,
    )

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
            dt = host.template_embedder(
                ifd, z, triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=inplace_safe, chunk_size=chunk_size,
            )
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

        # L308 S-only RibonanzaNet2 residual injection (after template_embedder, before msa_module!)
        if model.use_rnet2_s_only:
            s = model.rnet2_s_branch(
                s,
                packed_rnet2,
                cycle=c,
                layer="L308",
                audit=rnet2_audit,
                max_ratio=model.rnet2_max_rms_ratio,
            )

        need_tbm_this_cycle = bool(enable_tbm and (model.tbm_bridge is not None) and bool(ifd.get("rna_tpl_has", False)))
        z_pre_msa = z.clone() if need_tbm_this_cycle else None

        msa_ctx = msa_tape.intercept_cycle(c) if msa_tape is not None else contextlib.nullcontext()
        with msa_ctx:
            z = host.msa_module(
                ifd, z, s_inputs, pair_mask=None,
                triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=inplace_safe, chunk_size=chunk_size,
            )

        # Post-MSA conditional V2RNATemplateBridge FP32 write-back (strictly dormant when enable_tbm=False!)
        if need_tbm_this_cycle and z_pre_msa is not None:
            delta_tbm = model.tbm_bridge.compute_delta_fp32(
                host.template_embedder,
                ifd,
                z_pre_msa,
                z,
                g_ctx=ctx["g"],
                n_cycle=int(n_cycle),
                depth_feat=float(depth_feat),
            )
            del z_pre_msa
            if delta_tbm is not None:
                z = (z.float() + delta_tbm).to(z.dtype)
                tbm_applied = True
        elif z_pre_msa is not None:
            del z_pre_msa

        scales = base.adapter.cycle_scales(c, int(n_cycle), float(ctx["has_inter"]), device, depth_feat=float(depth_feat)) if has_2d else None
        for g_idx in range(12):
            b_start = g_idx * 4
            if has_2d:
                if offload_large:
                    sparse_rfm_inject_block_(base.adapter, ctx, b_start, ctx["g"] * scales[g_idx], z)
                elif b_start in base.adapter._rfm_slot:
                    slot = base.adapter._rfm_slot[b_start]
                    delta = base.adapter.rfm_head_blocks[slot](ctx["h_rfm"]) * ctx["g2"]
                    z = z + (ctx["g"] * scales[g_idx]).to(dtype=z.dtype) * delta.to(dtype=z.dtype)
                    del delta
            for blk in prep_blocks[b_start : b_start + 4]:
                s, z = blk(s, z)

        s_max = assert_finite_chunked(s, f"trunk_cycle_{c+1}_s")
        z_max = assert_finite_chunked(z, f"trunk_cycle_{c+1}_z")
        if verbose and offload_large:
            print(f"  [j2_safe trunk cyc {c+1}/{n_cycle}] L={L} s_max={s_max:.2f} z_max={z_max:.2f}", flush=True)

    del tpl_cpu, packed_rnet2
    if base.use_rfm_branch and has_2d:
        if offload_large:
            z = sparse_prediff_refine(base.prediff, z, rna_tok, ctx, inplace=True)
        else:
            z = base.refine_pair(z, rna_tok, ctx)
        assert_finite_chunked(z, "post_prediff_z_diff")

    trunk_diag = {
        "has_2d": has_2d,
        "rnet2_s_applied": bool(model.use_rnet2_s_only and rnet2_cpu is not None and bool(rnet2_cpu.get("has_rnet2", False))),
        "rnet2_z_allocated": False,
        "tbm_applied": tbm_applied,
        "rnet2_cycle_audit": rnet2_audit,
    }
    return s_inputs.float(), s.float(), z.float(), ifd, ctx, relp_store, trunk_diag


@torch.no_grad()
def run_diffusion_and_confidence_with_pae4(
    *,
    host: Any,
    cfg: Any,
    ifd: Dict[str, Any],
    relp_store: torch.Tensor,
    s_inputs: torch.Tensor,
    s_star: torch.Tensor,
    z_diff_owner: List[torch.Tensor],
    anchors: Dict[str, Any],
    schedule: torch.Tensor,
    diff_tape: Any,
    n_sample: int,
    n_cycle: int,
    chunk_size: Optional[int],
    large_token_threshold: int = 800,
    row_chunk_prepare_cache: int = 256,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """Memory-safe FP32 diffusion + confidence head WITH §32 160 B/target predicted-side 4 PAE/pLDDT scalars!"""
    if not isinstance(z_diff_owner, list) or len(z_diff_owner) != 1:
        raise ValueError("z_diff_owner must hand off exactly one tensor")
    z_diff = z_diff_owner.pop()
    device = z_diff.device
    L = int(z_diff.shape[-2])
    offload_large = L > int(large_token_threshold)
    inplace_safe = offload_large
    draw_bs = 1 if offload_large else int(n_sample)
    chain = ifd["asym_id"]

    contact = conf.compute_contact_prob(
        distogram_logits=host.distogram_head(z_diff),
        **conf.get_bin_params(cfg.loss.distogram),
    )
    assert_finite_chunked(contact, "contact_probs")

    pair_z = prepare_cache_safe(
        host.diffusion_module.diffusion_conditioning,
        relp_store,
        z_diff,
        inplace_safe=inplace_safe,
        row_chunk=row_chunk_prepare_cache,
        large_token_threshold=large_token_threshold,
    )
    assert_finite_chunked(pair_z, "diffusion_pair_z")

    ifd["relp"] = None if offload_large else relp_store
    if offload_large:
        del relp_store
        torch.cuda.empty_cache()

    p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
        ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
        ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
        atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
        pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=inplace_safe,
    )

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
        stape = diff_tape if (d0 == 0 and d1 == int(n_sample)) else _SlicedTape(diff_tape, d0, d1)
        xyz_b = sample_diffusion_taped(host, ifd, s_inputs.float(), s_star, pair_z, p_lm, c_l, schedule, stape)
        assert_finite_chunked(xyz_b, f"diffusion_xyz_draw_{d0}_{d1}")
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
        pl, pa, pd, _ = host.run_confidence_head(
            input_feature_dict=ifd, s_inputs=s_inputs.float(), s_trunk=s_star, z_trunk=z_diff,
            pair_mask=None, x_pred_coords=xyz_b, triangle_multiplicative="torch", triangle_attention="torch",
            inplace_safe=inplace_safe, chunk_size=chunk_size,
        )
        assert_finite_chunked(pl, f"conf_plddt_logits_{idx_b}")
        assert_finite_chunked(pa, f"conf_pae_logits_{idx_b}")
        assert_finite_chunked(pd, f"conf_pde_logits_{idx_b}")

        # §32 Predicted-Side 4-Scalar Export BEFORE releasing `pa` and `pl` (ZERO GT!)
        pae4 = compute_pred_side_pae_plddt_4scalars(
            pae_logits_b=pa,
            plddt_logits_b=pl,
            xyz_b=xyz_b,
            cfg=cfg,
            anchors=anchors,
        )
        pif_present = bool(pae4["pred_iface_pae_present"])
        pif_mean_pae.extend(pae4["pred_iface_mean_pae"])
        pif_p25_pae.extend(pae4["pred_iface_p25_pae"])
        rp_mean_pae.extend(pae4["rna_prot_mean_pae"])
        rna_plddts.extend(pae4["rna_mean_plddt"])

        summaries_b, _ = conf.compute_full_data_and_summary(
            configs=cfg, pae_logits=pa, plddt_logits=pl, pde_logits=pd, contact_probs=contact,
            token_asym_id=chain, token_has_frame=ifd["has_frame"], atom_coordinate=xyz_b,
            atom_to_token_idx=ifd["atom_to_token_idx"], atom_is_polymer=1 - ifd["is_ligand"],
            N_recycle=n_cycle, interested_atom_mask=None, return_full_data=False,
            mol_id=None, elements_one_hot=None,
        )
        for sm in summaries_b:
            rk = _fval(sm["ranking_score"])
            ptm = _fval(sm["ptm"])
            iptm = _fval(sm["iptm"])
            gpde = _fval(sm["gpde"])
            pld = _fval(sm["plddt"])
            assert all(np.isfinite(v) for v in (rk, ptm, iptm, gpde, pld)), f"Non-finite native conf: {sm}"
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
    assert np.isfinite(xyz_np).all()
    scalar_arrays = {
        "ranking_scores": np.asarray(rscores, dtype=np.float64),
        "ptm": np.asarray(ptms, dtype=np.float64),
        "iptm": np.asarray(iptms, dtype=np.float64),
        "gpde": np.asarray(gpdes, dtype=np.float64),
        "plddt_mean_0_100": np.asarray(plddts, dtype=np.float64),
        "pred_iface_mean_pae": np.asarray(pif_mean_pae, dtype=np.float64),
        "pred_iface_p25_pae": np.asarray(pif_p25_pae, dtype=np.float64),
        "rna_prot_mean_pae": np.asarray(rp_mean_pae, dtype=np.float64),
        "rna_mean_plddt": np.asarray(rna_plddts, dtype=np.float64),
        "pred_iface_pae_present": np.asarray(pif_present, dtype=np.bool_),
    }
    for k, arr in scalar_arrays.items():
        if arr.dtype != np.bool_:
            assert np.isfinite(arr).all(), f"Non-finite scalar array `{k}`!"
    return xyz_np, scalar_arrays, all_summaries


def build_flagship_j2_model(
    *,
    ckpt_path: Optional[Path],
    device: torch.device,
    use_rfm: bool,
    use_rnet2: bool,
    prebuild_tbm: bool,
    n_cycle: int = 10,
    n_sample: int = 5,
    n_step: int = 200,
    init_seed: int = 20261230,
) -> Tuple[UnifiedFlagshipV3J2Model, Any, Dict[str, Any]]:
    """Load frozen Protenix V1-0630 host + wrap in `UnifiedFlagshipV3J2Model` + load optional `ema_eval.pt`."""
    enforce_fp32_no_tf32()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    with _fast_host_init():
        host, cfg, host_sha = load_frozen_protenix_host(
            "protenix_base_20250630_v1.0.0",
            device,
            n_cycle=int(n_cycle),
            n_sample=int(n_sample),
            n_step=int(n_step),
        )
    assert host_sha == EXPECTED_HOST_SHA, f"Host SHA mismatch: {host_sha} != {EXPECTED_HOST_SHA}"
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True

    ckpt_step = 0
    ckpt_sha = f"RAW_HOST_ONLY:{EXPECTED_HOST_SHA}"
    arm_label = "raw_v1_0630_host" if (not use_rfm and not use_rnet2) else "step0_j2_init"
    ck_loaded = None

    if ckpt_path is not None and str(ckpt_path).strip():
        cp = Path(ckpt_path)
        assert cp.is_file(), f"Missing checkpoint: {cp}"
        ckpt_sha = _file_sha256(cp) or ""
        ck_loaded = torch.load(cp, map_location="cpu", weights_only=True)
        ckpt_step = int(ck_loaded.get("step", 0))
        ccfg = ck_loaded.get("contract", {}).get("config", {})
        if "use_rfm" in ccfg:
            use_rfm = bool(ccfg["use_rfm"])
        if "use_rnet2" in ccfg:
            use_rnet2 = bool(ccfg["use_rnet2"])
        if "prebuild_tbm" in ccfg:
            prebuild_tbm = bool(ccfg["prebuild_tbm"])
        arm_label = str(ccfg.get("arm", f"j2_ema_step{ckpt_step}"))

    model = UnifiedFlagshipV3J2Model(
        host,
        use_rfm_branch=use_rfm,
        use_rnet2_s_only=use_rnet2,
        prebuild_tbm_bridge=prebuild_tbm,
        prediff_blocks=2,
        init_seed=init_seed,
    ).to(device)

    if ck_loaded is not None:
        ema_sd = ck_loaded["ema"] if "ema" in ck_loaded else ck_loaded
        model.load_trainable_state_dict(ema_sd)
        if "frozen_sha256" in ck_loaded:
            assert str(ck_loaded["frozen_sha256"]) == str(model.frozen_sha256), "Frozen host SHA mismatch vs ckpt!"
    model.set_eval_mode()
    assert model.verify_frozen_intact()

    meta = {
        "eval_engine_version": EVAL_ENGINE_VERSION,
        "arm_label": arm_label,
        "host_sha256": host_sha,
        "ckpt_path": str(ckpt_path) if ckpt_path else None,
        "ckpt_sha256": ckpt_sha,
        "ckpt_step": ckpt_step,
        "use_rfm": bool(use_rfm),
        "use_rnet2_s_only": bool(use_rnet2),
        "prebuild_tbm": bool(prebuild_tbm),
        "diagnostics": model.checkpoint_diagnostics(),
    }
    return model, cfg, meta


def infer_and_optionally_score_panel(
    panel: List[Dict[str, Any]],
    *,
    model: UnifiedFlagshipV3J2Model,
    cfg: Any,
    model_meta: Dict[str, Any],
    out_dir: Path,
    tag: str,
    seed_prefix: str,
    device: torch.device,
    n_cycle: int = 10,
    n_sample: int = 5,
    n_step: int = 200,
    enable_rna_msa: bool = True,
    rna_msa_index_json: Path = DEFAULT_RNA_MSA_IDX,
    rfm_provider: Optional[RFMv4PriorProvider] = None,
    rnet2_provider: Optional[rnet_s.RNet2CacheProvider] = None,
    tbm_provider: Optional[Any] = None,
    tbm_attach: Optional[Any] = None,
    enable_tbm: bool = False,
    run_pure_repair: bool = False,
    score_gt: bool = False,
    large_token_threshold: int = 800,
    row_chunk_prepare_cache: int = 256,
) -> Dict[str, Any]:
    """Run deterministic FP32 inference (primary native readout + optional pure-repair secondary + optional GT scoring)."""
    banned, ban_sha = pworker.load_ban_future_250630()
    feat = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider if model.use_rfm_branch else None,
        banned_template_pdbs=banned,
        rna_msa_index_json=rna_msa_index_json if enable_rna_msa else None,
        rna_msa_raw_dir=(RT / "rna_msa/msas") if enable_rna_msa else None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=enable_rna_msa,
        rna_msa_drop_prob=0.0,
        rfm_drop_prob=0.0,
        rfm_corrupt_prob=0.0,
        stage="eval",
        ref_pos_augment=False,
        global_cutoff_date=GLOBAL_CUTOFF_DATE,
    )

    pred_dir = out_dir / "predictions" / tag
    pred_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = out_dir / "derived_coords_pure" / tag if run_pure_repair else None
    if rep_dir is not None:
        rep_dir.mkdir(parents=True, exist_ok=True)

    schedule = model.host.inference_noise_scheduler(N_step=int(n_step), device=device, dtype=torch.float32)
    records: List[Dict[str, Any]] = []

    for row in panel:
        t0 = time.perf_counter()
        pdb = str(row["pdb_id"]).lower()
        dom = str(row["domain"]).upper()
        pkl_p = Path(row["bioassembly_pkl"])
        rd = str(row.get("release_date", ""))
        if rd:
            assert rd <= GLOBAL_CUTOFF_DATE, f"Cutoff violation on {pdb}: {rd}"

        bio = feat.load_bioassembly(pkl_p)
        anchors = extract_pred_side_anchor_indices_input_only(bio)

        slot_tag = f"{seed_prefix}|{pdb}"
        samp = feat.build_sample(
            bio,
            domain=dom,
            crop_size=100000,
            full_max_tokens=100000,
            slot_seed_tag=slot_tag,
            training=False,
            rnp_interface_safe_crop=False,
            force_rna_msa=bool(enable_rna_msa),
            include_gt_labels=False,
        )
        ifd_cpu = dict(samp["input_feature_dict"])
        ifd_cpu.pop("bond_mask", None)
        L = int(len(ifd_cpu["token_index"]))
        n_atoms = int(len(ifd_cpu["ref_pos"]))

        # S-only RibonanzaNet2 condition (rnet2_drop=0.0 in eval, ZERO z_rnet!)
        rnet2_cpu = None
        if model.use_rnet2_s_only and rnet2_provider is not None:
            ta, aa = bio["token_array"], bio["atom_array"]
            centres = aa[ta.get_annotation("centre_atom_index")]
            rnet2_cpu = rnet2_provider.align(
                bio.get("sequences", {}),
                centres.is_rna.astype(bool),
                centres.asym_id_int,
                centres.label_entity_id,
                getattr(centres, "label_seq_id", None),
                dropped=False,
            )

        # Optional Post-MSA RNA TBM (dormant unless enable_tbm=True & provider supplied!)
        if enable_tbm and tbm_provider is not None and tbm_attach is not None and dom == "RNA":
            from v2_bridge import _extract_c1p_center_mask
            ta, aa = bio["token_array"], bio["atom_array"]
            c1_idx, c1_mask = _extract_c1p_center_mask(ta, aa)
            tbm_attach(
                tbm_provider,
                pdb,
                bio,
                ta,
                aa,
                ifd_cpu,
                c1_idx=c1_idx,
                c1_mask=c1_mask,
                training=False,
            )

        rna_tok_cpu = extract_rna_token_mask(ifd_cpu, L)
        chain_cpu = ifd_cpu["asym_id"]
        has_prot = bool(samp["orig_has_protein"])
        msa_key = f"{seed_prefix}|{pdb}|RNA_MSA_{'ON' if enable_rna_msa else 'OFF'}"
        diff_key = f"{seed_prefix}|{pdb}"
        msa_tape = MSADrawTape(len(ifd_cpu["msa"]), int(n_cycle), msa_key, 16384, 1)
        diff_tape = DiffusionTape(int(n_sample), n_atoms, int(n_step), diff_key)

        torch.cuda.reset_peak_memory_stats(device)
        chunk_sz = 4 if L > 2000 else (32 if L > 1000 else (128 if L > 640 else None))
        with torch.autocast(device_type="cuda", enabled=False):
            s_inputs, s_star, z_diff, ifd_dev, _ctx, relp_store, trunk_diag = forward_trunk_j2_long_safe(
                model,
                ifd_cpu,
                rna_tok_cpu,
                chain_cpu,
                samp["cond_2d"],
                rnet2_cpu,
                has_protein_context=has_prot,
                n_cycle=int(n_cycle),
                depth_feat=float(samp["depth_feat"]),
                enable_tbm=bool(enable_tbm),
                msa_tape=msa_tape,
                device=device,
                chunk_size=chunk_sz,
                large_token_threshold=int(large_token_threshold),
            )
            z_diff_owner = [z_diff]
            del z_diff
            xyz_np, scalars, _summaries = run_diffusion_and_confidence_with_pae4(
                host=model.host,
                cfg=cfg,
                ifd=ifd_dev,
                relp_store=relp_store,
                s_inputs=s_inputs,
                s_star=s_star,
                z_diff_owner=z_diff_owner,
                anchors=anchors,
                schedule=schedule,
                diff_tape=diff_tape,
                n_sample=int(n_sample),
                n_cycle=int(n_cycle),
                chunk_size=chunk_sz,
                large_token_threshold=int(large_token_threshold),
                row_chunk_prepare_cache=int(row_chunk_prepare_cache),
            )
        peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        del s_inputs, s_star, ifd_dev, relp_store
        torch.cuda.empty_cache()

        # Save primary native readout (strictly never overwritten by secondary pure repair!)
        npz_p = pred_dir / f"{pdb}.npz"
        npz_sha = _atomic_save_npz(npz_p, pred_coords=xyz_np, **scalars)
        win_idx = int(np.argmax(scalars["ranking_scores"]))

        rec: Dict[str, Any] = {
            "pdb_id": pdb,
            "domain": dom,
            "n_tokens": L,
            "n_atoms": n_atoms,
            "pred_npz": str(npz_p),
            "pred_npz_sha256": npz_sha,
            "top1_idx": win_idx,
            "native_scalars": {
                k: (bool(v.item()) if v.dtype == np.bool_ else [round(float(x), 6) for x in v.tolist()])
                for k, v in scalars.items()
            },
            "trunk_diag": {
                "has_2d": trunk_diag["has_2d"],
                "rnet2_s_applied": trunk_diag["rnet2_s_applied"],
                "rnet2_z_allocated": trunk_diag["rnet2_z_allocated"],
                "tbm_applied": trunk_diag["tbm_applied"],
            },
            "peak_vram_gib": peak_gib,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

        # Optional secondary readout: physics_repair_v3_pure (strictly separate directory!)
        if run_pure_repair and rep_dir is not None:
            t_rep0 = time.perf_counter()
            topo_pure = pure_rep.extract_input_repair_topology_from_atom_array(bio["atom_array"])
            xyz_rep, rep_auds = pure_rep.repair_coords_v3_pure(xyz_np, topo_pure, mode="local_uid")
            rep_npz = rep_dir / f"{pdb}_pure_repair.npz"
            rep_npz_sha = _atomic_save_npz(rep_npz, pred_coords=xyz_rep, **scalars)
            rep_aud_p = rep_dir / f"{pdb}_pure_repair_audit.json"
            _atomic_write_json(rep_aud_p, {"pdb_id": pdb, "mode": "local_uid", "draws": rep_auds})
            rec["pure_repair_secondary"] = {
                "mode": "local_uid",
                "repaired_npz": str(rep_npz),
                "repaired_npz_sha256": rep_npz_sha,
                "audit_json": str(rep_aud_p),
                "n_draws_rolled_back": sum(int(bool(a["rolled_back_applied"])) for a in rep_auds),
                "nb_clash_20_before_sum": sum(int(a["nb_clash_20_before"]) for a in rep_auds),
                "nb_clash_20_after_sum": sum(int(a["nb_clash_20_after"]) for a in rep_auds),
                "chiral_flips_sum": sum(int(a["chiral_flips"]) for a in rep_auds),
                "elapsed_s": round(time.perf_counter() - t_rep0, 2),
            }

        # Optional GT scoring (ONLY for authorized dev/smoke splits, NEVER on blind sets!)
        if score_gt:
            ta, aa = bio["token_array"], bio["atom_array"]
            from p2_assembly_dataset import Featurizer
            ft = Featurizer(cropped_token_array=ta, cropped_atom_array=aa, ref_pos_augment=False, lig_atom_rename=False)
            ifd_gt = ft.get_all_input_features()
            labels = ft.get_labels()
            o3p_info = extract_o3p_covalent_and_legacy(ta, aa, training=False)

            def _np(x):
                return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

            gt_c = _np(labels["coordinate"]).astype(np.float32)
            gt_m = _np(labels["coordinate_mask"]).astype(np.float32) > 0.5
            is_rna = _np(ifd_gt["is_rna"]).astype(bool)
            is_prot = _np(ifd_gt["is_protein"]).astype(bool)
            is_nuc = is_rna | _np(ifd_gt["is_dna"]).astype(bool)
            a2t = _np(ifd_gt["atom_to_token_idx"]).astype(np.int64)
            ch = _np(ifd_gt["asym_id"]).astype(np.int64)[a2t]
            cov_o3p = o3p_info["covalent_o3p_pairs"].numpy()
            leg_o3p = o3p_info["legacy_o3p_pairs"].numpy()
            c1_idx = np.asarray(o3p_info["atom_indices"]["C1p"], dtype=np.int64)
            c1_valid = c1_idx[(c1_idx >= 0) & gt_m[np.maximum(c1_idx, 0)]]

            def _score_xyz(arr: np.ndarray) -> List[Dict[str, Any]]:
                out_s = []
                for s_i in range(int(n_sample)):
                    dm = _compute_lddt_domains(arr[s_i], gt_c, gt_m, is_rna, is_prot, is_nuc)
                    gm = _clash_and_o3p(arr[s_i], gt_m, a2t, ch, leg_o3p)
                    oc = _o3p_stats(arr[s_i], cov_o3p)
                    rmsd = _kabsch_rmsd(arr[s_i][c1_valid], gt_c[c1_valid]) if len(c1_valid) >= 3 else None
                    c1_l = compute_c1_lddt(arr[s_i][c1_valid], gt_c[c1_valid]) if len(c1_valid) >= 3 else None
                    out_s.append({
                        "draw_id": s_i,
                        "ranking_score": float(scalars["ranking_scores"][s_i]),
                        **dm,
                        "rna_c1_rmsd": rmsd,
                        "c1_lddt": c1_l,
                        "clash_lt2_per_atom": gm["clash_lt2_per_atom"],
                        "o3p_covalent_bad_frac": oc["bad_frac"],
                    })
                return out_s

            rec["gt_native_samples"] = _score_xyz(xyz_np)
            rec["gt_native_top1"] = rec["gt_native_samples"][win_idx]
            if run_pure_repair and rep_dir is not None:
                with np.load(rep_dir / f"{pdb}_pure_repair.npz", allow_pickle=False) as zr:
                    rec["gt_pure_repair_samples"] = _score_xyz(zr["pred_coords"])
                    rec["gt_pure_repair_top1"] = rec["gt_pure_repair_samples"][win_idx]

        records.append(rec)
        print(
            f"[EVAL-J2 {tag}] {pdb} ({dom} L={L}) vram={peak_gib:.2f}GiB {rec['elapsed_s']:.1f}s "
            f"rnet2_s={trunk_diag['rnet2_s_applied']} rfm={trunk_diag['has_2d']} "
            f"pif_pae_pres={scalars['pred_iface_pae_present'].item()}",
            flush=True,
        )

    out_summary = {
        "eval_engine_version": EVAL_ENGINE_VERSION,
        "tag": tag,
        "ban_future_250630_sha256": ban_sha,
        "model_meta": model_meta,
        "n_targets": len(records),
        "n_sample": int(n_sample),
        "n_cycle": int(n_cycle),
        "n_step": int(n_step),
        "large_token_threshold": int(large_token_threshold),
        "run_pure_repair": bool(run_pure_repair),
        "records": records,
    }
    _atomic_write_json(out_dir / f"{tag}_summary.json", out_summary)
    return out_summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=str, default="", help="Path to Stage-1 ema_eval.pt (empty for raw host / step-0).")
    ap.add_argument("--use_rfm", type=int, default=1)
    ap.add_argument("--use_rnet2", type=int, default=1)
    ap.add_argument("--enable_tbm", type=int, default=0)
    ap.add_argument("--enable_rna_msa", type=int, default=1)
    ap.add_argument("--rfm_v4_bindings", type=Path, default=None)
    ap.add_argument("--rfm_v4_mode", choices=["eval_full", "train_oof"], default="eval_full")
    ap.add_argument("--rfm_v4_folds", type=Path, default=None)
    ap.add_argument("--rnet2_old_dir", type=Path, default=DEFAULT_RNET2_OLD)
    ap.add_argument("--rnet2_delta_dir", type=Path, default=DEFAULT_RNET2_DELTA)
    ap.add_argument("--rna_msa_index", type=Path, default=DEFAULT_RNA_MSA_IDX)
    ap.add_argument("--run_pure_repair", type=int, default=0)
    ap.add_argument("--score_gt", type=int, default=0)
    ap.add_argument("--allow_formal_split", type=int, default=0, help="Must stay 0 on dev/smoke runs.")
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_sample", type=int, default=5)
    ap.add_argument("--n_step", type=int, default=200)
    ap.add_argument("--large_token_threshold", type=int, default=800)
    ap.add_argument("--seed_prefix", type=str, default="FLAGSHIP_V3_J2")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args(argv)

    if not bool(args.allow_formal_split) and FORBIDDEN_RE.search(str(args.panel)):
        raise ValueError(f"HARD BLOCK: Forbidden panel path `{args.panel}`!")

    panel = [json.loads(l) for l in args.panel.open("r", encoding="utf-8") if l.strip()]
    device = torch.device(args.device)
    model, cfg, model_meta = build_flagship_j2_model(
        ckpt_path=Path(args.ckpt) if args.ckpt else None,
        device=device,
        use_rfm=bool(args.use_rfm),
        use_rnet2=bool(args.use_rnet2),
        prebuild_tbm=True,
        n_cycle=args.n_cycle,
        n_sample=args.n_sample,
        n_step=args.n_step,
    )
    rfm_prov = None
    if model.use_rfm_branch and args.rfm_v4_bindings is not None:
        rfm_prov = RFMv4PriorProvider(
            mode=args.rfm_v4_mode,
            bindings_json=args.rfm_v4_bindings,
            folds_jsonl=args.rfm_v4_folds,
        )
    rnet2_prov = None
    if model.use_rnet2_s_only:
        rnet2_prov = rnet_s.RNet2CacheProvider(args.rnet2_old_dir, args.rnet2_delta_dir)

    infer_and_optionally_score_panel(
        panel,
        model=model,
        cfg=cfg,
        model_meta=model_meta,
        out_dir=args.out_dir,
        tag=args.tag,
        seed_prefix=args.seed_prefix,
        device=device,
        n_cycle=args.n_cycle,
        n_sample=args.n_sample,
        n_step=args.n_step,
        enable_rna_msa=bool(args.enable_rna_msa),
        rna_msa_index_json=args.rna_msa_index,
        rfm_provider=rfm_prov,
        rnet2_provider=rnet2_prov,
        enable_tbm=bool(args.enable_tbm),
        run_pure_repair=bool(args.run_pure_repair),
        score_gt=bool(args.score_gt),
        large_token_threshold=args.large_token_threshold,
    )


if __name__ == "__main__":
    main()
