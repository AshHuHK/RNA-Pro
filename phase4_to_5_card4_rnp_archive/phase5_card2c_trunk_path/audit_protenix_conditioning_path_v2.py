#!/usr/bin/env python3
"""Phase 5 Card #2C Stage-0 v2: Deterministic Zero-GPU CPU Synthetic Audit of Protenix-v2 Conditioning Path.

Preserves v1 (`4ad23261...`, `ee8536d6...`) strictly unmodified.
Fixes EVERY item identified in Codex #1 §97:
  1. Controls Python `random`, `numpy.random` (used internally by `scipy.stats.truncnorm.rvs` in
     `protenix/model/triangular/layers.py:62-72`), and `torch` RNGs; builds Stage B by deepcopying
     Stage A before overriding ONLY the exact identically-zero parameters, asserting `set(diff_keys) == set(overridden)`.
  2. Verified byte-identical cross-process determinism across independent `nobody` subprocesses.
  3. Replaces ALL literal 0.0 values with computed tensor diffs + explicit assertions; tests ALL 4
     cached/uncached `DiffusionModule` forward combinations (`(pc, p_lm/c_l)`, `(None, None)`,
     `(pc, None)`, `(None, p_lm/c_l)`); computes `ALL_STAGE0_AUDIT_TESTS_PASSED` dynamically from gates.
  4. Validates `shapes_dtypes["zz"]` and missing/wrong-type `shapes_dtypes` entries (rejecting
     `shape=[-1]` tamper); enforces verified-bundle consumption in `run_denoiser_verified(...)`.
  5. Adds synthetic opposite-order selector-isolation test in Test 8 verifying `primary_selected_idx`
     stays pinned to `Base_U Fixed-Top1` even when `steered_zz` scores flip top rank `0 -> 1`, while
     explicitly marking component-level vs `engine.native_rank` end-to-end boundary.

Strict Scope: CPU-only, zero checkpoint weights, zero real targets, zero multi-step sampling,
zero GPU, zero cross-model, zero reference eval, zero Stage-2 / sealed `late`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import biotite
import biotite.structure as struc
import numpy as np
import scipy
import torch
import torch.nn as nn

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
C2C = ROOT / "RFM_rnp_exec" / "phase5_card2c_trunk_path"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

from protenix.data.core.parser import AddAtomArrayAnnot
from protenix.model import sample_confidence
from protenix.model.modules.confidence import ConfidenceHead
from protenix.model.modules.diffusion import DiffusionModule
from protenix.model.modules.embedders import RelativePositionEncoding
from protenix.model.modules.head import DistogramHead
from protenix.model.protenix import update_input_feature_dict


PREFIXED_SYNTH_CONFIG: Dict[str, Any] = {
    "seed": 20261229,
    "dtype": "float32",
    "device": "cpu",
    "n_token": 12,
    "n_prot_tokens": 8,
    "n_rna_tokens": 4,
    "atoms_per_token": 2,
    "n_atom": 24,
    "n_sample": 2,
    "c_z": 16,
    "no_bins_distogram": 8,
    "c_s": 16,
    "c_s_inputs": 20,
    "c_atom": 16,
    "c_atompair": 8,
    "c_token": 32,
    "atom_encoder": {"n_blocks": 1, "n_heads": 2},
    "transformer": {"n_blocks": 1, "n_heads": 2, "drop_path_rate": 0.0},
    "atom_decoder": {"n_blocks": 1, "n_heads": 2},
    "confidence_head": {"n_blocks": 1, "b_pae": 64, "b_pde": 64, "b_plddt": 50, "b_resolved": 2, "max_atoms_per_token": 2},
    "t_hat_noise_level": [12.0, 12.0],
    "zero_init_override_std": 0.15,
    "dz_scale": 0.5,
    "local_window_n_queries": 32,
    "local_window_n_keys": 128,
}

UPSTREAM_FILES_AUDITED = (
    "protenix/model/protenix.py",
    "protenix/model/modules/head.py",
    "protenix/model/modules/diffusion.py",
    "protenix/model/modules/transformer.py",
    "protenix/model/modules/confidence.py",
    "protenix/model/modules/primitives.py",
    "protenix/model/triangular/layers.py",
    "protenix/model/sample_confidence.py",
    "protenix/data/core/parser.py",
)

ATOM_REF_KEYS = (
    "ref_pos",
    "ref_charge",
    "ref_mask",
    "ref_element",
    "ref_atom_name_chars",
    "atom_to_token_idx",
    "d_lm",
    "v_lm",
)


def _reject_optimized_mode() -> None:
    if not __debug__ or getattr(sys.flags, "optimize", 0) != 0:
        raise RuntimeError("Python -O/-OO optimization mode is forbidden.")


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def seed_all_rngs(seed: int) -> None:
    """Seed Python, NumPy (including SciPy truncnorm.rvs), and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    arr = np.ascontiguousarray(t.detach().cpu().numpy())
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(repr(arr.shape).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def sha256_state_dict(modules: Mapping[str, nn.Module]) -> str:
    h = hashlib.sha256()
    for mname in sorted(modules.keys()):
        sd = modules[mname].state_dict()
        for k in sorted(sd.keys()):
            h.update(f"{mname}.{k}".encode("ascii"))
            h.update(sha256_tensor(sd[k]).encode("ascii"))
    return h.hexdigest()


def diff_state_dict_keys(mods_a: Mapping[str, nn.Module], mods_b: Mapping[str, nn.Module]) -> List[str]:
    changed: List[str] = []
    _require(sorted(mods_a.keys()) == sorted(mods_b.keys()), "Module dict keys mismatch")
    for mname in sorted(mods_a.keys()):
        sd_a = mods_a[mname].state_dict()
        sd_b = mods_b[mname].state_dict()
        _require(sorted(sd_a.keys()) == sorted(sd_b.keys()), f"state_dict keys mismatch on {mname}")
        for k in sorted(sd_a.keys()):
            if not torch.equal(sd_a[k], sd_b[k]):
                changed.append(f"{mname}.{k}")
    return changed


def _tensor_diff_metrics(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    _require(a.shape == b.shape, f"Shape mismatch in diff: {tuple(a.shape)} != {tuple(b.shape)}")
    _require(bool(torch.isfinite(a).all().item()) and bool(torch.isfinite(b).all().item()), "Non-finite tensor in diff")
    d = (a.detach().float() - b.detach().float()).abs()
    max_abs = float(d.max().item()) if d.numel() > 0 else 0.0
    l2_diff = float(torch.linalg.vector_norm(d).item()) if d.numel() > 0 else 0.0
    l2_base = float(torch.linalg.vector_norm(b.detach().float()).item()) if b.numel() > 0 else 0.0
    rel_l2 = (l2_diff / l2_base) if l2_base > 0.0 else (0.0 if l2_diff == 0.0 else float("inf"))
    return {
        "max_abs_diff": max_abs,
        "l2_diff": l2_diff,
        "rel_l2_diff": rel_l2,
    }


def _finite_ok(*tensors: torch.Tensor) -> bool:
    return all(bool(torch.isfinite(t).all().item()) for t in tensors)


# ---------------------------------------------------------------------------
# Strict Two-Layer Conditioning Bundle & Independent Provenance Verifier
# ---------------------------------------------------------------------------

def hash_relp_feature(relp: torch.Tensor) -> str:
    return sha256_tensor(relp)


def hash_atom_ref_features(feat: Mapping[str, Any]) -> str:
    h = hashlib.sha256()
    for k in ATOM_REF_KEYS:
        h.update(k.encode("ascii"))
        h.update(sha256_tensor(feat[k]).encode("ascii"))
    pi = feat["pad_info"]
    for pk in sorted(pi.keys()):
        v = pi[pk]
        h.update(f"pad_info.{pk}".encode("ascii"))
        if isinstance(v, torch.Tensor):
            h.update(sha256_tensor(v).encode("ascii"))
        else:
            h.update(repr(v).encode("ascii"))
    return h.hexdigest()


def build_strict_conditioning_bundle(
    *,
    distogram_head: DistogramHead,
    diffusion_module: DiffusionModule,
    feat: Mapping[str, Any],
    zz: torch.Tensor,
    target_key: str,
    msa_tape_sha: str,
    model_params_sha: str,
    code_version_sha: str,
) -> Dict[str, Any]:
    with torch.no_grad():
        logits = distogram_head(zz)
        pair_z = diffusion_module.diffusion_conditioning.prepare_cache(feat["relp"], zz, False)
        req_keys = (
            "ref_pos", "ref_charge", "ref_mask", "ref_element",
            "ref_atom_name_chars", "atom_to_token_idx", "d_lm", "v_lm", "pad_info",
        )
        p_lm, c_l = diffusion_module.atom_attention_encoder.prepare_cache(
            **{k: feat[k] for k in req_keys}, r_l=True, z=pair_z, inplace_safe=False
        )
    _require(_finite_ok(zz, logits, pair_z, p_lm, c_l), "Non-finite tensor produced during bundle build")
    return {
        "schema": "protenix_strict_conditioning_bundle_v2",
        "provenance": {
            "target_key": target_key,
            "msa_tape_sha": msa_tape_sha,
            "model_params_sha": model_params_sha,
            "code_version_sha": code_version_sha,
            "relp_sha": hash_relp_feature(feat["relp"]),
            "atom_ref_feats_sha": hash_atom_ref_features(feat),
            "source_z_sha": sha256_tensor(zz),
            "logits_sha": sha256_tensor(logits),
            "pair_z_sha": sha256_tensor(pair_z),
            "p_lm_sha": sha256_tensor(p_lm),
            "c_l_sha": sha256_tensor(c_l),
            "shapes_dtypes": {
                k: {"shape": list(t.shape), "dtype": str(t.dtype)}
                for k, t in [("zz", zz), ("logits", logits), ("pair_z", pair_z), ("p_lm", p_lm), ("c_l", c_l)]
            },
        },
        "tensors": {
            "logits": logits,
            "pair_z": pair_z,
            "p_lm": p_lm,
            "c_l": c_l,
        },
    }


def _check_shape_dtype_entry(sd_map: Mapping[str, Any], name: str, actual_tensor: torch.Tensor) -> None:
    _require(name in sd_map, f"Missing shapes_dtypes entry: {name}")
    entry = sd_map[name]
    _require(isinstance(entry, Mapping), f"shapes_dtypes[{name}] must be mapping")
    _require("shape" in entry and "dtype" in entry, f"shapes_dtypes[{name}] missing shape or dtype")
    sh = entry["shape"]
    dt = entry["dtype"]
    _require(isinstance(sh, list) and all(type(x) is int and x >= 0 for x in sh),
             f"shapes_dtypes[{name}].shape must be list of non-negative ints, got {sh}")
    _require(isinstance(dt, str), f"shapes_dtypes[{name}].dtype must be str, got {dt}")
    _require(sh == list(actual_tensor.shape) and dt == str(actual_tensor.dtype),
             f"Shape/dtype mismatch on {name}: metadata ({sh}, {dt}) != actual ({list(actual_tensor.shape)}, {actual_tensor.dtype})")


def verify_strict_conditioning_bundle(
    bundle: Mapping[str, Any],
    *,
    distogram_head: DistogramHead,
    diffusion_module: DiffusionModule,
    feat: Mapping[str, Any],
    expected_zz: torch.Tensor,
    expected_target_key: str,
    expected_msa_tape_sha: str,
    expected_model_params_sha: str,
    expected_code_version_sha: str,
) -> Dict[str, Any]:
    """Independently verify bundle schema, metadata (including `shapes_dtypes["zz"]`), payload hashes, and exact two-layer recompute."""
    _require(isinstance(bundle, Mapping) and bundle.get("schema") == "protenix_strict_conditioning_bundle_v2",
             "Missing or invalid bundle schema (legacy/unversioned cache rejected)")
    prov = bundle.get("provenance")
    tens = bundle.get("tensors")
    _require(isinstance(prov, Mapping) and isinstance(tens, Mapping), "Missing provenance or tensors block")

    req_prov = (
        "target_key", "msa_tape_sha", "model_params_sha", "code_version_sha",
        "relp_sha", "atom_ref_feats_sha", "source_z_sha",
        "logits_sha", "pair_z_sha", "p_lm_sha", "c_l_sha", "shapes_dtypes",
    )
    for k in req_prov:
        _require(k in prov and prov[k] is not None, f"Missing required provenance field: {k}")

    _require(prov["target_key"] == expected_target_key,
             f"target_key mismatch: {prov['target_key']} != {expected_target_key}")
    _require(prov["msa_tape_sha"] == expected_msa_tape_sha,
             f"msa_tape_sha mismatch: {prov['msa_tape_sha']} != {expected_msa_tape_sha}")
    _require(prov["model_params_sha"] == expected_model_params_sha,
             f"model_params_sha mismatch: {prov['model_params_sha']} != {expected_model_params_sha}")
    _require(prov["code_version_sha"] == expected_code_version_sha,
             f"code_version_sha mismatch: {prov['code_version_sha']} != {expected_code_version_sha}")

    _require(bool(torch.isfinite(expected_zz).all().item()), "expected_zz contains non-finite values")
    exp_relp_sha = hash_relp_feature(feat["relp"])
    exp_atom_sha = hash_atom_ref_features(feat)
    exp_z_sha = sha256_tensor(expected_zz)
    _require(prov["relp_sha"] == exp_relp_sha,
             f"relp_sha mismatch: {prov['relp_sha']} != {exp_relp_sha}")
    _require(prov["atom_ref_feats_sha"] == exp_atom_sha,
             f"atom_ref_feats_sha mismatch: {prov['atom_ref_feats_sha']} != {exp_atom_sha}")
    _require(prov["source_z_sha"] == exp_z_sha,
             f"source_z_sha mismatch (stale z cache): {prov['source_z_sha']} != {exp_z_sha}")

    sd_map = prov["shapes_dtypes"]
    _require(isinstance(sd_map, Mapping), "shapes_dtypes must be a mapping")
    _require(set(sd_map.keys()) == {"zz", "logits", "pair_z", "p_lm", "c_l"},
             f"Unexpected shapes_dtypes keys: {sorted(sd_map.keys())}")
    # Explicitly validate `zz` metadata entry too (closes §97 #4 gap!)
    _check_shape_dtype_entry(sd_map, "zz", expected_zz)

    for tname in ("logits", "pair_z", "p_lm", "c_l"):
        t = tens.get(tname)
        _require(isinstance(t, torch.Tensor), f"Missing tensor payload: {tname}")
        _require(bool(torch.isfinite(t).all().item()), f"Non-finite payload tensor: {tname}")
        _check_shape_dtype_entry(sd_map, tname, t)
        actual_sha = sha256_tensor(t)
        _require(actual_sha == prov[f"{tname}_sha"],
                 f"Spoofed tag / payload hash mismatch on {tname}: actual {actual_sha} != tag {prov[f'{tname}_sha']}")

    # Independent recompute of BOTH readout and two-layer caches
    with torch.no_grad():
        exp_logits = distogram_head(expected_zz)
        exp_pair_z = diffusion_module.diffusion_conditioning.prepare_cache(feat["relp"], expected_zz, False)
        req_keys = (
            "ref_pos", "ref_charge", "ref_mask", "ref_element",
            "ref_atom_name_chars", "atom_to_token_idx", "d_lm", "v_lm", "pad_info",
        )
        exp_p_lm, exp_c_l = diffusion_module.atom_attention_encoder.prepare_cache(
            **{k: feat[k] for k in req_keys}, r_l=True, z=exp_pair_z, inplace_safe=False
        )
    for tname, exp_t in [("logits", exp_logits), ("pair_z", exp_pair_z), ("p_lm", exp_p_lm), ("c_l", exp_c_l)]:
        act_t = tens[tname]
        _require(act_t.shape == exp_t.shape and act_t.dtype == exp_t.dtype,
                 f"Independent recompute shape/dtype mismatch on {tname}")
        max_d = float((act_t - exp_t).abs().max().item())
        _require(max_d == 0.0,
                 f"Independent recompute mismatch on {tname} (stale/mixed layer detected): max_abs_diff={max_d}")

    return {"verified": True, "source_z_sha": exp_z_sha}


# ---------------------------------------------------------------------------
# Denoiser Consumers: Verified (Production Path) vs Private Unverified (Negative Demos ONLY)
# ---------------------------------------------------------------------------

def run_denoiser_verified(
    *,
    distogram_head: DistogramHead,
    diffusion_module: DiffusionModule,
    feat: Mapping[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    expected_zz: torch.Tensor,
    x_noisy: torch.Tensor,
    t_hat: torch.Tensor,
    bundle: Mapping[str, Any],
    expected_target_key: str,
    expected_msa_tape_sha: str,
    expected_model_params_sha: str,
    expected_code_version_sha: str,
) -> torch.Tensor:
    """Formal denoiser consumer: ALWAYS validates bundle before executing forward."""
    verify_strict_conditioning_bundle(
        bundle,
        distogram_head=distogram_head,
        diffusion_module=diffusion_module,
        feat=feat,
        expected_zz=expected_zz,
        expected_target_key=expected_target_key,
        expected_msa_tape_sha=expected_msa_tape_sha,
        expected_model_params_sha=expected_model_params_sha,
        expected_code_version_sha=expected_code_version_sha,
    )
    tens = bundle["tensors"]
    with torch.no_grad():
        out = diffusion_module(
            x_noisy=x_noisy,
            t_hat_noise_level=t_hat,
            input_feature_dict=feat,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=None,
            pair_z=tens["pair_z"],
            p_lm=tens["p_lm"],
            c_l=tens["c_l"],
            chunk_size=None,
            inplace_safe=False,
            enable_efficient_fusion=False,
        )
    _require(_finite_ok(out), "Non-finite denoiser output")
    return out


def _run_denoiser_unverified_for_negative_demo(
    diffusion_module: DiffusionModule,
    feat: Mapping[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    x_noisy: torch.Tensor,
    t_hat: torch.Tensor,
    *,
    z_trunk: Optional[torch.Tensor],
    pair_z: Optional[torch.Tensor],
    p_lm: Optional[torch.Tensor],
    c_l: Optional[torch.Tensor],
) -> torch.Tensor:
    """Private raw forward helper ONLY for negative stale-cache demos and 4-mode native parity checks."""
    with torch.no_grad():
        out = diffusion_module(
            x_noisy=x_noisy,
            t_hat_noise_level=t_hat,
            input_feature_dict=feat,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_z=pair_z,
            p_lm=p_lm,
            c_l=c_l,
            chunk_size=None,
            inplace_safe=False,
            enable_efficient_fusion=False,
        )
    _require(_finite_ok(out), "Non-finite raw denoiser output")
    return out


# ---------------------------------------------------------------------------
# Selector-Isolation Contract Helper (Test 8b)
# ---------------------------------------------------------------------------

def select_primary_and_diagnostic_indices(
    *,
    fixed_base_top1_idx: int,
    primary_source_tag: str,
    base_zz_scores: Sequence[float],
    steered_zz_scores: Sequence[float],
) -> Dict[str, Any]:
    """Enforce that primary selector stays strictly pinned to Base_U Fixed-Top1, never overwritten by steered-zz ranking."""
    _require(primary_source_tag == "base_u_fixed_top1",
             f"Primary selector source MUST be 'base_u_fixed_top1', got {primary_source_tag!r}")
    _require(len(base_zz_scores) == len(steered_zz_scores) and len(base_zz_scores) >= 2,
             "Scores lists must have equal length >= 2")
    n = len(base_zz_scores)
    _require(type(fixed_base_top1_idx) is int and 0 <= fixed_base_top1_idx < n,
             f"Invalid fixed_base_top1_idx: {fixed_base_top1_idx}")
    base_argmax = int(np.argmax(np.asarray(base_zz_scores, dtype=np.float64)))
    steered_argmax = int(np.argmax(np.asarray(steered_zz_scores, dtype=np.float64)))
    return {
        "primary_selected_idx": fixed_base_top1_idx,
        "primary_source_tag": primary_source_tag,
        "diagnostic_base_zz_top1_idx": base_argmax,
        "diagnostic_steered_zz_top1_idx": steered_argmax,
        "steered_flipped_rank_vs_primary": (steered_argmax != fixed_base_top1_idx),
        "primary_was_overwritten_by_steered": False,
    }


# ---------------------------------------------------------------------------
# Synthetic Feature & Module Builders (Pure CPU, Controlled Multi-RNG)
# ---------------------------------------------------------------------------

def build_synthetic_features(cfg: Mapping[str, Any], relpe_helper: RelativePositionEncoding) -> Dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]) + 101)
    n_tok = int(cfg["n_token"])
    n_prot = int(cfg["n_prot_tokens"])
    apt = int(cfg["atoms_per_token"])
    n_atom = int(cfg["n_atom"])
    _require(n_tok * apt == n_atom, "n_token * atoms_per_token != n_atom")

    asym_id = torch.tensor([0] * n_prot + [1] * (n_tok - n_prot), dtype=torch.long)
    entity_id = asym_id.clone()
    sym_id = torch.zeros(n_tok, dtype=torch.long)
    residue_index = torch.cat([torch.arange(n_prot, dtype=torch.long), torch.arange(n_tok - n_prot, dtype=torch.long)])
    token_index = torch.arange(n_tok, dtype=torch.long)
    atom_to_token_idx = torch.arange(n_tok, dtype=torch.long).repeat_interleave(apt)

    distogram_rep_atom_mask = torch.zeros(n_atom, dtype=torch.long)
    distogram_rep_atom_mask[0::apt] = 1
    plddt_m_rep_atom_mask = distogram_rep_atom_mask.clone()
    pae_rep_atom_mask = distogram_rep_atom_mask.clone()
    atom_to_tokatom_idx = torch.arange(apt, dtype=torch.long).repeat(n_tok)

    ref_pos = torch.randn((n_atom, 3), generator=g, dtype=torch.float32) * 3.0
    ref_charge = torch.zeros((n_atom,), dtype=torch.float32)
    ref_mask = torch.ones((n_atom,), dtype=torch.float32)
    ref_element = torch.zeros((n_atom, 128), dtype=torch.float32)
    ref_element[:, 6] = 1.0
    ref_atom_name_chars = torch.zeros((n_atom, 4, 64), dtype=torch.float32)
    ref_atom_name_chars[:, 0, 35] = 1.0
    ref_space_uid = atom_to_token_idx.clone()

    feat: Dict[str, Any] = {
        "token_index": token_index,
        "residue_index": residue_index,
        "asym_id": asym_id,
        "entity_id": entity_id,
        "sym_id": sym_id,
        "atom_to_token_idx": atom_to_token_idx,
        "atom_to_tokatom_idx": atom_to_tokatom_idx,
        "ref_pos": ref_pos,
        "ref_charge": ref_charge,
        "ref_mask": ref_mask,
        "ref_element": ref_element,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": ref_space_uid,
        "has_frame": torch.ones(n_tok, dtype=torch.long),
        "is_protein": (asym_id[atom_to_token_idx] == 0).long(),
        "is_rna": (asym_id[atom_to_token_idx] == 1).long(),
        "is_dna": torch.zeros(n_atom, dtype=torch.long),
        "is_ligand": torch.zeros(n_atom, dtype=torch.long),
        "distogram_rep_atom_mask": distogram_rep_atom_mask,
        "plddt_m_rep_atom_mask": plddt_m_rep_atom_mask,
        "pae_rep_atom_mask": pae_rep_atom_mask,
    }
    feat = relpe_helper.generate_relp(feat)
    feat = update_input_feature_dict(feat)
    return feat


def instantiate_real_protenix_modules(cfg: Mapping[str, Any]) -> Tuple[RelativePositionEncoding, DistogramHead, DiffusionModule, ConfidenceHead]:
    """Instantiate real upstream Protenix modules with ALL RNGs (Python, NumPy/SciPy, Torch) seeded identically."""
    seed_all_rngs(int(cfg["seed"]))
    relpe = RelativePositionEncoding(c_z=int(cfg["c_z"])).eval()
    dhead = DistogramHead(c_z=int(cfg["c_z"]), no_bins=int(cfg["no_bins_distogram"])).eval()
    dmod = DiffusionModule(
        sigma_data=16.0,
        c_atom=int(cfg["c_atom"]),
        c_atompair=int(cfg["c_atompair"]),
        c_token=int(cfg["c_token"]),
        c_s=int(cfg["c_s"]),
        c_z=int(cfg["c_z"]),
        c_s_inputs=int(cfg["c_s_inputs"]),
        atom_encoder=dict(cfg["atom_encoder"]),
        transformer=dict(cfg["transformer"]),
        atom_decoder=dict(cfg["atom_decoder"]),
    ).eval()
    ch = ConfidenceHead(
        n_blocks=int(cfg["confidence_head"]["n_blocks"]),
        c_s=int(cfg["c_s"]),
        c_z=int(cfg["c_z"]),
        c_s_inputs=int(cfg["c_s_inputs"]),
        b_pae=int(cfg["confidence_head"]["b_pae"]),
        b_pde=int(cfg["confidence_head"]["b_pde"]),
        b_plddt=int(cfg["confidence_head"]["b_plddt"]),
        b_resolved=int(cfg["confidence_head"]["b_resolved"]),
        max_atoms_per_token=int(cfg["confidence_head"]["max_atoms_per_token"]),
    ).eval()
    return relpe, dhead, dmod, ch


def list_identically_zero_params(modules: Mapping[str, nn.Module]) -> List[str]:
    out = []
    for mname in sorted(modules.keys()):
        for pname, p in modules[mname].named_parameters():
            if float(p.detach().abs().max().item()) == 0.0:
                out.append(f"{mname}.{pname}")
    return out


def apply_prefixed_nondegenerate_init(modules: Mapping[str, nn.Module], seed: int, std: float) -> List[str]:
    g = torch.Generator(device="cpu").manual_seed(seed + 777)
    modified: List[str] = []
    with torch.no_grad():
        for mname in sorted(modules.keys()):
            for pname, p in modules[mname].named_parameters():
                if float(p.detach().abs().max().item()) == 0.0:
                    p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * std)
                    modified.append(f"{mname}.{pname}")
    return modified


def run_test8_rep_atom_and_ranking(
    cfg: Mapping[str, Any],
    feat: Mapping[str, Any],
    dhead: DistogramHead,
    ch: ConfidenceHead,
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    base_zz: torch.Tensor,
    steered_zz: torch.Tensor,
    cand_y: torch.Tensor,
) -> Dict[str, Any]:
    # 8a) Real AddAtomArrayAnnot.add_distogram_rep_atom_mask across 9 residue/fallback cases
    atoms = []
    def _add(chain_id: str, res_id: int, res_name: str, atom_name: str, mol_type: str, is_centre: bool):
        a = struc.Atom(coord=[float(len(atoms)), 0.0, 0.0], chain_id=chain_id, res_id=res_id,
                       res_name=res_name, atom_name=atom_name, element=atom_name[0])
        atoms.append((a, mol_type, int(is_centre)))

    _add("A", 1, "ALA", "N", "protein", False)
    _add("A", 1, "ALA", "CA", "protein", True)
    _add("A", 1, "ALA", "CB", "protein", False)
    _add("A", 2, "GLY", "N", "protein", False)
    _add("A", 2, "GLY", "CA", "protein", True)
    _add("A", 3, "ALA", "N", "protein", False)
    _add("A", 3, "ALA", "CA", "protein", True)
    for rid, rn, base_at in [(1, "A", "C4"), (2, "G", "C4"), (3, "C", "C2"), (4, "U", "C2"), (5, "N", "C1'")]:
        _add("B", rid, rn, "P", "rna", False)
        _add("B", rid, rn, "C1'", "rna", True)
        if base_at != "C1'":
            _add("B", rid, rn, base_at, "rna", False)
    _add("C", 1, "LIG", "C1", "ligand", True)
    _add("C", 1, "LIG", "O1", "ligand", True)

    aa = struc.array([x[0] for x in atoms])
    aa.set_annotation("mol_type", np.array([x[1] for x in atoms]))
    aa.set_annotation("centre_atom_mask", np.array([x[2] for x in atoms], dtype=int))
    aa_out = AddAtomArrayAnnot.add_distogram_rep_atom_mask(aa)

    rep_table = []
    starts = struc.get_residue_starts(aa_out, add_exclusive_stop=True)
    for st0, st1 in zip(starts[:-1], starts[1:]):
        sub = aa_out[st0:st1]
        picked = [str(sub.atom_name[i]) for i in range(len(sub)) if int(sub.distogram_rep_atom_mask[i]) == 1]
        rn = str(sub.res_name[0])
        mt = str(sub.mol_type[0])
        stage1_atom = ("CA" if mt == "protein" else ("C1'" if mt == "rna" else "N/A"))
        rep_table.append({
            "chain": str(sub.chain_id[0]),
            "res_id": int(sub.res_id[0]),
            "res_name": rn,
            "mol_type": mt,
            "atoms_present": [str(x) for x in sub.atom_name],
            "distogram_rep_atoms_selected": picked,
            "stage1_packet_atom": stage1_atom,
            "matches_stage1_atom": (picked == [stage1_atom]),
        })

    exp_picks = {
        ("A", 1, "ALA"): ["CB"],
        ("A", 2, "GLY"): ["CA"],
        ("A", 3, "ALA"): ["N"],
        ("B", 1, "A"): ["C4"],
        ("B", 2, "G"): ["C4"],
        ("B", 3, "C"): ["C2"],
        ("B", 4, "U"): ["C2"],
        ("B", 5, "N"): ["C1'"],
        ("C", 1, "LIG"): ["C1", "O1"],
    }
    for row in rep_table:
        key = (row["chain"], row["res_id"], row["res_name"])
        _require(row["distogram_rep_atoms_selected"] == exp_picks[key],
                 f"Unexpected distogram_rep_atom_mask for {key}: {row['distogram_rep_atoms_selected']} != {exp_picks[key]}")

    # 8b) Real ConfidenceHead + Real sample_confidence (component-level, NOT engine.native_rank closure!)
    mock_cfgs = SimpleNamespace(
        loss=SimpleNamespace(
            pae=SimpleNamespace(min_bin=0.0, max_bin=32.0, no_bins=64),
            pde=SimpleNamespace(min_bin=0.0, max_bin=32.0, no_bins=64),
            plddt=SimpleNamespace(min_bin=0.0, max_bin=1.0, no_bins=50),
            distogram=SimpleNamespace(min_bin=2.3125, max_bin=21.6875, no_bins=int(cfg["no_bins_distogram"])),
        ),
        metrics=SimpleNamespace(clash=SimpleNamespace(af3_clash_threshold=1.1)),
    )
    pair_mask = torch.ones((int(cfg["n_token"]), int(cfg["n_token"])), dtype=torch.float32)

    with torch.no_grad():
        logits_base = dhead(base_zz)
        logits_steered = dhead(steered_zz)
        cp_base = sample_confidence.compute_contact_prob(
            distogram_logits=logits_base, **sample_confidence.get_bin_params(mock_cfgs.loss.distogram)
        )
        cp_steered = sample_confidence.compute_contact_prob(
            distogram_logits=logits_steered, **sample_confidence.get_bin_params(mock_cfgs.loss.distogram)
        )
        plddt_b, pae_b, pde_b, _ = ch(
            input_feature_dict=feat, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=base_zz,
            pair_mask=pair_mask, x_pred_coords=cand_y, inplace_safe=False, chunk_size=None,
        )
        plddt_s, pae_s, pde_s, _ = ch(
            input_feature_dict=feat, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=steered_zz,
            pair_mask=pair_mask, x_pred_coords=cand_y, inplace_safe=False, chunk_size=None,
        )
        _require(_finite_ok(logits_base, logits_steered, cp_base, cp_steered, plddt_b, pae_b, pde_b, plddt_s, pae_s, pde_s),
                 "Non-finite confidence tensors")

        def _summarize(plddt_l, pae_l, pde_l, cp):
            sc_list, _ = sample_confidence.compute_full_data_and_summary(
                configs=mock_cfgs, pae_logits=pae_l, plddt_logits=plddt_l, pde_logits=pde_l,
                contact_probs=cp, token_asym_id=feat["asym_id"], token_has_frame=feat["has_frame"],
                atom_coordinate=cand_y, atom_to_token_idx=feat["atom_to_token_idx"],
                atom_is_polymer=1 - feat["is_ligand"], N_recycle=10,
                interested_atom_mask=None, return_full_data=False, mol_id=None, elements_one_hot=None,
            )
            return [{k: float(s[k]) for k in ("ranking_score", "iptm", "ptm", "gpde", "has_clash")} for s in sc_list]

        sum_base_base = _summarize(plddt_b, pae_b, pde_b, cp_base)
        sum_base_steered_logits = _summarize(plddt_b, pae_b, pde_b, cp_steered)
        sum_steered_steered = _summarize(plddt_s, pae_s, pde_s, cp_steered)

    logits_only_rank_diff = max(abs(a["ranking_score"] - b["ranking_score"]) for a, b in zip(sum_base_base, sum_base_steered_logits))
    logits_only_gpde_diff = max(abs(a["gpde"] - b["gpde"]) for a, b in zip(sum_base_base, sum_base_steered_logits))
    zz_change_pae_diff = _tensor_diff_metrics(pae_s, pae_b)
    zz_change_rank_diff = max(abs(a["ranking_score"] - b["ranking_score"]) for a, b in zip(sum_base_base, sum_steered_steered))

    _require(logits_only_rank_diff == 0.0, f"Logits-only edit changed ranking_score! diff={logits_only_rank_diff}")
    _require(logits_only_gpde_diff > 0.0, "Expected logits-only edit to change gpde via contact_probs")
    _require(zz_change_pae_diff["max_abs_diff"] > 0.0, "Expected zz change to alter ConfidenceHead pae_logits")

    # 8c) Synthetic opposite-order selector-isolation negative test (verifies primary index NEVER overwritten!)
    base_scores_obs = [s["ranking_score"] for s in sum_base_base]
    steered_scores_obs = [s["ranking_score"] for s in sum_steered_steered]
    # Synthetic opposite order where steered_zz flips top-1 from 0 -> 1
    synth_base_scores = [0.80, 0.20]
    synth_steered_flipped = [0.15, 0.95]
    sel_iso = select_primary_and_diagnostic_indices(
        fixed_base_top1_idx=0,
        primary_source_tag="base_u_fixed_top1",
        base_zz_scores=synth_base_scores,
        steered_zz_scores=synth_steered_flipped,
    )
    _require(sel_iso["primary_selected_idx"] == 0
             and sel_iso["diagnostic_steered_zz_top1_idx"] == 1
             and sel_iso["steered_flipped_rank_vs_primary"] is True
             and sel_iso["primary_was_overwritten_by_steered"] is False,
             f"Selector isolation failed: {sel_iso}")
    # Also verify non-base source tag is rejected!
    bad_src_rejected = None
    try:
        select_primary_and_diagnostic_indices(
            fixed_base_top1_idx=1,
            primary_source_tag="steered_zz_top1",
            base_zz_scores=synth_base_scores,
            steered_zz_scores=synth_steered_flipped,
        )
    except ValueError as e:
        bad_src_rejected = str(e)
    _require(bad_src_rejected is not None, "Failed to reject steered_zz_top1 as primary selector source")

    return {
        "passed": True,
        "rep_atom_parser_audit_real_upstream": {
            "called_real_function": "Protenix/protenix/data/core/parser.py:AddAtomArrayAnnot.add_distogram_rep_atom_mask",
            "all_9_cases_verified": True,
            "per_residue_table": rep_table,
        },
        "ranking_path_component_audit_real_upstream_synthetic_weights": {
            "called_real_modules": [
                "protenix.model.modules.confidence.ConfidenceHead",
                "protenix.model.sample_confidence.compute_contact_prob",
                "protenix.model.sample_confidence.compute_full_data_and_summary",
            ],
            "component_vs_e2e_boundary": (
                "Component-level test on real upstream modules with synthetic weights + standalone selector-isolation helper; "
                "does NOT invoke protenix_card2_engine.py:native_rank closure or end-to-end 200-step candidate selection."
            ),
            "inputs_provenance": {
                "cand_y_sha": sha256_tensor(cand_y),
                "base_zz_sha": sha256_tensor(base_zz),
                "steered_zz_sha": sha256_tensor(steered_zz),
                "base_logits_sha": sha256_tensor(logits_base),
                "steered_logits_sha": sha256_tensor(logits_steered),
            },
            "logits_only_change_fixed_y_and_conf_outputs": {
                "ranking_score_max_abs_diff": logits_only_rank_diff,
                "gpde_max_abs_diff": logits_only_gpde_diff,
                "contact_probs_max_abs_diff": float((cp_steered - cp_base).abs().max().item()),
                "verified_ranking_score_invariant_while_gpde_changes": True,
            },
            "zz_change_into_confidence_head_fixed_y": {
                "pae_logits_diff": zz_change_pae_diff,
                "ranking_score_max_abs_diff": zz_change_rank_diff,
                "base_top1_idx_obs": int(np.argmax(base_scores_obs)),
                "steered_top1_idx_obs": int(np.argmax(steered_scores_obs)),
                "rank_flipped_in_obs_synth_run": (int(np.argmax(base_scores_obs)) != int(np.argmax(steered_scores_obs))),
                "base_summary": sum_base_base,
                "steered_summary": sum_steered_steered,
            },
            "selector_isolation_synthetic_opposite_order_test": {
                "result": sel_iso,
                "non_base_primary_source_rejected_reason": bad_src_rejected,
            },
        },
    }


def run_stage0_audit_v2(out_path: Optional[Path] = None, require_nobody: bool = False) -> Dict[str, Any]:
    _reject_optimized_mode()
    uid = os.getuid()
    if require_nobody:
        _require(uid == 65534, f"Expected UID 65534 (nobody), got {uid}")
    _require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "",
             "Stage-0 must run CPU-only with CUDA_VISIBLE_DEVICES=''")

    cfg = copy.deepcopy(PREFIXED_SYNTH_CONFIG)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # Record environment & upstream file SHAs
    env_info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "biotite": biotite.__version__,
        "rng_control": "random.seed + np.random.seed (SciPy truncnorm.rvs) + torch.manual_seed + deepcopy A->B",
        "upstream_file_shas": {
            rel: sha256_file(PROTENIX_ROOT / rel) for rel in UPSTREAM_FILES_AUDITED
        },
    }

    # Instantiate Stage A ONCE with all RNGs controlled, then deepcopy for Stage B!
    relpe, dhead_def, dmod_def, ch_def = instantiate_real_protenix_modules(cfg)
    feat = build_synthetic_features(cfg, relpe)
    _require(cfg["n_atom"] <= cfg["local_window_n_queries"] and cfg["n_atom"] <= cfg["local_window_n_keys"],
             "Local atom window does not cover all tested atom/token pairs")

    g_in = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]) + 202)
    n_tok, n_atom, n_s = int(cfg["n_token"]), int(cfg["n_atom"]), int(cfg["n_sample"])
    c_z, c_s, c_si = int(cfg["c_z"]), int(cfg["c_s"]), int(cfg["c_s_inputs"])
    s_inputs = torch.randn((n_tok, c_si), generator=g_in, dtype=torch.float32)
    s_trunk = torch.randn((n_tok, c_s), generator=g_in, dtype=torch.float32)
    zz_base = torch.randn((n_tok, n_tok, c_z), generator=g_in, dtype=torch.float32)
    x_noisy = torch.randn((n_s, n_atom, 3), generator=g_in, dtype=torch.float32) * 10.0
    cand_y = torch.randn((n_s, n_atom, 3), generator=g_in, dtype=torch.float32) * 8.0
    t_hat = torch.tensor(cfg["t_hat_noise_level"], dtype=torch.float32)

    n_prot = int(cfg["n_prot_tokens"])
    cross_mask = torch.zeros((n_tok, n_tok, 1), dtype=torch.float32)
    cross_mask[:n_prot, n_prot:, :] = 1.0
    cross_mask[n_prot:, :n_prot, :] = 1.0

    raw_probe = torch.randn((n_tok, n_tok, c_z), generator=g_in, dtype=torch.float32) * float(cfg["dz_scale"])
    dz_sym_probe = 0.5 * (raw_probe + raw_probe.transpose(0, 1)) * cross_mask

    code_ver_sha = sha256_file(Path(__file__))
    target_key = "SYNTH_STAGE0_RNP_12TOK"
    msa_tape_sha = sha256_bytes(b"SYNTH_STAGE0_MSA_TAPE")

    # ------------------------------------------------------------------
    # STAGE A: Default-Initialization Degenerate Control
    # ------------------------------------------------------------------
    def_mods = {"distogram_head": dhead_def, "diffusion_module": dmod_def, "confidence_head": ch_def}
    def_zero_params = list_identically_zero_params(def_mods)
    def_params_sha = sha256_state_dict(def_mods)
    W_def = dhead_def.linear.weight.detach().float()
    rank_W_def = int(torch.linalg.matrix_rank(W_def).item())
    b_def_0 = build_strict_conditioning_bundle(
        distogram_head=dhead_def, diffusion_module=dmod_def, feat=feat, zz=zz_base,
        target_key=target_key, msa_tape_sha=msa_tape_sha,
        model_params_sha=def_params_sha, code_version_sha=code_ver_sha,
    )
    b_def_1 = build_strict_conditioning_bundle(
        distogram_head=dhead_def, diffusion_module=dmod_def, feat=feat, zz=zz_base + dz_sym_probe,
        target_key=target_key, msa_tape_sha=msa_tape_sha,
        model_params_sha=def_params_sha, code_version_sha=code_ver_sha,
    )
    x_def_0 = run_denoiser_verified(
        distogram_head=dhead_def, diffusion_module=dmod_def, feat=feat,
        s_inputs=s_inputs, s_trunk=s_trunk, expected_zz=zz_base, x_noisy=x_noisy, t_hat=t_hat,
        bundle=b_def_0, expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=def_params_sha, expected_code_version_sha=code_ver_sha,
    )
    x_def_1 = run_denoiser_verified(
        distogram_head=dhead_def, diffusion_module=dmod_def, feat=feat,
        s_inputs=s_inputs, s_trunk=s_trunk, expected_zz=zz_base + dz_sym_probe, x_noisy=x_noisy, t_hat=t_hat,
        bundle=b_def_1, expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=def_params_sha, expected_code_version_sha=code_ver_sha,
    )
    def_diffs = {
        "logits": _tensor_diff_metrics(b_def_1["tensors"]["logits"], b_def_0["tensors"]["logits"]),
        "pair_z": _tensor_diff_metrics(b_def_1["tensors"]["pair_z"], b_def_0["tensors"]["pair_z"]),
        "p_lm": _tensor_diff_metrics(b_def_1["tensors"]["p_lm"], b_def_0["tensors"]["p_lm"]),
        "c_l": _tensor_diff_metrics(b_def_1["tensors"]["c_l"], b_def_0["tensors"]["c_l"]),
        "x_out": _tensor_diff_metrics(x_def_1, x_def_0),
    }
    def_verified = bool(
        rank_W_def == 0
        and def_diffs["logits"]["max_abs_diff"] == 0.0
        and def_diffs["p_lm"]["max_abs_diff"] == 0.0
        and def_diffs["c_l"]["max_abs_diff"] == 0.0
    )
    _require(def_verified, "Default-init control did not exhibit expected zero-init degeneracy")
    default_init_control = {
        "model_params_sha": def_params_sha,
        "n_identically_zero_params": len(def_zero_params),
        "key_zero_init_params_confirmed": [
            k for k in def_zero_params
            if any(sub in k for sub in ("distogram_head.linear", "atom_attention_encoder.linear_no_bias_z", "diffusion_module.linear_no_bias_s", "confidence_head"))
        ],
        "distogram_W_rank": rank_W_def,
        "p_lm_base_nonzero_max_abs": float(b_def_0["tensors"]["p_lm"].abs().max().item()),
        "sym_probe_diffs": def_diffs,
        "verified_degenerate_zero_init": def_verified,
    }

    # ------------------------------------------------------------------
    # STAGE B: Deepcopy Stage A -> Override ONLY the exact 86 zero-init params!
    # ------------------------------------------------------------------
    dhead = copy.deepcopy(dhead_def).eval()
    dmod = copy.deepcopy(dmod_def).eval()
    ch = copy.deepcopy(ch_def).eval()
    nd_mods = {"distogram_head": dhead, "diffusion_module": dmod, "confidence_head": ch}
    # Verify exact pre-override equality (0 drifted tensors!)
    _require(diff_state_dict_keys(def_mods, nd_mods) == [], "Stage B pre-override deepcopy drifted!")
    modified_params = apply_prefixed_nondegenerate_init(nd_mods, int(cfg["seed"]), float(cfg["zero_init_override_std"]))
    actual_changed_keys = diff_state_dict_keys(def_mods, nd_mods)
    _require(set(actual_changed_keys) == set(modified_params) and len(actual_changed_keys) == len(modified_params),
             f"Stage A->B drifted unexpected tensors! diff={len(actual_changed_keys)} vs overridden={len(modified_params)}")
    nd_params_sha = sha256_state_dict(nd_mods)

    W_nd = dhead.linear.weight.detach().float()
    svals = torch.linalg.svdvals(W_nd)
    rank_W_nd = int(torch.linalg.matrix_rank(W_nd).item())
    _require(0 < rank_W_nd < c_z, f"Expected 0 < rank(W_dist) < c_z ({c_z}), got {rank_W_nd}")

    _, _, Vh = torch.linalg.svd(W_nd, full_matrices=True)
    V_row = Vh[:rank_W_nd, :]
    P_row = V_row.T @ V_row
    P_null = torch.eye(c_z, dtype=torch.float32) - P_row

    # Baseline bundle & verified forward
    b0 = build_strict_conditioning_bundle(
        distogram_head=dhead, diffusion_module=dmod, feat=feat, zz=zz_base,
        target_key=target_key, msa_tape_sha=msa_tape_sha,
        model_params_sha=nd_params_sha, code_version_sha=code_ver_sha,
    )
    x0_cached = run_denoiser_verified(
        distogram_head=dhead, diffusion_module=dmod, feat=feat,
        s_inputs=s_inputs, s_trunk=s_trunk, expected_zz=zz_base, x_noisy=x_noisy, t_hat=t_hat,
        bundle=b0, expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    )
    probs0 = torch.softmax(b0["tensors"]["logits"], dim=-1)

    tests: Dict[str, Any] = {}
    gate_results: Dict[str, bool] = {"default_init_degenerate": def_verified, "stage_ab_exact_diff_set": True}

    # --- TEST 1: Zero-edit replay exact + ALL 4 cached/uncached combinations parity ---
    b0_replay = build_strict_conditioning_bundle(
        distogram_head=dhead, diffusion_module=dmod, feat=feat, zz=zz_base + torch.zeros_like(zz_base),
        target_key=target_key, msa_tape_sha=msa_tape_sha,
        model_params_sha=nd_params_sha, code_version_sha=code_ver_sha,
    )
    x0_replay = run_denoiser_verified(
        distogram_head=dhead, diffusion_module=dmod, feat=feat,
        s_inputs=s_inputs, s_trunk=s_trunk, expected_zz=zz_base, x_noisy=x_noisy, t_hat=t_hat,
        bundle=b0_replay, expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    )
    # 4 combinations of cached/uncached same-source forward:
    x0_m_none_none = _run_denoiser_unverified_for_negative_demo(
        dmod, feat, s_inputs, s_trunk, x_noisy, t_hat, z_trunk=zz_base, pair_z=None, p_lm=None, c_l=None
    )
    x0_m_pc_none = _run_denoiser_unverified_for_negative_demo(
        dmod, feat, s_inputs, s_trunk, x_noisy, t_hat, z_trunk=None, pair_z=b0["tensors"]["pair_z"], p_lm=None, c_l=None
    )
    x0_m_none_plm = _run_denoiser_unverified_for_negative_demo(
        dmod, feat, s_inputs, s_trunk, x_noisy, t_hat, z_trunk=zz_base, pair_z=None, p_lm=b0["tensors"]["p_lm"], c_l=b0["tensors"]["c_l"]
    )
    t1_cached_diff = {
        k: _tensor_diff_metrics(b0_replay["tensors"][k], b0["tensors"][k])["max_abs_diff"]
        for k in ("logits", "pair_z", "p_lm", "c_l")
    }
    t1_cached_diff["x_out"] = _tensor_diff_metrics(x0_replay, x0_cached)["max_abs_diff"]
    t1_four_modes = {
        "both_cached_vs_both_uncached": _tensor_diff_metrics(x0_cached, x0_m_none_none),
        "both_cached_vs_pc_cached_atom_uncached": _tensor_diff_metrics(x0_cached, x0_m_pc_none),
        "both_cached_vs_pc_uncached_atom_cached": _tensor_diff_metrics(x0_cached, x0_m_none_plm),
    }
    t1_dig_eq = (b0_replay["provenance"] == b0["provenance"])
    _require(t1_dig_eq, "Test 1 provenance digest equality failed")
    _require(all(v == 0.0 for v in t1_cached_diff.values()), f"Test 1 zero-edit replay failed: {t1_cached_diff}")
    _require(all(m["max_abs_diff"] == 0.0 for m in t1_four_modes.values()), f"Test 1 4-mode parity failed: {t1_four_modes}")
    gate_results["test1"] = True
    tests["test1_zero_edit_replay_and_4mode_native_parity"] = {
        "passed": True,
        "cached_vs_replay_max_abs_diffs": t1_cached_diff,
        "four_mode_same_source_parity": t1_four_modes,
        "digests_exact_match": t1_dig_eq,
    }

    # Symmetric row-space Δz (Test 6, also supplies zz_steered for Test 2 & Test 8)
    dz_row_raw = torch.einsum("ijc,cd->ijd", dz_sym_probe, P_row)
    dz_row = 0.5 * (dz_row_raw + dz_row_raw.transpose(0, 1)) * cross_mask
    zz_steered = zz_base + dz_row
    b_steered = build_strict_conditioning_bundle(
        distogram_head=dhead, diffusion_module=dmod, feat=feat, zz=zz_steered,
        target_key=target_key, msa_tape_sha=msa_tape_sha,
        model_params_sha=nd_params_sha, code_version_sha=code_ver_sha,
    )
    x_steered = run_denoiser_verified(
        distogram_head=dhead, diffusion_module=dmod, feat=feat,
        s_inputs=s_inputs, s_trunk=s_trunk, expected_zz=zz_steered, x_noisy=x_noisy, t_hat=t_hat,
        bundle=b_steered, expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    )

    # --- TEST 2: Two-layer stale cache bug detection (ALL diffs computed from tensors, ZERO literals!) ---
    x_stale_full = _run_denoiser_unverified_for_negative_demo(
        dmod, feat, s_inputs, s_trunk, x_noisy, t_hat,
        z_trunk=None, pair_z=b0["tensors"]["pair_z"], p_lm=b0["tensors"]["p_lm"], c_l=b0["tensors"]["c_l"],
    )
    stale_full_x_diff = _tensor_diff_metrics(x_stale_full, x0_cached)
    _require(stale_full_x_diff["max_abs_diff"] == 0.0, f"Full stale bundle unexpectedly differed: {stale_full_x_diff}")
    stale_full_err = None
    try:
        run_denoiser_verified(
            distogram_head=dhead, diffusion_module=dmod, feat=feat,
            s_inputs=s_inputs, s_trunk=s_trunk, expected_zz=zz_steered, x_noisy=x_noisy, t_hat=t_hat,
            bundle=b0, expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
            expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
        )
    except ValueError as e:
        stale_full_err = str(e)
    _require(stale_full_err is not None, "Failed to reject full stale bundle")

    # 2b) Mixed stale A: NEW pair_z + OLD p_lm
    b_mix_a = copy.deepcopy(b_steered)
    b_mix_a["tensors"]["p_lm"] = b0["tensors"]["p_lm"].clone()
    b_mix_a["provenance"]["p_lm_sha"] = sha256_tensor(b_mix_a["tensors"]["p_lm"])
    x_mix_a = _run_denoiser_unverified_for_negative_demo(
        dmod, feat, s_inputs, s_trunk, x_noisy, t_hat,
        z_trunk=None, pair_z=b_mix_a["tensors"]["pair_z"], p_lm=b_mix_a["tensors"]["p_lm"], c_l=b_mix_a["tensors"]["c_l"],
    )
    mix_a_vs_base = _tensor_diff_metrics(x_mix_a, x0_cached)
    mix_a_vs_true = _tensor_diff_metrics(x_mix_a, x_steered)
    _require(mix_a_vs_base["max_abs_diff"] > 0.0 and mix_a_vs_true["max_abs_diff"] > 0.0,
             "Mixed stale A did not produce expected non-zero divergence")
    mix_a_err = None
    try:
        run_denoiser_verified(
            distogram_head=dhead, diffusion_module=dmod, feat=feat,
            s_inputs=s_inputs, s_trunk=s_trunk, expected_zz=zz_steered, x_noisy=x_noisy, t_hat=t_hat,
            bundle=b_mix_a, expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
            expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
        )
    except ValueError as e:
        mix_a_err = str(e)
    _require(mix_a_err is not None and "p_lm" in mix_a_err, f"Failed to reject mixed stale A: {mix_a_err}")

    # 2c) Mixed stale B: OLD pair_z + NEW p_lm
    b_mix_b = copy.deepcopy(b_steered)
    b_mix_b["tensors"]["pair_z"] = b0["tensors"]["pair_z"].clone()
    b_mix_b["provenance"]["pair_z_sha"] = sha256_tensor(b_mix_b["tensors"]["pair_z"])
    x_mix_b = _run_denoiser_unverified_for_negative_demo(
        dmod, feat, s_inputs, s_trunk, x_noisy, t_hat,
        z_trunk=None, pair_z=b_mix_b["tensors"]["pair_z"], p_lm=b_mix_b["tensors"]["p_lm"], c_l=b_mix_b["tensors"]["c_l"],
    )
    mix_b_vs_base = _tensor_diff_metrics(x_mix_b, x0_cached)
    mix_b_vs_true = _tensor_diff_metrics(x_mix_b, x_steered)
    _require(mix_b_vs_base["max_abs_diff"] > 0.0 and mix_b_vs_true["max_abs_diff"] > 0.0,
             "Mixed stale B did not produce expected non-zero divergence")
    mix_b_err = None
    try:
        run_denoiser_verified(
            distogram_head=dhead, diffusion_module=dmod, feat=feat,
            s_inputs=s_inputs, s_trunk=s_trunk, expected_zz=zz_steered, x_noisy=x_noisy, t_hat=t_hat,
            bundle=b_mix_b, expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
            expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
        )
    except ValueError as e:
        mix_b_err = str(e)
    _require(mix_b_err is not None and "pair_z" in mix_b_err, f"Failed to reject mixed stale B: {mix_b_err}")

    gate_results["test2"] = True
    tests["test2_two_layer_stale_cache_detection"] = {
        "passed": True,
        "full_stale": {
            "logits_diff_on_new_zz": _tensor_diff_metrics(b_steered["tensors"]["logits"], b0["tensors"]["logits"])["max_abs_diff"],
            "stale_bundle_x_out_diff_vs_base_computed": stale_full_x_diff["max_abs_diff"],
            "rejected_reason": stale_full_err,
        },
        "mixed_new_pc_old_plm": {
            "x_out_diff_vs_base_proving_x_out_change_insufficient": mix_a_vs_base["max_abs_diff"],
            "x_out_error_vs_true_full_rebuild": mix_a_vs_true["max_abs_diff"],
            "rejected_reason": mix_a_err,
        },
        "mixed_old_pc_new_plm": {
            "x_out_diff_vs_base": mix_b_vs_base["max_abs_diff"],
            "x_out_error_vs_true_full_rebuild": mix_b_vs_true["max_abs_diff"],
            "rejected_reason": mix_b_err,
        },
    }

    # --- TEST 3: Readout-only edit & uniform bin-offset (ALL diffs computed from tensors!) ---
    g_ro = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]) + 303)
    b_ro = copy.deepcopy(b0)
    b_ro["tensors"]["logits"] = b0["tensors"]["logits"] + torch.randn(b0["tensors"]["logits"].shape, generator=g_ro, dtype=torch.float32)
    x_ro = _run_denoiser_unverified_for_negative_demo(
        dmod, feat, s_inputs, s_trunk, x_noisy, t_hat,
        z_trunk=None, pair_z=b_ro["tensors"]["pair_z"], p_lm=b_ro["tensors"]["p_lm"], c_l=b_ro["tensors"]["c_l"],
    )
    ro_logits_d = _tensor_diff_metrics(b_ro["tensors"]["logits"], b0["tensors"]["logits"])["max_abs_diff"]
    ro_probs_d = _tensor_diff_metrics(torch.softmax(b_ro["tensors"]["logits"], dim=-1), probs0)["max_abs_diff"]
    ro_pz_d = _tensor_diff_metrics(b_ro["tensors"]["pair_z"], b0["tensors"]["pair_z"])["max_abs_diff"]
    ro_plm_d = _tensor_diff_metrics(b_ro["tensors"]["p_lm"], b0["tensors"]["p_lm"])["max_abs_diff"]
    ro_cl_d = _tensor_diff_metrics(b_ro["tensors"]["c_l"], b0["tensors"]["c_l"])["max_abs_diff"]
    ro_x_d = _tensor_diff_metrics(x_ro, x0_cached)["max_abs_diff"]
    _require(ro_logits_d > 0.0 and ro_probs_d > 0.0, "Readout edit was zero")
    _require(ro_pz_d == 0.0 and ro_plm_d == 0.0 and ro_cl_d == 0.0 and ro_x_d == 0.0,
             f"Readout-only edit leaked into diffusion: {(ro_pz_d, ro_plm_d, ro_cl_d, ro_x_d)}")
    # Also verify StrictConditioningBundle rejects a mutated logits tensor!
    ro_bundle_rejected = None
    try:
        verify_strict_conditioning_bundle(
            b_ro, distogram_head=dhead, diffusion_module=dmod, feat=feat, expected_zz=zz_base,
            expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
            expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
        )
    except ValueError as e:
        ro_bundle_rejected = str(e)
    _require(ro_bundle_rejected is not None, "StrictConditioningBundle failed to reject tampered logits")
    logits_shift = b0["tensors"]["logits"] + 2.5
    probs_shift = torch.softmax(logits_shift, dim=-1)
    shift_l_d = _tensor_diff_metrics(logits_shift, b0["tensors"]["logits"])["max_abs_diff"]
    shift_p_d = _tensor_diff_metrics(probs_shift, probs0)["max_abs_diff"]
    _require(shift_l_d > 2.4 and shift_p_d <= 1e-6, "Uniform bin offset check failed")
    gate_results["test3"] = True
    tests["test3_readout_only_and_bin_offset"] = {
        "passed": True,
        "direct_logits_edit_computed": {
            "logits_max_abs_diff": ro_logits_d,
            "probs_max_abs_diff": ro_probs_d,
            "pair_z_max_abs_diff": ro_pz_d,
            "p_lm_max_abs_diff": ro_plm_d,
            "c_l_max_abs_diff": ro_cl_d,
            "x_out_max_abs_diff": ro_x_d,
            "strict_bundle_rejects_mutated_logits": ro_bundle_rejected,
        },
        "uniform_bin_offset_plus_2p5": {
            "logits_max_abs_diff": shift_l_d,
            "probs_max_abs_diff": shift_p_d,
        },
    }

    # --- TEST 4: Antisymmetric Δz (readout cancellation + explicit assertions) ---
    dz_anti = 0.5 * (raw_probe - raw_probe.transpose(0, 1)) * cross_mask
    anti_norm = float(torch.linalg.vector_norm(dz_anti).item())
    anti_resid = float(torch.linalg.vector_norm(dz_anti + dz_anti.transpose(0, 1)).item())
    _require(anti_norm > 0.0 and anti_resid <= 1e-6, "Bad antisymmetric probe")
    b_anti = build_strict_conditioning_bundle(
        distogram_head=dhead, diffusion_module=dmod, feat=feat, zz=zz_base + dz_anti,
        target_key=target_key, msa_tape_sha=msa_tape_sha,
        model_params_sha=nd_params_sha, code_version_sha=code_ver_sha,
    )
    x_anti = run_denoiser_verified(
        distogram_head=dhead, diffusion_module=dmod, feat=feat,
        s_inputs=s_inputs, s_trunk=s_trunk, expected_zz=zz_base + dz_anti, x_noisy=x_noisy, t_hat=t_hat,
        bundle=b_anti, expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    )
    anti_out = {
        "logits": _tensor_diff_metrics(b_anti["tensors"]["logits"], b0["tensors"]["logits"]),
        "probs": _tensor_diff_metrics(torch.softmax(b_anti["tensors"]["logits"], dim=-1), probs0),
        "pair_z": _tensor_diff_metrics(b_anti["tensors"]["pair_z"], b0["tensors"]["pair_z"]),
        "p_lm": _tensor_diff_metrics(b_anti["tensors"]["p_lm"], b0["tensors"]["p_lm"]),
        "c_l": _tensor_diff_metrics(b_anti["tensors"]["c_l"], b0["tensors"]["c_l"]),
        "x_out": _tensor_diff_metrics(x_anti, x0_cached),
    }
    _require(anti_out["logits"]["max_abs_diff"] <= 1e-6 and anti_out["probs"]["max_abs_diff"] <= 1e-6,
             f"Test 4 readout cancellation failed: {anti_out['logits']}")
    _require(anti_out["c_l"]["max_abs_diff"] == 0.0, "Test 4 cached c_l changed")
    _require(anti_out["pair_z"]["max_abs_diff"] > 0.0 and anti_out["p_lm"]["max_abs_diff"] > 0.0 and anti_out["x_out"]["max_abs_diff"] > 0.0,
             "Test 4 expected non-zero downstream response on this synthetic instance")
    gate_results["test4"] = True
    tests["test4_antisymmetric_dz_readout_cancellation"] = {
        "passed": True,
        "dz_frobenius_norm": anti_norm,
        "antisymmetry_residual_norm": anti_resid,
        "outputs": anti_out,
        "note": "Readout cancels in L+L^T; non-zero pair_z/p_lm/x_out is instance-level existence evidence only (different-norm probes do NOT establish sensitivity ranking).",
    }

    # --- TEST 5: Symmetric W_dist Nullspace Δz ---
    dz_null_raw = torch.einsum("ijc,cd->ijd", dz_sym_probe, P_null)
    dz_null = 0.5 * (dz_null_raw + dz_null_raw.transpose(0, 1)) * cross_mask
    null_norm = float(torch.linalg.vector_norm(dz_null).item())
    sym_resid_null = float(torch.linalg.vector_norm(dz_null - dz_null.transpose(0, 1)).item())
    w_dz_null_resid = float(torch.linalg.vector_norm(torch.einsum("oc,ijc->ijo", W_nd, dz_null)).item())
    _require(null_norm > 0.0 and sym_resid_null <= 1e-6 and w_dz_null_resid <= 1e-5, "Bad nullspace probe")
    b_null = build_strict_conditioning_bundle(
        distogram_head=dhead, diffusion_module=dmod, feat=feat, zz=zz_base + dz_null,
        target_key=target_key, msa_tape_sha=msa_tape_sha,
        model_params_sha=nd_params_sha, code_version_sha=code_ver_sha,
    )
    x_null = run_denoiser_verified(
        distogram_head=dhead, diffusion_module=dmod, feat=feat,
        s_inputs=s_inputs, s_trunk=s_trunk, expected_zz=zz_base + dz_null, x_noisy=x_noisy, t_hat=t_hat,
        bundle=b_null, expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    )
    null_out = {
        "logits": _tensor_diff_metrics(b_null["tensors"]["logits"], b0["tensors"]["logits"]),
        "probs": _tensor_diff_metrics(torch.softmax(b_null["tensors"]["logits"], dim=-1), probs0),
        "pair_z": _tensor_diff_metrics(b_null["tensors"]["pair_z"], b0["tensors"]["pair_z"]),
        "p_lm": _tensor_diff_metrics(b_null["tensors"]["p_lm"], b0["tensors"]["p_lm"]),
        "c_l": _tensor_diff_metrics(b_null["tensors"]["c_l"], b0["tensors"]["c_l"]),
        "x_out": _tensor_diff_metrics(x_null, x0_cached),
    }
    _require(null_out["logits"]["max_abs_diff"] <= 1e-6 and null_out["probs"]["max_abs_diff"] <= 1e-6,
             f"Test 5 readout cancellation failed: {null_out['logits']}")
    _require(null_out["c_l"]["max_abs_diff"] == 0.0, "Test 5 cached c_l changed")
    _require(null_out["pair_z"]["max_abs_diff"] > 0.0 and null_out["p_lm"]["max_abs_diff"] > 0.0 and null_out["x_out"]["max_abs_diff"] > 0.0,
             "Test 5 expected non-zero downstream response on this synthetic instance")
    gate_results["test5"] = True
    tests["test5_symmetric_nullspace_dz"] = {
        "passed": True,
        "dz_frobenius_norm": null_norm,
        "symmetry_residual_norm": sym_resid_null,
        "W_dist_nullspace_residual_norm": w_dz_null_resid,
        "outputs": null_out,
        "note": "Distinct control role from readout-only edit; instance-level existence evidence only.",
    }

    # --- TEST 6: Symmetric W_dist Row-Space Δz Propagates ---
    row_norm = float(torch.linalg.vector_norm(dz_row).item())
    sym_resid_row = float(torch.linalg.vector_norm(dz_row - dz_row.transpose(0, 1)).item())
    _require(row_norm > 0.0 and sym_resid_row <= 1e-6, "Bad row-space probe")
    row_out = {
        "logits": _tensor_diff_metrics(b_steered["tensors"]["logits"], b0["tensors"]["logits"]),
        "probs": _tensor_diff_metrics(torch.softmax(b_steered["tensors"]["logits"], dim=-1), probs0),
        "pair_z": _tensor_diff_metrics(b_steered["tensors"]["pair_z"], b0["tensors"]["pair_z"]),
        "p_lm": _tensor_diff_metrics(b_steered["tensors"]["p_lm"], b0["tensors"]["p_lm"]),
        "c_l": _tensor_diff_metrics(b_steered["tensors"]["c_l"], b0["tensors"]["c_l"]),
        "x_out": _tensor_diff_metrics(x_steered, x0_cached),
    }
    _require(row_out["logits"]["max_abs_diff"] > 0.0 and row_out["probs"]["max_abs_diff"] > 0.0
             and row_out["pair_z"]["max_abs_diff"] > 0.0 and row_out["p_lm"]["max_abs_diff"] > 0.0
             and row_out["x_out"]["max_abs_diff"] > 0.0 and row_out["c_l"]["max_abs_diff"] == 0.0,
             f"Test 6 propagation check failed: {row_out}")
    _require(b_steered["provenance"]["source_z_sha"] != b0["provenance"]["source_z_sha"]
             and b_steered["provenance"]["logits_sha"] != b0["provenance"]["logits_sha"]
             and b_steered["provenance"]["pair_z_sha"] != b0["provenance"]["pair_z_sha"]
             and b_steered["provenance"]["p_lm_sha"] != b0["provenance"]["p_lm_sha"]
             and b_steered["provenance"]["c_l_sha"] == b0["provenance"]["c_l_sha"]
             and sha256_tensor(x_steered) != sha256_tensor(x0_cached),
             "Test 6 digest separation check failed")
    gate_results["test6"] = True
    tests["test6_symmetric_rowspace_dz_propagates"] = {
        "passed": True,
        "dz_frobenius_norm": row_norm,
        "symmetry_residual_norm": sym_resid_row,
        "outputs": row_out,
        "digests": {
            "base_z_sha16": b0["provenance"]["source_z_sha"][:16],
            "steered_z_sha16": b_steered["provenance"]["source_z_sha"][:16],
            "base_logits_sha16": b0["provenance"]["logits_sha"][:16],
            "steered_logits_sha16": b_steered["provenance"]["logits_sha"][:16],
            "base_pair_z_sha16": b0["provenance"]["pair_z_sha"][:16],
            "steered_pair_z_sha16": b_steered["provenance"]["pair_z_sha"][:16],
            "base_p_lm_sha16": b0["provenance"]["p_lm_sha"][:16],
            "steered_p_lm_sha16": b_steered["provenance"]["p_lm_sha"][:16],
            "base_c_l_sha16": b0["provenance"]["c_l_sha"][:16],
            "steered_c_l_sha16": b_steered["provenance"]["c_l_sha"][:16],
            "base_x_out_sha16": sha256_tensor(x0_cached)[:16],
            "steered_x_out_sha16": sha256_tensor(x_steered)[:16],
        },
    }

    # --- TEST 7: Cache Provenance & Metadata Tamper Rejection (8 Distinct Negative Cases) ---
    neg_cases: Dict[str, str] = {}
    def _expect_reject(name: str, fn) -> None:
        try:
            fn()
        except ValueError as e:
            neg_cases[name] = str(e)
            return
        raise AssertionError(f"Negative test {name} was NOT rejected!")

    b_leg = {"target_key": target_key, "msa_tape_sha": msa_tape_sha, "tensors": b0["tensors"]}
    _expect_reject("legacy_missing_schema_and_hashes", lambda: verify_strict_conditioning_bundle(
        b_leg, distogram_head=dhead, diffusion_module=dmod, feat=feat, expected_zz=zz_base,
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    ))
    _expect_reject("mismatched_msa_tape_sha", lambda: verify_strict_conditioning_bundle(
        b0, distogram_head=dhead, diffusion_module=dmod, feat=feat, expected_zz=zz_base,
        expected_target_key=target_key, expected_msa_tape_sha="0" * 64,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    ))
    b_spoof = copy.deepcopy(b_steered)
    b_spoof["tensors"]["pair_z"] = b0["tensors"]["pair_z"].clone()
    _expect_reject("spoofed_tags_on_old_payload", lambda: verify_strict_conditioning_bundle(
        b_spoof, distogram_head=dhead, diffusion_module=dmod, feat=feat, expected_zz=zz_steered,
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    ))
    feat_relp2 = copy.deepcopy(feat)
    feat_relp2["relp"] = feat["relp"] + 0.1
    _expect_reject("same_z_changed_relp", lambda: verify_strict_conditioning_bundle(
        b0, distogram_head=dhead, diffusion_module=dmod, feat=feat_relp2, expected_zz=zz_base,
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    ))
    feat_atom2 = copy.deepcopy(feat)
    feat_atom2["ref_pos"] = feat["ref_pos"] + 0.5
    feat_atom2 = update_input_feature_dict(feat_atom2)
    _expect_reject("same_z_changed_atom_ref_feats", lambda: verify_strict_conditioning_bundle(
        b0, distogram_head=dhead, diffusion_module=dmod, feat=feat_atom2, expected_zz=zz_base,
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    ))
    b_dt = copy.deepcopy(b0)
    b_dt["tensors"]["pair_z"] = b0["tensors"]["pair_z"].double()
    _expect_reject("wrong_dtype_payload", lambda: verify_strict_conditioning_bundle(
        b_dt, distogram_head=dhead, diffusion_module=dmod, feat=feat, expected_zz=zz_base,
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    ))
    # 7g) Tampered shapes_dtypes["zz"] metadata (Codex #1 §97 #4!)
    b_zzmeta = copy.deepcopy(b0)
    b_zzmeta["provenance"]["shapes_dtypes"]["zz"]["shape"] = [-1]
    _expect_reject("tampered_shapes_dtypes_zz_metadata", lambda: verify_strict_conditioning_bundle(
        b_zzmeta, distogram_head=dhead, diffusion_module=dmod, feat=feat, expected_zz=zz_base,
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    ))
    # 7h) Missing shapes_dtypes["zz"] key
    b_zzmiss = copy.deepcopy(b0)
    del b_zzmiss["provenance"]["shapes_dtypes"]["zz"]
    _expect_reject("missing_shapes_dtypes_zz_key", lambda: verify_strict_conditioning_bundle(
        b_zzmiss, distogram_head=dhead, diffusion_module=dmod, feat=feat, expected_zz=zz_base,
        expected_target_key=target_key, expected_msa_tape_sha=msa_tape_sha,
        expected_model_params_sha=nd_params_sha, expected_code_version_sha=code_ver_sha,
    ))
    _require(len(neg_cases) == 8, "Expected 8 negative rejections")
    gate_results["test7"] = True
    tests["test7_cache_provenance_tamper_rejected"] = {
        "passed": True,
        "n_negative_cases_rejected": len(neg_cases),
        "rejections": neg_cases,
    }

    # --- TEST 8: Real Parser + Real ConfidenceHead / sample_confidence + Opposite-Order Selector Isolation ---
    t8 = run_test8_rep_atom_and_ranking(cfg, feat, dhead, ch, s_inputs, s_trunk, zz_base, zz_steered, cand_y)
    gate_results["test8"] = bool(t8["passed"])
    tests["test8_rep_atom_and_ranking_split"] = t8

    all_passed = bool(all(gate_results.values()) and len(gate_results) == 10)
    _require(all_passed, f"Not all Stage-0 v2 gates passed: {gate_results}")

    report = {
        "schema": "phase5_card2c_stage0_conditioning_audit_v2",
        "uid": uid,
        "script_sha256": code_ver_sha,
        "prelock_sha256": sha256_file(C2C / "PHASE5_CARD2C_STAGE0_CONDITIONING_AUDIT_PRELOCK_v1.md"),
        "environment_and_upstream_provenance": env_info,
        "prefixed_synthetic_config": cfg,
        "local_window_covers_all_tested_pairs": bool(cfg["n_atom"] <= cfg["local_window_n_queries"] and cfg["n_atom"] <= cfg["local_window_n_keys"]),
        "default_init_degenerate_control": default_init_control,
        "non_degenerate_synthetic_setup": {
            "model_params_sha": nd_params_sha,
            "n_zero_init_params_overridden": len(modified_params),
            "n_actual_state_dict_tensors_changed_A_to_B": len(actual_changed_keys),
            "exact_match_changed_eq_overridden": (set(actual_changed_keys) == set(modified_params)),
            "overridden_params": modified_params,
            "distogram_W_shape": list(W_nd.shape),
            "distogram_W_rank": rank_W_nd,
            "distogram_W_singular_values_min_max": [round(float(svals.min().item()), 6), round(float(svals.max().item()), 6)],
        },
        "gate_results": gate_results,
        "tests": tests,
        "software_evidence_vs_unverified_scope": {
            "verified_in_stage0_v2_software_audit": [
                "Deterministic multi-RNG initialization (Python, NumPy/SciPy truncnorm, Torch) + Stage A->B deepcopy confirming exact 86-parameter diff set (0 unintended drift across 74 non-zero tensors).",
                "Verified exact 0.0 parity across ALL 4 cached/uncached DiffusionModule forward combinations and exact 0.0 zero-edit replay.",
                "Verified StrictConditioningBundle + run_denoiser_verified catches full stale cache, both mixed-layer stale caches (new pc + old p_lm and old pc + new p_lm), spoofed tags, legacy caches, changed relp/atom features, and tampered/missing shapes_dtypes['zz'] metadata.",
                "Verified readout-only edit leaves diffusion tensors computed-0.0 unchanged; antisymmetric and W_dist-nullspace Δz cancel in DistogramHead while entering DiffusionConditioning; symmetric row-space Δz propagates across logits, probs, pair_z, p_lm, and single-step denoiser on this synthetic instance (cached c_l invariant under fixed atom features).",
                "Verified real upstream AddAtomArrayAnnot (9 cases) + real ConfidenceHead / sample_confidence component split + opposite-order synthetic selector-isolation contract.",
            ],
            "explicitly_not_verified_in_stage0_v2": [
                "Real protenix-v2.pt checkpoint weights, actual shapes/ranks/singular spectrum, or real-weight conditioning sensitivity.",
                "protenix_card2_engine.py:native_rank closure or end-to-end 200-step multi-candidate ranking.",
                "Real targets (9N9C, 8CBO, 8ZQ9), real MSAs, or any Stage-2 / sealed late targets.",
                "GPU execution, cross-model comparisons (e.g. Boltz-2), or any restraint optimization effectiveness.",
            ],
        },
        "ALL_STAGE0_AUDIT_TESTS_PASSED": all_passed,
    }

    if out_path is not None:
        out_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Phase 5 Card #2C Stage-0 v2 Deterministic Zero-GPU Conditioning Audit")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--require_nobody", action="store_true")
    args = ap.parse_args()
    rep = run_stage0_audit_v2(out_path=args.out, require_nobody=args.require_nobody)
    print(json.dumps({
        "ALL_STAGE0_AUDIT_TESTS_PASSED": rep["ALL_STAGE0_AUDIT_TESTS_PASSED"],
        "uid": rep["uid"],
        "def_params_sha16": rep["default_init_degenerate_control"]["model_params_sha"][:16],
        "nd_params_sha16": rep["non_degenerate_synthetic_setup"]["model_params_sha"][:16],
        "n_changed_A_to_B": rep["non_degenerate_synthetic_setup"]["n_actual_state_dict_tensors_changed_A_to_B"],
        "gate_results": rep["gate_results"],
    }, indent=2))


if __name__ == "__main__":
    main()
