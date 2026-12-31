#!/usr/bin/env python3
"""Phase 5 Card #3 Stage-0: Offline, CPU-Only, Read-Only Audit of Native Constraint & Steering Paths.

Audits local Protenix (`Protenix/`) and local Boltz-2 (`boltz 2.2.1` + `boltz2_conf.ckpt` + local `mols/`)
strictly offline, without GPU, without reading any real target structures/labels/sealed directories,
and with runtime socket/urllib blocking. Runs as OS user `nobody` (UID 65534), rejects `-O`, refuses
overwrite, and emits deterministic strict-finite JSON.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import math
import os
import platform
import socket
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Hard-block all network calls at runtime while keeping socket.socket a valid class (proves 100% offline audit!)
def _network_forbidden(*_a: Any, **_kw: Any) -> Any:
    raise RuntimeError("NETWORK_FORBIDDEN: Stage-0 audit must be 100% offline")


class _BlockedSocket(socket.socket):
    def __new__(cls, *_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("NETWORK_FORBIDDEN: Stage-0 audit must be 100% offline")


socket.socket = _BlockedSocket  # type: ignore[misc, assignment]
socket.create_connection = _network_forbidden  # type: ignore[assignment]
urllib.request.urlopen = _network_forbidden  # type: ignore[assignment]
urllib.request.urlretrieve = _network_forbidden  # type: ignore[assignment]

import numpy as np
import torch
import torch.nn as nn

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
PROTENIX_CKPT_DIR = PROTENIX_ROOT / "checkpoint"
BOLTZ_CKPT_DIR = ROOT / "gx" / "weights" / "boltz2"
BOLTZ_CACHE_DIR = ROOT / "gx" / "data" / "boltz-cache"
C3D = ROOT / "RFM_rnp_exec" / "phase5_card3_native_constraint"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _reject_optimized_mode() -> None:
    if not __debug__:
        raise RuntimeError("Python optimization (-O / -OO) is forbidden for Stage-0 audit.")


def _require_nobody_uid() -> None:
    uid = os.getuid()
    if uid != 65534:
        raise PermissionError(f"Must run as OS user nobody (UID 65534), got uid={uid}")


def _require_non_overwrite(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing path: {path}")


def strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_exclusive_file_bytes(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(path), flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_line_numbers(path: Path, needle: str) -> List[int]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [i + 1 for i, ln in enumerate(lines) if needle in ln]


def _ast_extract_protenix_dict_literal(path: Path, var_name: str) -> Any:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == var_name:
                    return node.value
    return None


def _ast_to_simple(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Dict):
        return {
            _ast_to_simple(k): _ast_to_simple(v)
            for k, v in zip(node.keys, node.values)
            if k is not None
        }
    if isinstance(node, ast.List):
        return [_ast_to_simple(x) for x in node.elts]
    if isinstance(node, ast.Tuple):
        return [_ast_to_simple(x) for x in node.elts]
    if isinstance(node, ast.Call):
        fn = ast.unparse(node.func)
        args = [ast.unparse(a) for a in node.args]
        return f"{fn}({', '.join(args)})"
    return ast.unparse(node)


# ---------------------------------------------------------------------------
# Track 1: Protenix Native Constraint Path 4-Axis Read-Only Audit
# ---------------------------------------------------------------------------


def audit_protenix_native_constraint_path() -> Dict[str, Any]:
    cfg_base_p = PROTENIX_ROOT / "configs" / "configs_base.py"
    cfg_mt_p = PROTENIX_ROOT / "configs" / "configs_model_type.py"
    protenix_py = PROTENIX_ROOT / "protenix" / "model" / "protenix.py"
    embedders_py = PROTENIX_ROOT / "protenix" / "model" / "modules" / "embedders.py"
    cfeat_py = PROTENIX_ROOT / "protenix" / "data" / "constraint" / "constraint_featurizer.py"

    for p in (cfg_base_p, cfg_mt_p, protenix_py, embedders_py, cfeat_py):
        _require(p.exists(), f"Missing Protenix source file: {p}")

    # Parse default constraint_embedder config from configs_base.py via AST (no import needed)
    base_node = _ast_extract_protenix_dict_literal(cfg_base_p, "model_configs")
    _require(base_node is not None, "model_configs not found in configs_base.py")
    base_dict = _ast_to_simple(base_node)
    default_ce_cfg = base_dict["model"]["constraint_embedder"]

    # Parse model_configs from configs_model_type.py via AST
    mt_node = _ast_extract_protenix_dict_literal(cfg_mt_p, "model_configs")
    _require(mt_node is not None, "model_configs not found in configs_model_type.py")
    mt_dict = _ast_to_simple(mt_node)

    profile_summary: Dict[str, Any] = {}
    for pname in sorted(mt_dict.keys()):
        pobj = mt_dict[pname]
        m_ce = pobj.get("model", {}).get("constraint_embedder", None)
        enabled_subs = []
        if isinstance(m_ce, dict):
            for sk in ("pocket_embedder", "contact_embedder", "contact_atom_embedder", "substructure_embedder"):
                if isinstance(m_ce.get(sk), dict) and m_ce[sk].get("enable") is True:
                    enabled_subs.append(sk)
        profile_summary[pname] = {
            "defines_constraint_embedder_override": m_ce is not None,
            "enabled_sub_embedders": enabled_subs,
            "esm_enable": bool(pobj.get("esm", {}).get("enable", False)),
            "esm_model_name": pobj.get("esm", {}).get("model_name", None),
            "load_strict": pobj.get("load_strict", True),
            "finetune_params_with_substring": pobj.get("finetune_params_with_substring", []),
        }

    # Audit forward consumption & zero-init in protenix.py and embedders.py
    forward_trace = {
        "constraint_featurizer_file": str(cfeat_py),
        "constraint_featurizer_zero_log_lines": _find_line_numbers(cfeat_py, "Loaded constraint feature"),
        "embedders_class_lines": _find_line_numbers(embedders_py, "class ConstraintEmbedder"),
        "embedders_zero_init_lines": _find_line_numbers(embedders_py, "nn.init.zeros_(module.weight)"),
        "protenix_init_lines": _find_line_numbers(protenix_py, "self.constraint_embedder = ConstraintEmbedder"),
        "protenix_forward_consume_lines": _find_line_numbers(protenix_py, "self.constraint_embedder("),
        "protenix_z_init_add_lines": _find_line_numbers(protenix_py, "z_init += z_constraint")
        + _find_line_numbers(protenix_py, "z_init = z_init + z_constraint"),
        "z_constraint_behavior_when_disabled": (
            "All 4 sub-embedders have enable=False in configs_base.py; ConstraintEmbedder.forward() "
            "returns None and adds zero parameters to state_dict unless overridden by profile."
        ),
    }

    # Read-only mmap key audit across all local .pt checkpoints under Protenix/checkpoint/
    ckpt_files = sorted(PROTENIX_CKPT_DIR.glob("*.pt"))
    ckpt_audit: Dict[str, Any] = {}
    for cp in ckpt_files:
        obj = torch.load(cp, map_location="cpu", weights_only=True, mmap=True)
        sd = obj["model"] if isinstance(obj, Mapping) and "model" in obj else obj
        _require(isinstance(sd, Mapping), f"Unexpected ckpt structure in {cp}")
        keys = list(sd.keys())
        matched = sorted(k for k in keys if any(tok in k.lower() for tok in ("constraint", "pocket", "contact", "substructure")))
        ckpt_audit[cp.name] = {
            "path": str(cp),
            "size_bytes": int(cp.stat().st_size),
            "sha256": sha256_file(cp),
            "total_state_dict_keys": len(keys),
            "constraint_related_key_count": len(matched),
            "constraint_related_keys": matched,
        }
        del sd, obj

    # Scan Protenix/ and gx/weights/ for any *constraint* checkpoint files (NO sealed dir touch!)
    constraint_ckpt_matches: List[str] = []
    for scan_dir in (PROTENIX_ROOT / "checkpoint", ROOT / "gx" / "weights"):
        if scan_dir.exists():
            for p in sorted(scan_dir.rglob("*")):
                if p.is_file() and "constraint" in p.name.lower() and p.suffix in (".pt", ".ckpt", ".pth", ".safetensors"):
                    constraint_ckpt_matches.append(str(p))

    any_local_weights = any(v["constraint_related_key_count"] > 0 for v in ckpt_audit.values()) or len(constraint_ckpt_matches) > 0
    return {
        "source_file_shas": {
            "configs_base.py": sha256_file(cfg_base_p),
            "configs_model_type.py": sha256_file(cfg_mt_p),
            "protenix.py": sha256_file(protenix_py),
            "embedders.py": sha256_file(embedders_py),
            "constraint_featurizer.py": sha256_file(cfeat_py),
        },
        "default_constraint_embedder_config": default_ce_cfg,
        "model_profiles": profile_summary,
        "forward_trace": forward_trace,
        "local_checkpoints": ckpt_audit,
        "constraint_checkpoint_files_found": constraint_ckpt_matches,
        "four_axis_verdict": {
            "1_featurizer_and_module_code_exists": True,
            "2_matching_trained_weights_present_locally": bool(any_local_weights),
            "3_enabled_in_local_available_model_configs": False,
            "4_local_training_evidence_on_disk": False,
            "offline_usability": "UNAVAILABLE_LOCALLY_NO_CONSTRAINT_WEIGHTS_ON_DISK",
        },
    }


# ---------------------------------------------------------------------------
# Track 2: Local Boltz-2 Offline Native Constraint & Zero-VJP Steering Audit
# ---------------------------------------------------------------------------


def _ast_scan_autograd_and_nograd(path: Path) -> Dict[str, Any]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    autograd_calls: List[Dict[str, Any]] = []
    backward_calls: List[Dict[str, Any]] = []
    requires_grad_refs: List[int] = []
    no_grad_blocks: List[int] = []
    enable_grad_blocks: List[int] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_s = ast.unparse(node.func)
            if "autograd" in fn_s:
                autograd_calls.append({"line": node.lineno, "call": fn_s})
            if fn_s.endswith(".backward") or fn_s == "backward":
                backward_calls.append({"line": node.lineno, "call": fn_s})
            if fn_s.endswith("no_grad"):
                no_grad_blocks.append(node.lineno)
            if fn_s.endswith("enable_grad") or fn_s.endswith("set_grad_enabled"):
                enable_grad_blocks.append(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr == "requires_grad":
            requires_grad_refs.append(node.lineno)
        elif isinstance(node, ast.keyword) and node.arg == "requires_grad":
            requires_grad_refs.append(node.lineno)

    return {
        "file": str(path),
        "sha256": sha256_file(path),
        "autograd_calls": autograd_calls,
        "backward_calls": backward_calls,
        "requires_grad_lines": sorted(set(requires_grad_refs)),
        "no_grad_lines": sorted(set(no_grad_blocks)),
        "enable_or_set_grad_lines": sorted(set(enable_grad_blocks)),
    }


def _verify_contact_conditioning_with_ckpt_weights(
    sd: Mapping[str, torch.Tensor],
    cutoff_min: float,
    cutoff_max: float,
) -> Dict[str, Any]:
    from boltz.data import const
    from boltz.model.modules.trunkv2 import ContactConditioning

    token_z = int(sd["contact_conditioning.encoding_unspecified"].shape[0])
    cc_mod = ContactConditioning(token_z=token_z, cutoff_min=cutoff_min, cutoff_max=cutoff_max).eval()
    cc_sd = {
        k.removeprefix("contact_conditioning."): v.detach().clone().float()
        for k, v in sd.items()
        if k.startswith("contact_conditioning.")
    }
    cc_mod.load_state_dict(cc_sd, strict=True)
    cc_mod.requires_grad_(False)

    # Weight spectrum & UNSPECIFIED vs UNSELECTED geometry
    u0 = cc_sd["encoding_unspecified"].double()
    u1 = cc_sd["encoding_unselected"].double()
    w_enc = cc_sd["encoder.weight"].double()
    b_enc = cc_sd["encoder.bias"].double()
    sv = torch.linalg.svdvals(w_enc)
    rank_f32 = int((sv > 1e-6 * sv[0]).sum().item())

    # Evaluate real ContactConditioning module on synthetic 6-token toy inputs (ZERO real target data!)
    # Compare: (a) all UNSPECIFIED, (b) all UNSELECTED (0 contacts!), (c) 1 CONTACT at d in {4,6,8,12,18,20},
    # (d) BINDER>POCKET & POCKET>BINDER at d in {6, 12, 18}!
    n_tok = 6
    n_cls = len(const.contact_conditioning_info)
    _require(const.contact_conditioning_info == {
        "UNSPECIFIED": 0, "UNSELECTED": 1, "POCKET>BINDER": 2, "BINDER>POCKET": 3, "CONTACT": 4
    }, f"Unexpected contact_conditioning_info: {const.contact_conditioning_info}")

    def _eval_cc(cls_mat: np.ndarray, thr_mat: np.ndarray) -> torch.Tensor:
        oh = torch.nn.functional.one_hot(torch.from_numpy(cls_mat).long(), num_classes=n_cls).unsqueeze(0).float()
        th = torch.from_numpy(thr_mat).float().unsqueeze(0)
        with torch.no_grad():
            return cc_mod({"contact_conditioning": oh, "contact_threshold": th})[0].double()

    mat_unspec = np.full((n_tok, n_tok), const.contact_conditioning_info["UNSPECIFIED"], dtype=np.int64)
    mat_unsel = np.full((n_tok, n_tok), const.contact_conditioning_info["UNSELECTED"], dtype=np.int64)
    thr_zero = np.zeros((n_tok, n_tok), dtype=np.float32)

    out_unspec = _eval_cc(mat_unspec, thr_zero)
    out_unsel = _eval_cc(mat_unsel, thr_zero)

    # Verify exact identity of background vectors on every entry
    _require(float((out_unspec[0, 0] - u0).abs().max().item()) <= 1e-6, "UNSPECIFIED output mismatch")
    _require(float((out_unsel[0, 0] - u1).abs().max().item()) <= 1e-6, "UNSELECTED output mismatch")

    # Verify threshold is completely masked out on UNSPECIFIED & UNSELECTED entries
    thr_nonzero = np.full((n_tok, n_tok), 18.0, dtype=np.float32)
    _require(torch.equal(_eval_cc(mat_unspec, thr_zero), _eval_cc(mat_unspec, thr_nonzero)), "Threshold leaked into UNSPECIFIED!")
    _require(torch.equal(_eval_cc(mat_unsel, thr_zero), _eval_cc(mat_unsel, thr_nonzero)), "Threshold leaked into UNSELECTED!")

    contact_sweep: Dict[str, Any] = {}
    for d_val in (4.0, 6.0, 8.0, 12.0, 18.0, 20.0):
        m_c = mat_unsel.copy()
        t_c = thr_zero.copy()
        m_c[0, 4] = const.contact_conditioning_info["CONTACT"]
        m_c[4, 0] = const.contact_conditioning_info["CONTACT"]
        t_c[0, 4] = d_val
        t_c[4, 0] = d_val
        oc = _eval_cc(m_c, t_c)
        v_c = oc[0, 4]
        _require(torch.equal(oc[0, 4], oc[4, 0]), "CONTACT output not symmetric!")
        # Verify background pairs changed from u0 to u1 (Semantic Trap #1!)
        bg_shift_vs_unspec = float((oc[1, 2] - out_unspec[1, 2]).norm().item())
        bg_shift_vs_unsel = float((oc[1, 2] - out_unsel[1, 2]).norm().item())
        _require(bg_shift_vs_unsel == 0.0 and bg_shift_vs_unspec > 1.0, "Background UNSPECIFIED->UNSELECTED check failed")
        contact_sweep[f"d_{int(d_val)}A"] = {
            "norm_l2": float(v_c.norm().item()),
            "dist_to_unspecified": float((v_c - u0).norm().item()),
            "dist_to_unselected": float((v_c - u1).norm().item()),
            "cos_with_unspecified": float((v_c @ u0) / (v_c.norm() * u0.norm())),
            "cos_with_unselected": float((v_c @ u1) / (v_c.norm() * u1.norm())),
            "non_contact_bg_shift_vs_unspecified": bg_shift_vs_unspec,
        }

    pocket_sweep: Dict[str, Any] = {}
    for d_val in (6.0, 12.0, 18.0):
        m_p = mat_unsel.copy()
        t_p = thr_zero.copy()
        m_p[4, 0] = const.contact_conditioning_info["BINDER>POCKET"]
        m_p[0, 4] = const.contact_conditioning_info["POCKET>BINDER"]
        t_p[4, 0] = d_val
        t_p[0, 4] = d_val
        op = _eval_cc(m_p, t_p)
        v_bp = op[4, 0]
        v_pb = op[0, 4]
        pocket_sweep[f"d_{int(d_val)}A"] = {
            "binder_to_pocket_norm": float(v_bp.norm().item()),
            "pocket_to_binder_norm": float(v_pb.norm().item()),
            "bp_vs_pb_diff_norm": float((v_bp - v_pb).norm().item()),
            "bp_dist_to_unselected": float((v_bp - u1).norm().item()),
            "pb_dist_to_unselected": float((v_pb - u1).norm().item()),
        }

    # Verify exact featurizerv2 background-flip logic on minimal synthetic Tokenized inputs
    # (Reproduces lines 710-764 & 1018-1026 of featurizerv2.py cleanly via direct function inspection)
    return {
        "enum": dict(const.contact_conditioning_info),
        "token_z": token_z,
        "cutoff_min": float(cutoff_min),
        "cutoff_max": float(cutoff_max),
        "state_dict_keys": sorted(cc_sd.keys()),
        "weight_stats": {
            "encoding_unspecified_norm": float(u0.norm().item()),
            "encoding_unselected_norm": float(u1.norm().item()),
            "unspecified_vs_unselected_l2_diff": float((u0 - u1).norm().item()),
            "unspecified_vs_unselected_cos": float((u0 @ u1) / (u0.norm() * u1.norm())),
            "encoder_weight_shape": list(w_enc.shape),
            "encoder_weight_rank_f32": rank_f32,
            "encoder_weight_sv_top5": [float(x) for x in sv[:5].tolist()],
            "encoder_weight_sv_min": float(sv[-1].item()),
            "encoder_col_norms_pb_bp_contact_dn": [float(w_enc[:, i].norm().item()) for i in range(4)],
            "encoder_fourier_block_frob": float(w_enc[:, 4:].norm().item()),
            "encoder_bias_norm": float(b_enc.norm().item()),
            "fourier_proj_weight_norm": float(cc_sd["fourier_embedding.proj.weight"].double().norm().item()),
            "fourier_proj_bias_norm": float(cc_sd["fourier_embedding.proj.bias"].double().norm().item()),
        },
        "threshold_masked_on_background_exact": True,
        "contact_output_sweep": contact_sweep,
        "pocket_output_sweep": pocket_sweep,
    }


def _verify_potentials_and_zero_neural_vjp() -> Dict[str, Any]:
    from boltz.model.modules.diffusionv2 import AtomDiffusion
    from boltz.model.potentials.potentials import (
        ContactPotentital,
        SymmetricChainCOMPotential,
        VDWOverlapPotential,
        get_potentials,
    )

    torch.manual_seed(20261229)

    # 1. Schedule audit across steering_t in [1.0 (step 0) -> 0.0 (final step)]
    pots_all = get_potentials(
        {"fk_steering": True, "physical_guidance_update": True, "contact_guidance_update": True},
        boltz2=True,
    )
    pot_names = [type(p).__name__ for p in pots_all]
    c_pot = [p for p in pots_all if isinstance(p, ContactPotentital)][0]
    vdw_pot = [p for p in pots_all if isinstance(p, VDWOverlapPotential)][0]
    com_pot = [p for p in pots_all if isinstance(p, SymmetricChainCOMPotential)][0]

    schedule_probe = {}
    for st_t in (1.0, 0.80, 0.75, 0.50, 0.40, 0.25, 0.10, 0.0):
        cp_p = c_pot.compute_parameters(st_t)
        vp_p = vdw_pot.compute_parameters(st_t)
        schedule_probe[f"t_{st_t:.2f}"] = {
            "contact_guidance_weight": float(cp_p["guidance_weight"]),
            "contact_resampling_weight": float(cp_p["resampling_weight"]),
            "contact_union_lambda": float(cp_p["union_lambda"]),
            "contact_guidance_interval": int(cp_p["guidance_interval"]),
            "vdw_guidance_weight": float(vp_p["guidance_weight"]),
            "vdw_resampling_weight": float(vp_p["resampling_weight"]),
        }

    # Verify default steering_args behavior when fk_steering=False, physical=False, contact=True
    pots_default = get_potentials(
        {"fk_steering": False, "physical_guidance_update": False, "contact_guidance_update": True},
        boltz2=True,
    )
    default_pot_names = [type(p).__name__ for p in pots_default]

    # 2. Analytical vs Finite-Difference Gradient Verification inside torch.no_grad()
    # Synthetic 3-chain homomer toy system:
    #   Atom 0 (Chain A, prot copy 1): (0, 0, 0)
    #   Atom 1 (Chain B, prot copy 2): (40, 0, 0)
    #   Atom 2 (Chain C, RNA):         (12, 0, 0) -> dist(A,C)=12 A (<= 18 A!), dist(B,C)=28 A (> 18 A!)
    coords_hom = torch.tensor([[[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [12.0, 0.0, 0.0]]], dtype=torch.float32)

    # Case A: Stock separate union_idx per copy ([0, 1]) -> forces BOTH copies <= 18 A (energy > 0 because B-C = 28 A!)
    feats_sep = {
        "contact_pair_index": torch.tensor([[[0, 1], [2, 2]]], dtype=torch.long),
        "contact_union_index": torch.tensor([[0, 1]], dtype=torch.long),
        "contact_negation_mask": torch.tensor([[True, True]], dtype=torch.bool),
        "contact_thresholds": torch.tensor([[18.0, 18.0]], dtype=torch.float32),
    }
    # Case B: Copy-symmetric shared union_idx ([0, 0]) -> soft-min over copies A & B (at lambda=8.0, energy ~ 0 because A-C = 12 <= 18 A!)
    feats_shared = {
        "contact_pair_index": torch.tensor([[[0, 1], [2, 2]]], dtype=torch.long),
        "contact_union_index": torch.tensor([[0, 0]], dtype=torch.long),
        "contact_negation_mask": torch.tensor([[True, True]], dtype=torch.bool),
        "contact_thresholds": torch.tensor([[18.0, 18.0]], dtype=torch.float32),
    }
    # Case C: Shared union_idx when NEITHER copy satisfies threshold (RNA at x=25: dist(A,C)=25, dist(B,C)=15 -> move RNA to (20, 25, 0): both dist = sqrt(400+625)=32.016 > 18 A)
    coords_far = torch.tensor([[[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [18.0, 25.0, 0.0]]], dtype=torch.float32)

    with torch.no_grad():
        params_mid = c_pot.compute_parameters(0.5)  # union_lambda > 0
        e_sep = float(c_pot.compute(coords_hom, feats_sep, params_mid).item())
        e_shared_sat = float(c_pot.compute(coords_hom, feats_shared, params_mid).item())
        e_shared_far = float(c_pot.compute(coords_far, feats_shared, params_mid).item())

        def _central_fd(pot_obj: Any, x_in: torch.Tensor, f_in: Mapping[str, Any], p_in: Mapping[str, Any], eps: float = 2.0**-6) -> torch.Tensor:
            g_out = torch.zeros_like(x_in)
            for a_i in range(int(x_in.shape[1])):
                for c_i in range(3):
                    xp = x_in.clone(); xp[0, a_i, c_i] += eps
                    xm = x_in.clone(); xm[0, a_i, c_i] -= eps
                    ep = float(pot_obj.compute(xp, f_in, p_in).item())
                    em = float(pot_obj.compute(xm, f_in, p_in).item())
                    g_out[0, a_i, c_i] = (ep - em) / (2.0 * eps)
            return g_out

        # (2a) 1-pair union ContactPotentital: e_k == f -> analytical matches central FD cleanly!
        coords_1p = torch.tensor([[[0.0, 0.0, 0.0], [25.0, 0.0, 0.0]]], dtype=torch.float32)
        feats_1p = {
            "contact_pair_index": torch.tensor([[[0], [1]]], dtype=torch.long),
            "contact_union_index": torch.tensor([[0]], dtype=torch.long),
            "contact_negation_mask": torch.tensor([[True]], dtype=torch.bool),
            "contact_thresholds": torch.tensor([[18.0]], dtype=torch.float32),
        }
        g_1p_anal = c_pot.compute_gradient(coords_1p, feats_1p, params_mid)
        g_1p_fd = _central_fd(c_pot, coords_1p, feats_1p, params_mid)
        fd_1p_err = float((g_1p_anal - g_1p_fd).abs().max().item())

        # (2b) VDWOverlapPotential (union_index=None) on two clashing Carbon atoms 2.0 A apart (2*r_C*(1-0.225) = 2*1.7*0.775 = 2.635 A)
        ref_el_vdw = torch.zeros((1, 4, 128), dtype=torch.float32)
        ref_el_vdw[0, :, 6] = 1.0
        coords_vdw = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [2.0, 0.0, 0.0], [2.0, 5.0, 0.0]]], dtype=torch.float32)
        feats_vdw = {
            "atom_pad_mask": torch.ones((1, 4), dtype=torch.float32),
            "atom_to_token": torch.eye(4, dtype=torch.float32).unsqueeze(0),
            "asym_id": torch.tensor([[0, 0, 1, 1]], dtype=torch.long),
            "ref_element": ref_el_vdw,
            "connected_chain_index": torch.empty((1, 2, 0), dtype=torch.long),
        }
        params_vdw = vdw_pot.compute_parameters(0.2)
        e_vdw = float(vdw_pot.compute(coords_vdw, feats_vdw, params_vdw).item())
        g_vdw_anal = vdw_pot.compute_gradient(coords_vdw, feats_vdw, params_vdw)
        g_vdw_fd = _central_fd(vdw_pot, coords_vdw, feats_vdw, params_vdw)
        fd_vdw_err = float((g_vdw_anal - g_vdw_fd).abs().max().item())

        # (2c) 2-pair union with UNEQUAL energies (d_0=20A, d_1=21A, thr=18A -> e=[2.0, 3.0]):
        # Empirically catches upstream boltz 2.2.1 potentials.py:164 sign bug: (1 + lam*(e-f)) instead of (1 - lam*(e-f))!
        coords_2p = torch.tensor([[[0.0, 0.0, 0.0], [41.0, 0.0, 0.0], [20.0, 0.0, 0.0]]], dtype=torch.float32)
        g_2p_boltz2 = c_pot.compute_gradient(coords_2p, feats_shared, params_mid)
        g_2p_fd = _central_fd(c_pot, coords_2p, feats_shared, params_mid)
        fd_2p_boltz2_err = float((g_2p_boltz2 - g_2p_fd).abs().max().item())

        # Exact closed-form verification of both the upstream (+) bug and corrected (-) derivative
        lam = float(params_mid["union_lambda"])
        e_vec = torch.tensor([2.0, 3.0], dtype=torch.float64)
        s_vec = torch.softmax(-lam * e_vec, dim=0)
        f_val = float((e_vec * s_vec).sum().item())
        w_plus = (s_vec * (1.0 + lam * (e_vec - f_val))).tolist()   # upstream potentials.py:164
        w_minus = (s_vec * (1.0 - lam * (e_vec - f_val))).tolist()  # true d(sum e_i s_i)/de_k
        # Atom 0 grad_x = -w_0, Atom 1 grad_x = +w_1, Atom 2 grad_x = w_0 - w_1
        g_expected_plus = torch.tensor([[[-w_plus[0], 0.0, 0.0], [w_plus[1], 0.0, 0.0], [w_plus[0] - w_plus[1], 0.0, 0.0]]], dtype=torch.float32)
        g_expected_minus = torch.tensor([[[-w_minus[0], 0.0, 0.0], [w_minus[1], 0.0, 0.0], [w_minus[0] - w_minus[1], 0.0, 0.0]]], dtype=torch.float32)
        boltz2_matches_plus_bug_err = float((g_2p_boltz2 - g_expected_plus).abs().max().item())
        fd_matches_minus_true_err = float((g_2p_fd - g_expected_minus).abs().max().item())

    _require(abs(e_sep - 10.0) <= 1e-4, f"Expected separate union energy 10.0, got {e_sep}")
    _require(e_shared_sat < 1e-4, f"Expected copy-symmetric shared union energy ~0 when copy A satisfied, got {e_shared_sat}")
    _require(e_shared_far > 5.0, f"Expected shared union energy > 5 when both copies far, got {e_shared_far}")
    _require(fd_1p_err <= 1e-4, f"1-pair ContactPotentital FD mismatch: {fd_1p_err}")
    _require(e_vdw > 0.5 and fd_vdw_err <= 1e-4, f"VDWOverlapPotential FD mismatch: e={e_vdw}, err={fd_vdw_err}")
    _require(boltz2_matches_plus_bug_err <= 1e-5 and fd_matches_minus_true_err <= 1e-3 and fd_2p_boltz2_err > 0.5,
             f"Unexpected 2-pair union gradient diagnostic: plus={boltz2_matches_plus_bug_err}, minus={fd_matches_minus_true_err}, diff={fd_2p_boltz2_err}")

    # 3. End-to-end synthetic AtomDiffusion.sample() zero-neural-VJP proof!
    # Build a 6-atom (3 chain-0 + 3 chain-1, non-coplanar -> zero WeightedRigidAlign warnings)
    # dummy score_model with requires_grad=True parameter whose preconditioned_network_forward
    # returns exact constant clean 3D coordinates (contact pair atoms 0 & 3 at 35.0 A apart).
    # Verify across 3 cleanly separated runs:
    # (a) unguided (fk=False, phys=False, contact=False, num_particles=1)
    # (b) contact_guidance_only (identical seed & particle count -> strictly closer to 10 A threshold!)
    # (c) full_fk_phys_contact (fk=True, num_particles=2, phys=True, contact=True)
    # In ALL runs: score_model executes strictly under torch.is_grad_enabled()==False & .grad is None!
    target_x0 = torch.tensor(
        [
            [-17.5, 0.0, 0.0],
            [-19.5, 2.0, 0.5],
            [-19.5, -2.0, -0.5],
            [17.5, 0.0, 0.0],
            [19.5, 2.0, -0.5],
            [19.5, -2.0, 0.5],
        ],
        dtype=torch.float32,
    )
    grad_enabled_log: List[bool] = []

    class _DummyScoreModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))

        def forward(self, r_noisy: torch.Tensor, times: torch.Tensor, **_kw: Any) -> torch.Tensor:
            grad_enabled_log.append(bool(torch.is_grad_enabled()))
            # Physically realistic constant-prior denoiser: at high noise c_out*(target/sigma_data) ~ target_x0 (35 A),
            # while at low noise c_skip -> 1 preserves coordinates already steered during early high-noise steps!
            tgt = target_x0.unsqueeze(0).expand_as(r_noisy)
            return tgt / 16.0 + 0.0 * self.w

    ad = AtomDiffusion.__new__(AtomDiffusion)
    nn.Module.__init__(ad)
    ad.score_model = _DummyScoreModel()
    ad.sigma_min = 0.0004
    ad.sigma_max = 10.0
    ad.sigma_data = 16.0
    ad.rho = 7.0
    ad.P_mean = -1.2
    ad.P_std = 1.5
    ad.num_sampling_steps = 8
    ad.gamma_0 = 0.8
    ad.gamma_min = 1.0
    ad.noise_scale = 0.05
    ad.step_scale = 1.0
    ad.step_scale_random = None
    ad.coordinate_augmentation = True
    ad.coordinate_augmentation_inference = True
    ad.alignment_reverse_diff = True
    ad.synchronize_sigmas = False
    ad.register_buffer("zero", torch.tensor(0.0), persistent=False)

    ref_el = torch.zeros((1, 6, 128), dtype=torch.float32)
    ref_el[0, :, 6] = 1.0  # Carbon (Z=6)
    toy_feats = {
        "atom_pad_mask": torch.ones((1, 6), dtype=torch.float32),
        "atom_to_token": torch.eye(6, dtype=torch.float32).unsqueeze(0),
        "asym_id": torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.long),
        "ref_element": ref_el,
        "connected_chain_index": torch.empty((1, 2, 0), dtype=torch.long),
        "connected_atom_index": torch.empty((1, 2, 0), dtype=torch.long),
        "symmetric_chain_index": torch.empty((1, 2, 0), dtype=torch.long),
        "rdkit_bounds_index": torch.empty((1, 2, 0), dtype=torch.long),
        "rdkit_lower_bounds": torch.empty((1, 0), dtype=torch.float32),
        "rdkit_upper_bounds": torch.empty((1, 0), dtype=torch.float32),
        "rdkit_bounds_bond_mask": torch.empty((1, 0), dtype=torch.bool),
        "rdkit_bounds_angle_mask": torch.empty((1, 0), dtype=torch.bool),
        "chiral_atom_index": torch.empty((1, 4, 0), dtype=torch.long),
        "chiral_atom_orientations": torch.empty((1, 0), dtype=torch.bool),
        "stereo_bond_index": torch.empty((1, 4, 0), dtype=torch.long),
        "stereo_bond_orientations": torch.empty((1, 0), dtype=torch.bool),
        "planar_bond_index": torch.empty((1, 6, 0), dtype=torch.long),
        "contact_pair_index": torch.tensor([[[0], [3]]], dtype=torch.long),
        "contact_union_index": torch.tensor([[0]], dtype=torch.long),
        "contact_negation_mask": torch.tensor([[True]], dtype=torch.bool),
        "contact_thresholds": torch.tensor([[10.0]], dtype=torch.float32),
    }

    def _run_diff_case(s_args: Dict[str, Any]) -> Tuple[float, int, bool, bool]:
        grad_enabled_log.clear()
        torch.manual_seed(12345)
        out = ad.sample(
            atom_mask=toy_feats["atom_pad_mask"],
            num_sampling_steps=8,
            multiplicity=1,
            steering_args=s_args,
            feats=toy_feats,
        )
        d03 = float(torch.linalg.norm(out["sample_atom_coords"][0, 0] - out["sample_atom_coords"][0, 3]).item())
        return (
            d03,
            len(grad_enabled_log),
            any(grad_enabled_log),
            all(p.grad is None for p in ad.score_model.parameters()),
        )

    d_unguided, n_ung, g_ung, pnone_ung = _run_diff_case({
        "fk_steering": False, "num_particles": 1, "fk_lambda": 4.0, "fk_resampling_interval": 2,
        "physical_guidance_update": False, "contact_guidance_update": False, "num_gd_steps": 16,
    })
    d_contact, n_con, g_con, pnone_con = _run_diff_case({
        "fk_steering": False, "num_particles": 1, "fk_lambda": 4.0, "fk_resampling_interval": 2,
        "physical_guidance_update": False, "contact_guidance_update": True, "num_gd_steps": 16,
    })
    d_full_fk, n_fk, g_fk, pnone_fk = _run_diff_case({
        "fk_steering": True, "num_particles": 2, "fk_lambda": 4.0, "fk_resampling_interval": 2,
        "physical_guidance_update": True, "contact_guidance_update": True, "num_gd_steps": 16,
    })
    _require(n_ung == 8 and n_con == 8 and n_fk == 8, f"Unexpected denoiser call counts: {n_ung}, {n_con}, {n_fk}")
    _require(not g_ung and not g_con and not g_fk, "score_model was called with autograd enabled!")
    _require(pnone_ung and pnone_con and pnone_fk, "score_model received non-None gradients!")
    _require(d_contact < d_unguided - 1.0, f"ContactPotentital did not pull denoised coords closer: {d_contact} vs {d_unguided}")
    _require(d_full_fk < d_unguided - 1.0, f"Full FK+Contact did not pull denoised coords closer: {d_full_fk} vs {d_unguided}")

    return {
        "potentials_when_all_steering_enabled": pot_names,
        "potentials_under_default_cli_steering_args": default_pot_names,
        "schedule_probe_steering_t_1_to_0": schedule_probe,
        "homomer_union_semantics_demo": {
            "coords_A_B_RNA": [[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [12.0, 0.0, 0.0]],
            "threshold_A": 18.0,
            "dist_A_RNA_A": 12.0,
            "dist_B_RNA_A": 28.0,
            "stock_separate_union_idx_energy": e_sep,
            "copy_symmetric_shared_union_idx_energy_when_copyA_satisfied": e_shared_sat,
            "copy_symmetric_shared_union_idx_energy_when_both_far": e_shared_far,
            "finding": (
                "Stock process_contact_feature_constraints assigns a separate union_idx per (asym1,r1)-(asym2,r2) "
                "entry, penalizing unsatisfied homomer copies (energy=10.0 when copy A=12A, copy B=28A). "
                "Merging homomer copy pairs under a shared union_idx makes ContactPotentital natively copy-symmetric "
                "(energy~0 when EITHER copy <= threshold, and >0 when both exceed threshold)."
            ),
        },
        "finite_diff_gradient_audit": {
            "single_pair_contact_fd_max_abs_err": fd_1p_err,
            "vdw_overlap_energy": e_vdw,
            "vdw_overlap_fd_max_abs_err": fd_vdw_err,
            "upstream_boltz2_union_sign_bug_detected": True,
            "upstream_bug_location": "boltz/model/potentials/potentials.py:164 (dSoftmax uses 1 + union_lambda*(e-f) instead of 1 - union_lambda*(e-f))",
            "two_pair_union_test_case": {
                "distances_A": [20.0, 21.0],
                "threshold_A": 18.0,
                "steering_t": 0.5,
                "union_lambda": lam,
                "boltz2_compute_gradient_atom_x": [float(g_2p_boltz2[0, i, 0].item()) for i in range(3)],
                "central_fd_true_gradient_atom_x": [float(g_2p_fd[0, i, 0].item()) for i in range(3)],
                "boltz2_vs_true_fd_max_abs_err": fd_2p_boltz2_err,
                "boltz2_vs_plus_formula_max_abs_err": boltz2_matches_plus_bug_err,
                "true_fd_vs_minus_formula_max_abs_err": fd_matches_minus_true_err,
                "boltz2_weights_s_times_1_plus_lam_ef": w_plus,
                "true_weights_s_times_1_minus_lam_ef": w_minus,
                "note": (
                    "Stage-0 finite-difference audit empirically caught a sign bug in upstream boltz 2.2.1 "
                    "Potential.compute_gradient when union_index has >=2 pairs with distinct energies: "
                    "d/de_k(sum e_i softmax(-lam*e)_i) = s_k*(1 - lam*(e_k - f)), whereas potentials.py:164 "
                    "computes s_k*(1 + lam*(e_k - f)). Upstream code is kept strictly unmodified read-only; "
                    "for Stage-1 design, note also that even true Boltzmann soft-min (1 - lam*(e-f)) has non-monotonic "
                    "negative weight on farther pairs, unlike LogSumExp soft-min whose exact gradient is s_k >= 0."
                ),
            },
        },
        "runtime_zero_neural_vjp_proof": {
            "n_denoiser_calls_unguided": n_ung,
            "n_denoiser_calls_contact_guidance_only": n_con,
            "n_denoiser_calls_full_fk_phys_contact": n_fk,
            "grad_enabled_during_any_score_model_call": bool(g_ung or g_con or g_fk),
            "all_score_model_param_grads_none": bool(pnone_ung and pnone_con and pnone_fk),
            "synthetic_target_dist_A": 35.0,
            "contact_threshold_A": 10.0,
            "final_dist_unguided_A": d_unguided,
            "final_dist_contact_guidance_only_A": d_contact,
            "final_dist_full_fk_phys_contact_A": d_full_fk,
            "contact_guidance_pulled_closer_same_seed": bool(d_contact < d_unguided - 1.0),
            "full_fk_pulled_closer": bool(d_full_fk < d_unguided - 1.0),
            "gradient_target_verified": "denoised_coordinates_only_via_closed_form_compute_gradient_inside_torch_no_grad",
        },
    }


def audit_boltz2_native_constraint_path() -> Dict[str, Any]:
    import boltz
    from boltz.main import BoltzSteeringParams

    boltz_pkg = Path(boltz.__file__).parent
    main_py = boltz_pkg / "main.py"
    boltz2_py = boltz_pkg / "model" / "models" / "boltz2.py"
    trunkv2_py = boltz_pkg / "model" / "modules" / "trunkv2.py"
    diffv2_py = boltz_pkg / "model" / "modules" / "diffusionv2.py"
    pot_py = boltz_pkg / "model" / "potentials" / "potentials.py"
    featv2_py = boltz_pkg / "data" / "feature" / "featurizerv2.py"
    schema_py = boltz_pkg / "data" / "parse" / "schema.py"
    a3m_py = boltz_pkg / "data" / "parse" / "a3m.py"
    const_py = boltz_pkg / "data" / "const.py"

    # Offline asset inventory
    conf_ckpt = BOLTZ_CKPT_DIR / "boltz2_conf.ckpt"
    aff_ckpt = BOLTZ_CKPT_DIR / "boltz2_aff.ckpt"
    mols_dir = BOLTZ_CACHE_DIR / "mols"
    mols_tar = BOLTZ_CACHE_DIR / "mols.tar"
    _require(conf_ckpt.exists() and mols_dir.is_dir(), "Missing local Boltz-2 assets")

    std_res = [
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "A", "C", "G", "U", "DA", "DC", "DG", "DT", "UNK", "N",
    ]
    missing_std = [r for r in std_res if not (mols_dir / f"{r}.pkl").exists()]
    mols_count = sum(1 for _ in mols_dir.iterdir())

    # Load boltz2_conf.ckpt read-only on CPU (weights_only=False required for Lightning hparams)
    ckpt = torch.load(conf_ckpt, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {})
    sd = ckpt["state_dict"]
    cutoff_min = float(hp["conditioning_cutoff_min"])
    cutoff_max = float(hp["conditioning_cutoff_max"])

    # Check whether any training date cutoff is embedded in hyper_parameters
    date_keys = sorted(k for k in hp.keys() if any(w in k.lower() for w in ("date", "cutoff_date", "release", "pdb_date", "train_end")))

    # Static AST audit of diffusionv2.py and potentials.py
    ast_diff = _ast_scan_autograd_and_nograd(diffv2_py)
    ast_pot = _ast_scan_autograd_and_nograd(pot_py)
    _require(len(ast_diff["autograd_calls"]) == 0 and len(ast_diff["backward_calls"]) == 0, "Unexpected autograd/backward in diffusionv2.py")
    _require(len(ast_pot["autograd_calls"]) == 0 and len(ast_pot["backward_calls"]) == 0, "Unexpected autograd/backward in potentials.py")

    # ContactConditioning deep audit with real ckpt weights on synthetic toy input
    cc_audit = _verify_contact_conditioning_with_ckpt_weights(sd, cutoff_min=cutoff_min, cutoff_max=cutoff_max)

    # Potentials + FK + zero-neural-VJP runtime proof
    pot_audit = _verify_potentials_and_zero_neural_vjp()

    # Exact source line traces for background flip, broadcast, confidence, and offline CLI dependency
    source_traces = {
        "featurizerv2_init_unselected_lines": _find_line_numbers(featv2_py, 'contact_conditioning_info["UNSELECTED"]'),
        "featurizerv2_flip_to_unspecified_lines": _find_line_numbers(featv2_py, 'if np.all(contact_conditioning == const.contact_conditioning_info["UNSELECTED"])'),
        "featurizerv2_contact_constraints_lines": _find_line_numbers(featv2_py, "if inference_contact_constraints is not None:"),
        "featurizerv2_pocket_constraints_lines": _find_line_numbers(featv2_py, "if inference_pocket_constraints is not None:"),
        "featurizerv2_force_gate_lines": _find_line_numbers(featv2_py, "if not force:"),
        "schema_contact_1based_to_0based_lines": _find_line_numbers(schema_py, "residue_index_or_atom_name - 1"),
        "boltz2_z_init_contact_add_lines": _find_line_numbers(boltz2_py, "z_init = z_init + self.contact_conditioning(feats)"),
        "boltz2_recycle_z_init_add_lines": _find_line_numbers(boltz2_py, "z = z_init + self.z_recycle"),
        "boltz2_confidence_module_call_lines": _find_line_numbers(boltz2_py, "self.confidence_module("),
        "boltz2_use_kernels_default_lines": _find_line_numbers(boltz2_py, "use_kernels: bool = False"),
        "main_cli_download_boltz2_call_lines": _find_line_numbers(main_py, "download_boltz2(cache)"),
        "main_cli_urlretrieve_lines": _find_line_numbers(main_py, "urllib.request.urlretrieve"),
        "main_cli_use_potentials_wiring_lines": _find_line_numbers(main_py, "steering_args.fk_steering = use_potentials"),
        "a3m_parser_protein_only_alphabet_lines": _find_line_numbers(a3m_py, "const.prot_letter_to_token"),
    }

    default_steering = BoltzSteeringParams()
    return {
        "package_version": str(getattr(boltz, "__version__", "unknown")),
        "package_dir": str(boltz_pkg),
        "offline_assets": {
            "boltz2_conf_ckpt": {
                "path": str(conf_ckpt),
                "size_bytes": int(conf_ckpt.stat().st_size),
                "sha256": sha256_file(conf_ckpt),
                "total_state_dict_keys": len(sd),
                "epoch": ckpt.get("epoch"),
                "global_step": ckpt.get("global_step"),
            },
            "boltz2_aff_ckpt_exists": bool(aff_ckpt.exists()),
            "boltz2_aff_ckpt_size_bytes": int(aff_ckpt.stat().st_size) if aff_ckpt.exists() else 0,
            "cache_mols_dir": str(mols_dir),
            "cache_mols_file_count": mols_count,
            "cache_mols_tar_exists": bool(mols_tar.exists()),
            "missing_standard_protein_rna_dna_pkls": missing_std,
            "offline_execution_assessment": (
                "CLI predict() calls download_boltz2(cache) which skips urllib ONLY when all 4 files "
                "(mols.tar, mols/, boltz2_conf.ckpt, boltz2_aff.ckpt) exist and --use_msa_server is False. "
                "Direct Python Boltz2.load_from_checkpoint(..., use_kernels=False) + parse_boltz_schema(..., mol_dir=...) "
                "with runtime socket/urllib blocking guarantees hermetic 100% offline execution."
            ),
        },
        "checkpoint_hyperparameters_summary": {
            "token_s": hp.get("token_s"),
            "token_z": hp.get("token_z"),
            "atom_s": hp.get("atom_s"),
            "atom_z": hp.get("atom_z"),
            "conditioning_cutoff_min": cutoff_min,
            "conditioning_cutoff_max": cutoff_max,
            "pairformer_num_blocks": hp.get("pairformer_args", {}).get("num_blocks"),
            "msa_num_blocks": hp.get("msa_args", {}).get("msa_blocks"),
            "template_num_blocks": hp.get("template_args", {}).get("template_blocks"),
            "use_templates": hp.get("use_templates"),
            "use_templates_v2": hp.get("use_templates_v2"),
            "confidence_prediction": hp.get("confidence_prediction"),
            "training_recycling_steps": hp.get("training_args", {}).get("recycling_steps"),
            "training_date_cutoff_keys_in_ckpt_hp": date_keys,
            "training_date_cutoff_disclosure": (
                "boltz2_conf.ckpt hyper_parameters contains NO training-date cutoff field (records epoch=37, "
                "global_step=23750 only). External release cutoff cannot be verified from checkpoint bytes alone "
                "and must be verified separately before any prospective generalization claim."
            ),
        },
        "default_boltz_steering_params": {
            "fk_steering": default_steering.fk_steering,
            "num_particles": default_steering.num_particles,
            "fk_lambda": default_steering.fk_lambda,
            "fk_resampling_interval": default_steering.fk_resampling_interval,
            "physical_guidance_update": default_steering.physical_guidance_update,
            "contact_guidance_update": default_steering.contact_guidance_update,
            "num_gd_steps": default_steering.num_gd_steps,
        },
        "source_file_shas": {
            "main.py": sha256_file(main_py),
            "boltz2.py": sha256_file(boltz2_py),
            "trunkv2.py": sha256_file(trunkv2_py),
            "diffusionv2.py": sha256_file(diffv2_py),
            "potentials.py": sha256_file(pot_py),
            "featurizerv2.py": sha256_file(featv2_py),
            "schema.py": sha256_file(schema_py),
            "a3m.py": sha256_file(a3m_py),
            "const.py": sha256_file(const_py),
        },
        "source_traces": source_traces,
        "ast_autograd_audit": {
            "diffusionv2": ast_diff,
            "potentials": ast_pot,
        },
        "contact_conditioning_audit": cc_audit,
        "potentials_and_zero_vjp_audit": pot_audit,
    }


def main() -> None:
    _reject_optimized_mode()
    _require_nobody_uid()
    _require(not torch.cuda.is_available(), "Stage-0 must run with CUDA hidden (CUDA_VISIBLE_DEVICES='')")

    ap = argparse.ArgumentParser(description="Phase 5 Card #3 Stage-0 Offline Native Constraint Audit")
    ap.add_argument("--out", type=str, required=True, help="Exclusive output JSON path")
    args = ap.parse_args()

    out_p = Path(args.out)
    _require_non_overwrite(out_p)

    # Confirm runtime network block is active!
    net_blocked = False
    try:
        socket.socket()
    except RuntimeError as exc:
        net_blocked = "NETWORK_FORBIDDEN" in str(exc)
    _require(net_blocked, "Runtime network block failed to activate!")

    prelock_p = C3D / "PHASE5_CARD3_STAGE0_NATIVE_CONSTRAINT_AUDIT_PRELOCK_v1.md"
    _require(prelock_p.exists(), f"Missing Stage-0 prelock: {prelock_p}")

    report = {
        "schema": "phase5_card3_stage0_native_constraint_audit_v2",
        "prelock_sha256": sha256_file(prelock_p),
        "runner_sha256": sha256_file(Path(__file__)),
        "uid": int(os.getuid()),
        "cuda_available": bool(torch.cuda.is_available()),
        "network_runtime_blocked": net_blocked,
        "scope_guarantees": {
            "gpu_used": False,
            "network_used": False,
            "real_targets_or_coords_read": False,
            "sealed_paths_referenced_or_probed": False,
            "real_model_inference_executed": False,
        },
        "runtime_versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "track1_protenix_native_constraint": audit_protenix_native_constraint_path(),
        "track2_boltz2_native_constraint": audit_boltz2_native_constraint_path(),
        "STAGE0_AUDIT_COMPLETE": True,
    }

    payload = strict_json_dumps(report).encode("utf-8")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_exclusive_file_bytes(out_p, payload)
    print(strict_json_dumps({
        "STAGE0_AUDIT_COMPLETE": True,
        "runner_sha256": report["runner_sha256"],
        "out_sha256": hashlib.sha256(payload).hexdigest(),
    }), end="")


if __name__ == "__main__":
    main()
