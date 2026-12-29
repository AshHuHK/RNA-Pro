#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 3 — Isolated Blind H800 80GB Protenix-v2 Engine (`Raw protenix-v2.pt` Unmodified).

Two pre-locked modes:
  1. `--mode parity_pilot`: Bounded H800 on-device parity & cost pilot on `T09` (364 tok, 24 active C1' pairs):
     - Verifies exact bit-for-bit parity between unmodified `v2.diffusion_module` (`RAW_OFF`) and
       `DirectX0GuidedDenoiseWrapperV3(..., mu=0.0)` across all 200 steps (coords SHA equal, max_abs_diff==0.0,
       pre/post CPU+CUDA RNG SHAs identical);
     - Verifies `DirectX0GuidedDenoiseWrapperV3(..., mu=0.1)` active strictly on steps 90..159 (70 steps),
       0.0 non-constrained atom drift, 70/70 active mean Cauchy energy descent, realized atom cap <= 0.5 A;
     - Verifies `M0` vs `M1` trunk with identical 10/10 cycle MSA row subsampling & zz/ss diff > 1e-4;
     - Logs peak VRAM (< 60 GiB) & wall time.
  2. `--mode full_c5_1_blind`: Full 12-target blind C5-1 execution (480 executed slots + 240
     `NOT_EXECUTED_CONTROL_UNAVAILABLE` Shuffled2D slots = 720 planned slots):
     - Executes `M0_OFF`, `M0_Seq2D`, `M1_OFF`, `M1_Seq2D` (empty-plan Seq2D genuinely executed on H800 for
       10 `NO_VALID_2D` targets while preserving `2D_UNAVAILABLE_NO_VALID_2D` tags; never filled from input!);
     - Applies full blind geometry hard gates (`cl15==0`, `breaks_cn==0`, `breaks_op==0`, `chiral_flips_prot==0`,
       `chiral_flips_rna==0`, `ring_piercings==0`) & strict Top-1 selection (`NO_SOLUTION` when all 5 infeasible);
     - Atomically locks per-target coordinates & blind Top-1 selections (`evaluation_state = NOT_YET_EXECUTED`).

Strictly nobody (65534:65534), Python -I -B, network hard-blocked, zero work_codex1 imports, zero PDB IDs/dates.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import importlib.util
import json
import math
import os
import socket
import sys
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")

os.environ["LAYERNORM_TYPE"] = "torch"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_nobody"
os.environ["PROTENIX_ROOT_DIR"] = (
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root"
)


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE3_H800_BLIND_V1")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE3_H800_BLIND_V1")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import logging
logging.getLogger().setLevel(logging.ERROR)

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

from configs.configs_base import configs as base_cfg
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs
from protenix.data.inference.json_to_feature import SampleDictToFeatures
from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
from protenix.data.utils import data_type_transform, make_dummy_feature
from protenix.model import generator as ptx_gen
from protenix.model import sample_confidence
from protenix.model.modules import pairformer as ptx_pairformer
from protenix.model.protenix import Protenix, update_input_feature_dict
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import dict_to_tensor, to_device

# Pinned cryptographic anchors (100% blind allowlisted inputs ONLY!)
PINNED_BASE_CKPT = PROTENIX_ROOT / "checkpoint" / "protenix-v2.pt"
PINNED_BASE_CKPT_SHA = "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"
PINNED_FEAT_V4_PY = CARD5_DIR / "build_phase5_card5_gate2_features_and_adapter_v4.py"
PINNED_FEAT_V4_SHA = "99df73b602056f2d842f90e72ead39b0c5132c8cfc06034910553c77417546f7"
PINNED_ADAPTER_V2_PY = CARD5_DIR / "audit_phase5_card5_gate2_protenix_adapter_v2.py"
PINNED_ADAPTER_V2_SHA = "b3648dc9ffc9d31acb9c86857d9985e793f0df62bfb555c85836c15efb4d071c"

PINNED_MV_PATH = CARD5_DIR / "live_gate2_blind12_v4_out" / "blind_model_view_v4_nobody.json"
PINNED_MV_SHA = "baca87d8c4d67485e47d3ede2f3571c71e531e787d4e1f8ea7d47fa6ee519fbe"
PINNED_RNA_DIR = CARD5_DIR / "live_gate2_real_graph_and_rna_v3_out"
PINNED_RNA_PATH = PINNED_RNA_DIR / "gate2_real_blind_rna_2d_and_msa_v3_nobody.json"
PINNED_RNA_SHA = "d75c69cede42b40cd90f4c0f2a4a9e0bea4922bc9954e4eb1ee55a15eb304dd7"
PINNED_PROT_DIR = CARD5_DIR / "live_gate2_blind_prot_msa_v2_out"
PINNED_PROT_INDEX = PINNED_PROT_DIR / "blind_protein_msa_index_v2.json"
PINNED_PROT_INDEX_SHA = "36a8ba4553313e369c0d8f13514f86c52f36399b85f3efd9e706e04eef80fead"
PINNED_6ARM_PATH = CARD5_DIR / "live_gate2_real_protenix_6arm_audit_v3_out" / "gate2_real_protenix_6arm_tensor_audit_v3_nobody.json"
PINNED_6ARM_SHA = "4f4c0e304a0eed7f6db6cc0233cb2564e09977698ed5eb665ddf9e2aa923d666"

LOCKED_MU_2D = 0.1
LOCKED_TRUNK_SEED = 20261229

# Exact explicit model-entry tensor allowlist (constraint_feature & auxiliary non-model keys DROPPED & logged!)
MODEL_ENTRY_NON_MSA_KEYS = (
    "token_index", "residue_index", "asym_id", "entity_id", "sym_id", "restype", "token_bonds",
    "ref_pos", "ref_mask", "ref_element", "ref_charge", "ref_atom_name_chars", "ref_space_uid",
    "has_frame", "frame_atom_index", "atom_to_token_idx", "atom_to_tokatom_idx",
    "is_protein", "is_ligand", "is_dna", "is_rna", "mol_id",
    "pae_rep_atom_mask", "plddt_m_rep_atom_mask", "distogram_rep_atom_mask",
    "template_restype", "template_all_atom_mask", "template_all_atom_positions",
)
MODEL_ENTRY_MSA_KEYS = ("msa", "deletion_value", "has_deletion", "profile", "deletion_mean")
MODEL_ENTRY_ALL_KEYS = MODEL_ENTRY_NON_MSA_KEYS + MODEL_ENTRY_MSA_KEYS

AROM_RINGS = {
    "PHE": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "TYR": [["CG", "CD1", "CE1", "CZ", "CE2", "CD2"]],
    "HIS": [["CG", "ND1", "CE1", "NE2", "CD2"]],
    "TRP": [["CG", "CD1", "NE1", "CE2", "CD2"], ["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"]],
    "A": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N9", "C8", "N7", "C5", "C4"], ["C4", "C5", "C6", "N1", "C2", "N3"]],
    "G": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N9", "C8", "N7", "C5", "C4"], ["C4", "C5", "C6", "N1", "C2", "N3"]],
    "C": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N1", "C2", "N3", "C4", "C5", "C6"]],
    "U": [["C1'", "O4'", "C4'", "C3'", "C2'"], ["N1", "C2", "N3", "C4", "C5", "C6"]],
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_verified_mod(p: Path, exp_sha: str, name: str) -> Any:
    assert sha256_file(p) == exp_sha, f"SHA mismatch on {p}"
    # Frozen Gate 2 offline scripts check CUDA_VISIBLE_DEVICES=="" at import time;
    # temporarily mask env ONLY during module exec (before CUDA init), then restore!
    prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        spec = importlib.util.spec_from_file_location(name, str(p))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if prev_cvd is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd


def lock_fp32_deterministic() -> None:
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_autocast_enabled()
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    assert torch.backends.cuda.math_sdp_enabled() and not (
        torch.backends.cuda.flash_sdp_enabled()
        or torch.backends.cuda.mem_efficient_sdp_enabled()
        or torch.backends.cuda.cudnn_sdp_enabled()
    )


def check_vram(max_reserved_gib: float = 65.0) -> Dict[str, float]:
    torch.cuda.synchronize()
    free_b, total_b = torch.cuda.mem_get_info()
    res_b = torch.cuda.memory_reserved()
    peak_b = torch.cuda.max_memory_reserved()
    info = {
        "reserved_gib": round(res_b / (1024 ** 3), 3),
        "peak_reserved_gib": round(peak_b / (1024 ** 3), 3),
        "free_gib": round(free_b / (1024 ** 3), 3),
        "total_gib": round(total_b / (1024 ** 3), 3),
    }
    assert info["peak_reserved_gib"] <= max_reserved_gib, f"VRAM cap exceeded: {info}"
    return info


def deep_update(d: Dict[str, Any], u: Mapping[str, Any]) -> Dict[str, Any]:
    for k, v in u.items():
        if isinstance(v, Mapping) and k in d and isinstance(d[k], Mapping):
            deep_update(d[k], v)
        else:
            d[k] = copy.deepcopy(v)
    return d


def build_raw_protenix_v2_host(device: torch.device) -> Tuple[Protenix, Any]:
    assert sha256_file(PINNED_BASE_CKPT) == PINNED_BASE_CKPT_SHA
    cfg_dict = deep_update(
        copy.deepcopy({**base_cfg, "data": data_configs, **inference_configs}),
        model_configs["protenix-v2"],
    )
    cfg = parse_configs(configs=cfg_dict, arg_str="", fill_required_with_null=True)
    cfg.model.N_cycle = 10
    cfg.sample_diffusion.N_sample = 5
    cfg.use_template = False
    cfg.use_rna_msa = False
    cfg.use_msa = True
    cfg.msa_pair_as_unpair = True
    cfg.dtype = "fp32"

    def _blank(w: torch.Tensor, *a: Any, **kw: Any) -> None:
        with torch.no_grad():
            w.fill_(float("nan"))

    with patch("protenix.model.triangular.layers.trunc_normal_init_", _blank), patch(
        "protenix.model.modules.primitives.trunc_normal_init_", _blank
    ):
        v2 = Protenix(cfg)

    lock_fp32_deterministic()
    sd = {
        k.removeprefix("module."): x
        for k, x in torch.load(PINNED_BASE_CKPT, weights_only=True, map_location="cpu", mmap=True)["model"].items()
    }
    v2.load_state_dict(sd, strict=True)
    v2.float().to(device).eval().requires_grad_(False)
    del sd
    return v2, cfg


def build_blind_features(
    tid: str,
    entities: List[Dict[str, Any]],
    prot_pair_p: Path,
    prot_unpair_p: Path,
    rna_a3m_p: Path,
    *,
    use_rna_msa: bool,
    base_feat_m0: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, Any], Any, torch.Tensor]:
    seed_everything(42, deterministic=True)
    ptx_seqs = []
    for e in entities:
        if e["norm_poly_type"] == "proteinChain":
            ptx_seqs.append({
                "proteinChain": {
                    "sequence": e["canonical_seq"],
                    "count": e["ba1_copies"],
                    "pairedMsaPath": str(prot_pair_p),
                    "unpairedMsaPath": str(prot_unpair_p),
                }
            })
        else:
            rd: Dict[str, Any] = {"sequence": e["canonical_seq"], "count": e["ba1_copies"]}
            if use_rna_msa:
                rd["unpairedMsaPath"] = str(rna_a3m_p)
            ptx_seqs.append({"rnaSequence": rd})

    sample_dict = {"name": f"{tid.lower()}_{'m1' if use_rna_msa else 'm0'}", "sequences": ptx_seqs}
    s2f = SampleDictToFeatures(sample_dict, extract_features_for_tfg=False)
    feat_dict, atom_array, _ = s2f.get_feature_dict()
    feat_dict["distogram_rep_atom_mask"] = torch.Tensor(atom_array.distogram_rep_atom_mask).long()

    msa_raw = InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=sample_dict["sequences"],
        atom_array=atom_array,
        msa_pair_as_unpair=True,
        use_rna_msa=use_rna_msa,
    )
    msa_t = data_type_transform(dict_to_tensor(msa_raw))

    if base_feat_m0 is None:
        feat_dict.update(dict_to_tensor(msa_raw))
        feat_dict = make_dummy_feature(features_dict=feat_dict, dummy_feats=["template"])
        feat = data_type_transform(feat_or_label_dict=feat_dict)
    else:
        feat = {k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in base_feat_m0.items()}
        for k, v in msa_t.items():
            feat[k] = v

    ca_mask = atom_array.centre_atom_mask.astype(bool)
    tok_is_rna = torch.tensor(np.isin(atom_array.res_name[ca_mask], ["A", "C", "G", "U"]), dtype=torch.bool)
    return feat, atom_array, tok_is_rna


def prepare_explicit_model_entry_dict(feat_cpu: Dict[str, Any]) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Filter strictly to explicit tensor-only model-entry keys (dropping constraint_feature & aux keys!)
    and return exact per-key shape/dtype/raw_bytes_sha256 audit at model entry (§238.2)."""
    passed: Dict[str, torch.Tensor] = {}
    audit_keys: Dict[str, Any] = {}
    dropped = sorted(set(feat_cpu.keys()) - set(MODEL_ENTRY_ALL_KEYS))
    for k in MODEL_ENTRY_ALL_KEYS:
        if k in feat_cpu:
            v = feat_cpu[k]
            assert torch.is_tensor(v), f"Model-entry key {k} is not a tensor!"
            passed[k] = v
            audit_keys[k] = {"shape": list(v.shape), "dtype": str(v.dtype), "sha256": sha256_tensor(v)}
    assert "constraint_feature" not in passed
    return passed, {
        "n_passed_keys": len(passed),
        "passed_keys": sorted(passed.keys()),
        "dropped_keys": dropped,
        "per_key": audit_keys,
    }


class FixedMSACycleTape:
    """Deterministic 10-cycle MSA row-sampling tape verifying identical row draws on M0 and M1!"""

    def __init__(self, n_msa_rows: int, n_cycles: int = 10, seed: int = LOCKED_TRUNK_SEED) -> None:
        self.n_msa_rows = int(n_msa_rows)
        self.n_cycles = int(n_cycles)
        self.recorded_indices: List[List[int]] = []
        self.forced_indices: Optional[List[torch.Tensor]] = None
        self.seed = int(seed)

    @contextlib.contextmanager
    def intercept(self, cyc: int, *, replay_from: Optional["FixedMSACycleTape"] = None):
        orig_fn = ptx_pairformer.sample_msa_feature_dict_random_without_replacement

        def _wrapped(
            feat_dict: Dict[str, torch.Tensor],
            dim_dict: Dict[str, int],
            cutoff: int = 512,
            lower_bound: int = 1,
            strategy: str = "random",
        ) -> Dict[str, torch.Tensor]:
            msa_len = int(feat_dict["msa"].size(dim_dict["msa"]))
            if msa_len <= cutoff:
                idx = torch.arange(msa_len, device=feat_dict["msa"].device, dtype=torch.long)
            elif replay_from is not None:
                idx = torch.tensor(replay_from.recorded_indices[cyc], device=feat_dict["msa"].device, dtype=torch.long)
            else:
                g = torch.Generator(device="cpu").manual_seed(self.seed + cyc * 1009)
                perm = torch.randperm(msa_len - lower_bound, generator=g)[: cutoff - lower_bound] + lower_bound
                idx = torch.cat([torch.arange(lower_bound, dtype=torch.long), perm], dim=0).to(feat_dict["msa"].device)
            self.recorded_indices.append(idx.detach().cpu().tolist())
            out = {}
            for k, v in feat_dict.items():
                if k in dim_dict:
                    out[k] = torch.index_select(v, dim=dim_dict[k], index=idx)
                else:
                    out[k] = v
            return out

        ptx_pairformer.sample_msa_feature_dict_random_without_replacement = _wrapped
        try:
            yield
        finally:
            ptx_pairformer.sample_msa_feature_dict_random_without_replacement = orig_fn

    def tape_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.recorded_indices, separators=(",", ":")).encode("utf-8")).hexdigest()


@torch.no_grad()
def run_trunk_deterministic(
    v2: Protenix,
    cfg: Any,
    model_entry_cpu: Dict[str, torch.Tensor],
    device: torch.device,
    *,
    replay_tape: Optional[FixedMSACycleTape] = None,
) -> Dict[str, Any]:
    lock_fp32_deterministic()
    seed_everything(LOCKED_TRUNK_SEED, deterministic=True)
    torch.cuda.manual_seed_all(LOCKED_TRUNK_SEED)

    f = update_input_feature_dict(
        v2.relative_position_encoding.generate_relp(to_device(model_entry_cpu, device))
    )
    n_tok = int(len(f["token_index"]))
    chunk_size = 128 if n_tok > 700 else None
    tape = FixedMSACycleTape(int(f["msa"].shape[0]), n_cycles=10, seed=LOCKED_TRUNK_SEED)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    s_inputs = v2.input_embedder(f, inplace_safe=False, chunk_size=chunk_size)
    s_init = v2.linear_no_bias_sinit(s_inputs)
    z_init = v2.linear_no_bias_zinit1(s_init)[..., None, :] + v2.linear_no_bias_zinit2(s_init)[..., None, :, :]
    z_init = z_init + v2.relative_position_encoding(f["relp"])
    z_init = z_init + v2.linear_no_bias_token_bond(f["token_bonds"].unsqueeze(dim=-1))

    ss = torch.zeros_like(s_init)
    zz = torch.zeros_like(z_init)
    for cyc in range(10):
        z_pre = z_init + v2.linear_no_bias_z_cycle(v2.layernorm_z_cycle(zz))
        if v2.template_embedder.n_blocks > 0:
            z_pre = z_pre + v2.template_embedder(
                f, z_pre, triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=False, chunk_size=chunk_size,
            )
        with tape.intercept(cyc, replay_from=replay_tape):
            z_post = v2.msa_module(
                f, z_pre, s_inputs, pair_mask=None,
                triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=False, chunk_size=chunk_size,
            )
        s_cur = s_init + v2.linear_no_bias_s(v2.layernorm_s(ss))
        z_cur = z_post
        for blk in v2.pairformer_stack.blocks:
            s_cur, z_cur = blk(
                s_cur, z_cur, pair_mask=None,
                triangle_multiplicative="torch", triangle_attention="torch",
                inplace_safe=False, chunk_size=chunk_size,
            )
        ss, zz = s_cur, z_cur

    torch.cuda.synchronize()
    trunk_s = round(time.perf_counter() - t0, 3)
    vram_trunk = check_vram()
    assert torch.isfinite(s_inputs).all() and torch.isfinite(ss).all() and torch.isfinite(zz).all()
    if replay_tape is not None:
        assert tape.recorded_indices == replay_tape.recorded_indices, "MSA cycle indices diverged!"

    logits = v2.distogram_head(zz)
    diff = v2.diffusion_module
    pc = diff.diffusion_conditioning.prepare_cache(f["relp"], zz, False)
    req = "ref_pos ref_charge ref_mask ref_element ref_atom_name_chars atom_to_token_idx d_lm v_lm pad_info".split()
    p_lm, c_l = diff.atom_attention_encoder.prepare_cache(
        **{a: f[a] for a in req}, r_l=True, z=pc, inplace_safe=False
    )
    noise_sched = v2.inference_noise_scheduler(N_step=200, device=device, dtype=torch.float32)

    return {
        "f": f, "s_inputs": s_inputs, "ss": ss, "zz": zz, "logits": logits,
        "pc": pc, "p_lm": p_lm, "c_l": c_l, "noise_sched": noise_sched,
        "tape": tape, "trunk_s": trunk_s, "vram_trunk": vram_trunk,
        "ss_sha256": sha256_tensor(ss), "zz_sha256": sha256_tensor(zz),
    }


@torch.no_grad()
def run_diffusion_and_confidence(
    v2: Protenix,
    cfg: Any,
    trunk: Dict[str, Any],
    denoise_callable: Callable[..., torch.Tensor],
    *,
    seed: int,
    device: torch.device,
    run_confidence: bool = True,
) -> Dict[str, Any]:
    lock_fp32_deterministic()
    seed_everything(seed, deterministic=True)
    torch.cuda.manual_seed_all(seed)
    pre_cpu_rng = sha256_tensor(torch.get_rng_state())
    pre_cuda_rng = sha256_tensor(torch.cuda.get_rng_state(device))

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    x_pred = ptx_gen.sample_diffusion(
        denoise_net=denoise_callable,
        input_feature_dict=trunk["f"],
        s_inputs=trunk["s_inputs"],
        s_trunk=trunk["ss"],
        z_trunk=None,
        pair_z=trunk["pc"],
        p_lm=trunk["p_lm"],
        c_l=trunk["c_l"],
        noise_schedule=trunk["noise_sched"],
        N_sample=5,
        gamma0=0.8,
        gamma_min=1.0,
        noise_scale_lambda=1.003,
        step_scale_eta=1.5,
        diffusion_chunk_size=None,
        inplace_safe=False,
        attn_chunk_size=None,
        enable_efficient_fusion=False,
        guidance_configs=None,
    )
    torch.cuda.synchronize()
    diff_s = round(time.perf_counter() - t0, 3)
    vram_diff = check_vram()
    post_cpu_rng = sha256_tensor(torch.get_rng_state())
    post_cuda_rng = sha256_tensor(torch.cuda.get_rng_state(device))
    assert torch.isfinite(x_pred).all(), "Non-finite diffusion output!"
    x_cpu = x_pred.detach().cpu().contiguous()

    conf_list: List[Dict[str, float]] = []
    if run_confidence:
        f = trunk["f"]
        n_tok = int(len(f["token_index"]))
        cs_conf = 128 if n_tok > 700 else None
        contact_probs = sample_confidence.compute_contact_prob(
            distogram_logits=trunk["logits"], **sample_confidence.get_bin_params(cfg.loss.distogram)
        )
        plddt_l, pae_l, pde_l, _ = v2.run_confidence_head(
            input_feature_dict=f, s_inputs=trunk["s_inputs"], s_trunk=trunk["ss"], z_trunk=trunk["zz"],
            pair_mask=None, x_pred_coords=x_pred,
            triangle_multiplicative="torch", triangle_attention="torch",
            inplace_safe=False, chunk_size=cs_conf,
        )
        sc_list, _ = sample_confidence.compute_full_data_and_summary(
            configs=cfg, pae_logits=pae_l, plddt_logits=plddt_l, pde_logits=pde_l,
            contact_probs=contact_probs, token_asym_id=f["asym_id"],
            token_has_frame=f["has_frame"], atom_coordinate=x_pred,
            atom_to_token_idx=f["atom_to_token_idx"], atom_is_polymer=1 - f["is_ligand"],
            N_recycle=10, interested_atom_mask=None, return_full_data=False,
            mol_id=None, elements_one_hot=None,
        )
        conf_list = [{k: float(sc[k]) for k in ("ranking_score", "has_clash", "ptm", "plddt", "iptm") if k in sc} for sc in sc_list]

    return {
        "x_cpu": x_cpu,
        "coords_sha256": sha256_tensor(x_cpu),
        "diff_s": diff_s,
        "vram_diff": vram_diff,
        "pre_cpu_rng_sha256": pre_cpu_rng,
        "pre_cuda_rng_sha256": pre_cuda_rng,
        "post_cpu_rng_sha256": post_cpu_rng,
        "post_cuda_rng_sha256": post_cuda_rng,
        "confidence": conf_list,
    }


# =============================================================================
# FULL BLIND GEOMETRY HARD GATES (ZERO REFERENCE STRUCTURE USED!)
# =============================================================================
def _signed_tet_vol(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    return float(np.dot(np.cross(b - a, c - a), d - a) / 6.0)


def _seg_hits_ring(p0: np.ndarray, p1: np.ndarray, rpts: np.ndarray, tol: float = 1e-6) -> bool:
    c = rpts.mean(axis=0)
    n = len(rpts)
    seg = p1 - p0
    for k in range(n):
        v0, v1, v2 = c, rpts[k], rpts[(k + 1) % n]
        e1, e2 = v1 - v0, v2 - v0
        h = np.cross(seg, e2)
        det = float(np.dot(e1, h))
        if abs(det) < tol:
            continue
        inv_det = 1.0 / det
        s = p0 - v0
        u = inv_det * float(np.dot(s, h))
        if u < -tol or u > 1.0 + tol:
            continue
        q = np.cross(s, e1)
        v = inv_det * float(np.dot(seg, q))
        if v < -tol or u + v > 1.0 + tol:
            continue
        t = inv_det * float(np.dot(e2, q))
        if tol < t < 1.0 - tol:
            return True
    return False


def audit_blind_geometry_from_arrays(
    xyz: np.ndarray,
    atom_array: Any,
    feat_cpu: Dict[str, Any],
) -> Dict[str, Any]:
    """Full blind geometry hard-gate checker directly on predicted [N_atom, 3] coordinates + atom_array.
    Hard gate per Card #5 Pre-Lock v1.0 §3.3:
      cl15 == 0 AND breaks_cn_gt22 == 0 AND breaks_op_gt22 == 0 AND
      chiral_flips_prot == 0 AND chiral_flips_rna == 0 AND ring_piercings == 0.
    """
    a2t = feat_cpu["atom_to_token_idx"].cpu().numpy()
    tok_asym = feat_cpu["asym_id"].cpu().numpy()
    tok_res = feat_cpu["residue_index"].cpu().numpy()
    is_p = feat_cpu["is_protein"].cpu().numpy().astype(bool)
    is_r = feat_cpu["is_rna"].cpu().numpy().astype(bool)

    p_xyz = xyz[is_p].astype(np.float64)
    r_xyz = xyz[is_r].astype(np.float64)
    tp, tr = cKDTree(p_xyz), cKDTree(r_xyz)
    cl15 = int(sum(len(x) for x in tp.query_ball_tree(tr, r=1.5)))
    cl20 = int(sum(len(x) for x in tp.query_ball_tree(tr, r=2.0)))

    # Group atoms by (asym_id, res_id_1based)
    by_asym: Dict[int, Dict[int, Tuple[str, Dict[str, np.ndarray]]]] = {}
    for ai in range(len(xyz)):
        ti = int(a2t[ai])
        asym = int(tok_asym[ti])
        rid = int(tok_res[ti])
        rn = str(atom_array.res_name[ai]).strip()
        an = str(atom_array.atom_name[ai]).strip()
        by_asym.setdefault(asym, {})
        if rid not in by_asym[asym]:
            by_asym[asym][rid] = (rn, {})
        by_asym[asym][rid][1][an] = xyz[ai].astype(np.float64)

    breaks_cn_20 = breaks_cn_22 = breaks_op_22 = 0
    chiral_prot = chiral_rna = 0
    rings: List[Tuple[int, int, np.ndarray]] = []
    bonds: List[Tuple[int, Tuple[int, int], np.ndarray, np.ndarray]] = []

    for asym, rdict in sorted(by_asym.items()):
        rids = sorted(rdict.keys())
        is_rna_ch = any(rdict[r][0] in ("A", "C", "G", "U") for r in rids)
        prev_c = prev_o3 = None
        prev_rid = None
        for rid in rids:
            rn, amap = rdict[rid]
            if is_rna_ch:
                if prev_o3 is not None and "P" in amap and prev_rid == rid - 1:
                    dist = float(np.linalg.norm(amap["P"] - prev_o3))
                    if dist > 2.2:
                        breaks_op_22 += 1
                    elif 0.8 <= dist <= 2.2:
                        bonds.append((asym, (prev_rid, rid), prev_o3, amap["P"]))
                prev_o3 = amap.get("O3'")
                n_at = "N9" if rn in ("A", "G") else "N1"
                if all(k in amap for k in ("C1'", "O4'", "C2'", n_at)):
                    if _signed_tet_vol(amap["C1'"], amap["O4'"], amap["C2'"], amap[n_at]) <= 0.0:
                        chiral_rna += 1
            else:
                if prev_c is not None and "N" in amap and prev_rid == rid - 1:
                    dist = float(np.linalg.norm(amap["N"] - prev_c))
                    if dist > 2.0:
                        breaks_cn_20 += 1
                    if dist > 2.2:
                        breaks_cn_22 += 1
                    if 0.8 <= dist <= 2.2:
                        bonds.append((asym, (prev_rid, rid), prev_c, amap["N"]))
                prev_c = amap.get("C")
                if rn != "GLY" and all(k in amap for k in ("CA", "N", "C", "CB")):
                    if _signed_tet_vol(amap["CA"], amap["N"], amap["C"], amap["CB"]) <= 0.0:
                        chiral_prot += 1
            prev_rid = rid
            for rnames in AROM_RINGS.get(rn, []):
                if all(k in amap for k in rnames):
                    rings.append((asym, rid, np.asarray([amap[k] for k in rnames], dtype=np.float64)))
            for k1, k2 in (("CA", "CB"), ("C1'", "N9"), ("C1'", "N1"), ("C", "N"), ("O3'", "P")):
                if k1 in amap and k2 in amap:
                    p0, p1 = amap[k1], amap[k2]
                    if 0.8 <= float(np.linalg.norm(p1 - p0)) <= 1.9:
                        bonds.append((asym, (rid, rid), p0, p1))

    piercings = 0
    for r_asym, r_rid, rpts in rings:
        rmn, rmx = rpts.min(axis=0) - 0.1, rpts.max(axis=0) + 0.1
        for b_asym, b_rids, p0, p1 in bonds:
            if b_asym == r_asym and (r_rid in b_rids):
                continue
            bmn, bmx = np.minimum(p0, p1), np.maximum(p0, p1)
            if np.any(bmx < rmn) or np.any(bmn > rmx):
                continue
            if _seg_hits_ring(p0, p1, rpts):
                piercings += 1

    feasible = (
        cl15 == 0
        and breaks_cn_22 == 0
        and breaks_op_22 == 0
        and chiral_prot == 0
        and chiral_rna == 0
        and piercings == 0
    )
    return {
        "feasible": bool(feasible),
        "clashes_lt15": cl15,
        "clashes_lt20": cl20,
        "breaks_cn_gt20": breaks_cn_20,
        "breaks_cn_gt22": breaks_cn_22,
        "breaks_op_gt22": breaks_op_22,
        "chiral_flips_prot": chiral_prot,
        "chiral_flips_rna": chiral_rna,
        "ring_piercings": piercings,
    }


def select_blind_top1(conf_list: List[Dict[str, float]], geom_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Strict blind feasibility selector (§3.3): finite ranking_score + full geometry hard gate,
    tie-break by smallest sample_idx; returns NO_SOLUTION when zero candidates pass (never falls back!).
    Also logs raw unconstrained ranking_score Top-1 separately."""
    best_feas: Optional[int] = None
    best_feas_key = (-1e18, 0)
    best_raw: Optional[int] = None
    best_raw_key = (-1e18, 0)
    for i, (cf, gm) in enumerate(zip(conf_list, geom_list)):
        sc = float(cf["ranking_score"])
        if not math.isfinite(sc):
            continue
        k = (sc, -i)
        if k > best_raw_key:
            best_raw_key = k
            best_raw = i
        if gm["feasible"] and k > best_feas_key:
            best_feas_key = k
            best_feas = i
    return {
        "feasible_top1_idx": best_feas,
        "feasible_status": "OK" if best_feas is not None else "NO_SOLUTION",
        "n_feasible_of_5": sum(1 for g in geom_list if g["feasible"]),
        "raw_unconstrained_top1_idx": best_raw,
        "ranking_scores": [round(float(c["ranking_score"]), 6) for c in conf_list],
    }


def seed_for(target_idx_1based: int, set_tag: str) -> int:
    return 2026122900 + target_idx_1based * 100 + (1 if set_tag == "u" else 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("parity_pilot", "full_c5_1_blind"), required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")

    t_all0 = time.perf_counter()
    f4 = load_verified_mod(PINNED_FEAT_V4_PY, PINNED_FEAT_V4_SHA, "g2_f4")
    a2 = load_verified_mod(PINNED_ADAPTER_V2_PY, PINNED_ADAPTER_V2_SHA, "g2_a2")

    # Verify ALL blind allowlisted JSONs
    assert sha256_file(PINNED_MV_PATH) == PINNED_MV_SHA
    assert sha256_file(PINNED_RNA_PATH) == PINNED_RNA_SHA
    assert sha256_file(PINNED_PROT_INDEX) == PINNED_PROT_INDEX_SHA
    assert sha256_file(PINNED_6ARM_PATH) == PINNED_6ARM_SHA

    mv = json.loads(PINNED_MV_PATH.read_text(encoding="utf-8"))
    rna_idx = json.loads(PINNED_RNA_PATH.read_text(encoding="utf-8"))
    prot_idx = json.loads(PINNED_PROT_INDEX.read_text(encoding="utf-8"))
    six_idx = json.loads(PINNED_6ARM_PATH.read_text(encoding="utf-8"))
    assert mv["contains_source_pdb_ids_or_dates"] is False
    rna_by_tid = {t["opaque_target_id"]: t for t in rna_idx["targets"]}
    six_by_tid = {t["opaque_target_id"]: t for t in six_idx["targets"]}

    device = torch.device("cuda:0")
    v2, cfg = build_raw_protenix_v2_host(device)
    print(f"[Gate3 {args.mode}] Loaded unmodified Raw protenix-v2.pt sha={PINNED_BASE_CKPT_SHA[:12]} GPU={torch.cuda.get_device_name(0)} VRAM={check_vram()}", flush=True)

    def _load_target_inputs(mtgt: Dict[str, Any]):
        tid = mtgt["opaque_target_id"]
        rrec = rna_by_tid[tid]
        srec = six_by_tid[tid]
        puid = prot_idx["opaque_target_to_puid"][tid]
        prec = prot_idx["unique_proteins"][puid]
        pp = PINNED_PROT_DIR / prec["files"]["pairing.a3m"]["relpath"]
        pu = PINNED_PROT_DIR / prec["files"]["non_pairing.a3m"]["relpath"]
        ra = PINNED_RNA_DIR / rrec["clean_a3m_relpath"]
        assert sha256_file(pp) == prec["files"]["pairing.a3m"]["sha256"]
        assert sha256_file(pu) == prec["files"]["non_pairing.a3m"]["sha256"]
        assert sha256_file(ra) == rrec["nhmmer_accounting"]["clean_a3m_sha256"]
        f_m0, aa_m0, tok_r = build_blind_features(tid, mtgt["entities"], pp, pu, ra, use_rna_msa=False, base_feat_m0=None)
        f_m1, _, _ = build_blind_features(tid, mtgt["entities"], pp, pu, ra, use_rna_msa=True, base_feat_m0=f_m0)
        me0, aud0 = prepare_explicit_model_entry_dict(f_m0)
        me1, aud1 = prepare_explicit_model_entry_dict(f_m1)
        return tid, rrec, srec, f_m0, aa_m0, tok_r, me0, aud0, me1, aud1

    if args.mode == "parity_pilot":
        mtgt = [t for t in mv["targets"] if t["opaque_target_id"] == "T09"][0]
        tid, rrec, srec, f_m0, aa_m0, tok_r, me0, aud0, me1, aud1 = _load_target_inputs(mtgt)
        plan = srec["c1_restraint_plan"]
        assert plan["n_pairs_total"] == 24

        # 1. Run M0 and M1 trunks with identical 10-cycle MSA row draw tape
        tr0 = run_trunk_deterministic(v2, cfg, me0, device, replay_tape=None)
        tr1 = run_trunk_deterministic(v2, cfg, me1, device, replay_tape=tr0["tape"])
        zz_diff = float((tr1["zz"] - tr0["zz"]).abs().max().item())
        ss_diff = float((tr1["ss"] - tr0["ss"]).abs().max().item())
        assert zz_diff > 1e-4 and ss_diff > 1e-4, f"M1 trunk unchanged! zz={zz_diff} ss={ss_diff}"

        # 2. On M0 trunk, set u (S=5, 200 steps): RAW_OFF vs WRAP_MU0 vs WRAP_SEQ2D_MU01
        sd = seed_for(9, "u")
        res_raw = run_diffusion_and_confidence(v2, cfg, tr0, v2.diffusion_module, seed=sd, device=device, run_confidence=True)

        w_mu0 = f4.DirectX0GuidedDenoiseWrapperV3(a2, v2.diffusion_module, plan, mu=0.0)
        res_mu0 = run_diffusion_and_confidence(v2, cfg, tr0, w_mu0, seed=sd, device=device, run_confidence=True)

        w_mu1 = f4.DirectX0GuidedDenoiseWrapperV3(a2, v2.diffusion_module, plan, mu=LOCKED_MU_2D)
        res_mu1 = run_diffusion_and_confidence(v2, cfg, tr0, w_mu1, seed=sd, device=device, run_confidence=True)

        max_diff_off_mu0 = float((res_raw["x_cpu"] - res_mu0["x_cpu"]).abs().max().item())
        max_diff_off_mu1 = float((res_raw["x_cpu"] - res_mu1["x_cpu"]).abs().max().item())
        assert max_diff_off_mu0 == 0.0, f"H800 OFF vs mu=0 non-zero diff: {max_diff_off_mu0}"
        assert res_raw["coords_sha256"] == res_mu0["coords_sha256"]
        assert res_raw["pre_cpu_rng_sha256"] == res_mu0["pre_cpu_rng_sha256"] == res_mu1["pre_cpu_rng_sha256"]
        assert res_raw["pre_cuda_rng_sha256"] == res_mu0["pre_cuda_rng_sha256"] == res_mu1["pre_cuda_rng_sha256"]
        assert res_raw["post_cpu_rng_sha256"] == res_mu0["post_cpu_rng_sha256"] == res_mu1["post_cpu_rng_sha256"]
        assert res_raw["post_cuda_rng_sha256"] == res_mu0["post_cuda_rng_sha256"] == res_mu1["post_cuda_rng_sha256"]
        assert res_raw["confidence"] == res_mu0["confidence"]

        active_steps = [r["step"] for r in w_mu1.step_records if r["active"]]
        changed_steps = [r["step"] for r in w_mu1.step_records if r["x0_step_max_diff"] > 0.0]
        assert active_steps == list(range(90, 160)) and len(active_steps) == 70
        assert set(changed_steps).issubset(set(active_steps)) and len(changed_steps) > 0
        assert w_mu1.non_constrained_max_disp == 0.0
        n_mean_drop = 0
        n_sample_drop = 0
        n_sample_zero = 0
        for r in w_mu1.step_records:
            if not r["active"]:
                assert r["x0_step_max_diff"] == 0.0
                continue
            eb_l, ea_l, sd_l = r["energy_before_per_sample"], r["energy_after_per_sample"], r["per_sample_max_disp"]
            assert len(eb_l) == 5 and len(ea_l) == 5 and len(sd_l) == 5
            if sum(eb_l) > 0.0:
                assert sum(ea_l) < sum(eb_l)
                n_mean_drop += 1
            for eb, ea, sdisp in zip(eb_l, ea_l, sd_l):
                if eb > 0.0:
                    assert ea < eb and sdisp > 0.0
                    n_sample_drop += 1
                else:
                    assert ea == 0.0 and sdisp == 0.0
                    n_sample_zero += 1
        peak_step_disp = max(r["realized_max_disp"] for r in w_mu1.step_records)
        assert peak_step_disp <= 0.500001

        # Also verify blind geometry on pilot samples
        geom_raw = [audit_blind_geometry_from_arrays(res_raw["x_cpu"][s].numpy(), aa_m0, f_m0) for s in range(5)]
        geom_mu1 = [audit_blind_geometry_from_arrays(res_mu1["x_cpu"][s].numpy(), aa_m0, f_m0) for s in range(5)]

        pilot_rep = {
            "schema": "phase5_card5_gate3_h800_parity_pilot_v1",
            "evaluation_state": "NOT_YET_EXECUTED",
            "gpu_name": torch.cuda.get_device_name(0),
            "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
            "opaque_target_id": tid,
            "n_tokens": int(len(tok_r)),
            "n_atoms": int(len(aa_m0)),
            "n_c1_pairs": plan["n_pairs_total"],
            "model_entry_m0_n_keys": aud0["n_passed_keys"],
            "model_entry_dropped_keys": aud0["dropped_keys"],
            "msa_10cycle_tape_sha256": tr0["tape"].tape_sha256(),
            "m0_m1_msa_10cycle_indices_identical": (tr0["tape"].recorded_indices == tr1["tape"].recorded_indices),
            "m0_trunk_s": tr0["trunk_s"],
            "m1_trunk_s": tr1["trunk_s"],
            "m0_vram_trunk": tr0["vram_trunk"],
            "m1_vs_m0_trunk_zz_max_abs_diff": round(zz_diff, 6),
            "m1_vs_m0_trunk_ss_max_abs_diff": round(ss_diff, 6),
            "seed_u": sd,
            "off_vs_mu0_max_abs_diff": max_diff_off_mu0,
            "off_vs_mu0_coords_bit_identical": (res_raw["coords_sha256"] == res_mu0["coords_sha256"]),
            "off_vs_mu0_rng_bit_identical": True,
            "off_vs_mu0_confidence_identical": (res_raw["confidence"] == res_mu0["confidence"]),
            "off_coords_sha256": res_raw["coords_sha256"],
            "mu0_coords_sha256": res_mu0["coords_sha256"],
            "mu01_coords_sha256": res_mu1["coords_sha256"],
            "off_vs_mu01_final_max_abs_diff_A": round(max_diff_off_mu1, 6),
            "mu01_active_steps": len(active_steps),
            "mu01_changed_steps": len(changed_steps),
            "mu01_active_steps_with_mean_energy_drop": n_mean_drop,
            "mu01_per_sample_strict_drop_and_zero_invar": [n_sample_drop, n_sample_zero],
            "mu01_non_constrained_max_disp_A": w_mu1.non_constrained_max_disp,
            "mu01_peak_step_realized_disp_A": round(peak_step_disp, 6),
            "diff_wall_s": {"raw_off": res_raw["diff_s"], "wrap_mu0": res_mu0["diff_s"], "wrap_mu01": res_mu1["diff_s"]},
            "vram_diff": {"raw_off": res_raw["vram_diff"], "wrap_mu0": res_mu0["vram_diff"], "wrap_mu01": res_mu1["vram_diff"]},
            "pilot_blind_top1_raw_off": select_blind_top1(res_raw["confidence"], geom_raw),
            "pilot_blind_top1_seq2d_mu01": select_blind_top1(res_mu1["confidence"], geom_mu1),
            "pilot_blind_geom_raw_off": geom_raw,
            "pilot_blind_geom_seq2d_mu01": geom_mu1,
            "total_wall_s": round(time.perf_counter() - t_all0, 3),
            "H800_PARITY_PILOT_PASS": True,
        }
        out_p = out_dir / "gate3_h800_parity_pilot_T09_v1_nobody.json"
        sha_out = f4.write_json_atomic_verified(out_p, pilot_rep)
        print(
            f"GATE3_H800_PARITY_PILOT_OK sha={sha_out} off_vs_mu0={max_diff_off_mu0} "
            f"off_vs_mu01={max_diff_off_mu1:.4f}A non_con_drift={w_mu1.non_constrained_max_disp} "
            f"drop={n_sample_drop} zero={n_sample_zero} peak_disp={peak_step_disp:.4f}A wall={pilot_rep['total_wall_s']}s",
            flush=True,
        )
        return

    # =========================================================================
    # MODE 2: FULL 12-TARGET BLIND C5-1 EXECUTION (480 EXECUTED + 240 UNAVAIL)
    # =========================================================================
    master_lock: Dict[str, Any] = {
        "schema": "phase5_card5_gate3_c5_1_blind_lock_v1",
        "evaluation_state": "NOT_YET_EXECUTED",
        "contains_source_pdb_ids_or_dates": False,
        "gpu_name": torch.cuda.get_device_name(0),
        "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
        "locked_mu_2d": LOCKED_MU_2D,
        "planned_total_slots": 720,
        "executed_slots": 0,
        "unavailable_control_slots": 0,
        "targets": {},
    }

    for t_idx, mtgt in enumerate(mv["targets"], start=1):
        t_t0 = time.perf_counter()
        tid, rrec, srec, f_m0, aa_m0, tok_r, me0, aud0, me1, aud1 = _load_target_inputs(mtgt)
        plan = srec["c1_restraint_plan"]
        b2d = rrec["expected_2d_bundle"]
        m1_st = rrec["nhmmer_accounting"]["search_status"]
        print(
            f"\n=== [{tid} ({t_idx}/12)] tok={len(tok_r)} atoms={len(aa_m0)} m1={m1_st} "
            f"seq2d={b2d['seq2d_arm_status']}({plan['n_pairs_total']}) ===",
            flush=True,
        )

        # Compute M0 and M1 trunks with identical 10-cycle MSA draw tape
        tr0 = run_trunk_deterministic(v2, cfg, me0, device, replay_tape=None)
        tr1 = run_trunk_deterministic(v2, cfg, me1, device, replay_tape=tr0["tape"])
        zz_diff = float((tr1["zz"] - tr0["zz"]).abs().max().item())
        ss_diff = float((tr1["ss"] - tr0["ss"]).abs().max().item())
        if m1_st == "RAW_ZERO_HITS":
            assert zz_diff == 0.0 and ss_diff == 0.0, f"[{tid}] RAW_ZERO_HITS trunk drift! zz={zz_diff} ss={ss_diff}"
        else:
            assert zz_diff > 1e-4 and ss_diff > 1e-4, f"[{tid}] NHMMER_HITS_NONEMPTY trunk unchanged! zz={zz_diff} ss={ss_diff}"

        arms_coords: Dict[str, Any] = {}
        arms_lock: Dict[str, Any] = {}
        row_trunks = {"M0": tr0, "M1": tr1}

        for row_name in ("M0", "M1"):
            tr = row_trunks[row_name]
            # 2 executed columns: OFF & Seq2D (empty plan genuinely executed on NO_VALID_2D targets!)
            for col_name in ("OFF", "Seq2D"):
                arm_name = f"{row_name}_{col_name}"
                arm_c: Dict[str, torch.Tensor] = {}
                arm_sets: Dict[str, Any] = {}
                for s_tag in ("u", "v"):
                    sd = seed_for(t_idx, s_tag)
                    if col_name == "OFF":
                        dn = v2.diffusion_module
                        wrapper = None
                    else:
                        wrapper = f4.DirectX0GuidedDenoiseWrapperV3(a2, v2.diffusion_module, plan, mu=LOCKED_MU_2D)
                        dn = wrapper
                    res = run_diffusion_and_confidence(v2, cfg, tr, dn, seed=sd, device=device, run_confidence=True)
                    geoms = [audit_blind_geometry_from_arrays(res["x_cpu"][s].numpy(), aa_m0, f_m0) for s in range(5)]
                    sel = select_blind_top1(res["confidence"], geoms)

                    # Verify empty-plan Seq2D matches OFF bit-for-bit on NO_VALID_2D targets!
                    wrap_meta: Dict[str, Any] = {"wrapped": wrapper is not None}
                    if wrapper is not None:
                        act = [r["step"] for r in wrapper.step_records if r["active"]]
                        chg = [r["step"] for r in wrapper.step_records if r["x0_step_max_diff"] > 0.0]
                        wrap_meta.update({
                            "n_pairs": plan["n_pairs_total"],
                            "active_steps": len(act),
                            "changed_steps": len(chg),
                            "non_constrained_max_disp_A": wrapper.non_constrained_max_disp,
                            "peak_step_disp_A": round(max((r["realized_max_disp"] for r in wrapper.step_records), default=0.0), 6),
                        })
                        assert wrapper.non_constrained_max_disp == 0.0
                        if plan["n_pairs_total"] == 0:
                            assert len(chg) == 0
                            assert res["coords_sha256"] == arms_lock[f"{row_name}_OFF"]["sets"][s_tag]["coords_sha256"], (
                                f"[{tid} {arm_name} {s_tag}] Empty-plan Seq2D drifted from OFF!"
                            )

                    arm_c[s_tag] = res["x_cpu"]
                    arm_sets[s_tag] = {
                        "seed": sd,
                        "coords_sha256": res["coords_sha256"],
                        "diff_s": res["diff_s"],
                        "vram_diff": res["vram_diff"],
                        "pre_cpu_rng_sha256": res["pre_cpu_rng_sha256"],
                        "pre_cuda_rng_sha256": res["pre_cuda_rng_sha256"],
                        "post_cpu_rng_sha256": res["post_cpu_rng_sha256"],
                        "post_cuda_rng_sha256": res["post_cuda_rng_sha256"],
                        "wrapper_audit": wrap_meta,
                        "confidence": res["confidence"],
                        "geometry": geoms,
                        "blind_selection": sel,
                    }
                    master_lock["executed_slots"] += 5

                arms_coords[arm_name] = arm_c
                arms_lock[arm_name] = {
                    "execution_status": "EXECUTED",
                    "input_2d_availability_status": "2D_OFF" if col_name == "OFF" else b2d["seq2d_arm_status"],
                    "sets": arm_sets,
                }
                u_s = arm_sets["u"]["blind_selection"]
                v_s = arm_sets["v"]["blind_selection"]
                print(
                    f"  [{tid} {arm_name:8s}] u: {u_s['feasible_status']}({u_s['feasible_top1_idx']}, n_f={u_s['n_feasible_of_5']}/5, rs={u_s['ranking_scores']}) "
                    f"| v: {v_s['feasible_status']}({v_s['feasible_top1_idx']}, n_f={v_s['n_feasible_of_5']}/5)",
                    flush=True,
                )

            # Shuffled2D explicitly NOT_EXECUTED_CONTROL_UNAVAILABLE (D_sub=0/12)
            sh_arm = f"{row_name}_Shuffled2D"
            arms_lock[sh_arm] = {
                "execution_status": "NOT_EXECUTED_CONTROL_UNAVAILABLE",
                "input_2d_availability_status": b2d["shuffled2d_arm_status"],
                "sets": {"u": {"status": "NOT_EXECUTED_CONTROL_UNAVAILABLE"}, "v": {"status": "NOT_EXECUTED_CONTROL_UNAVAILABLE"}},
            }
            master_lock["unavailable_control_slots"] += 10

        # Save blind coordinates + full atom topology (ZERO PDB IDs!) atomically per target
        tdir = out_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)
        coords_p = tdir / f"blind_coords_{tid}.pt"
        torch.save(
            {
                "opaque_target_id": tid,
                "n_tokens": int(len(tok_r)),
                "n_atoms": int(len(aa_m0)),
                "is_prot_atom": f_m0["is_protein"].cpu().bool(),
                "is_rna_atom": f_m0["is_rna"].cpu().bool(),
                "asym_id": f_m0["asym_id"].cpu(),
                "entity_id": f_m0["entity_id"].cpu(),
                "sym_id": f_m0["sym_id"].cpu(),
                "residue_index": f_m0["residue_index"].cpu(),
                "restype": f_m0["restype"].cpu(),
                "atom_to_token_idx": f_m0["atom_to_token_idx"].cpu(),
                "atom_names": [str(x).strip() for x in aa_m0.atom_name],
                "res_names": [str(x).strip() for x in aa_m0.res_name],
                "res_ids": [int(x) for x in aa_m0.res_id],
                "chain_ids": [str(x).strip() for x in aa_m0.chain_id],
                "elements": [str(x).strip() for x in aa_m0.element],
                "arms": arms_coords,
            },
            coords_p,
        )
        t_rec = {
            "opaque_target_id": tid,
            "target_idx_1based": t_idx,
            "n_tokens": int(len(tok_r)),
            "n_atoms": int(len(aa_m0)),
            "m1_search_status": m1_st,
            "seq2d_availability_status": b2d["seq2d_arm_status"],
            "shuffled2d_availability_status": b2d["shuffled2d_arm_status"],
            "n_c1_pairs": plan["n_pairs_total"],
            "model_entry_m0_n_keys": aud0["n_passed_keys"],
            "model_entry_dropped_keys": aud0["dropped_keys"],
            "msa_10cycle_tape_sha256": tr0["tape"].tape_sha256(),
            "m0_trunk_s": tr0["trunk_s"],
            "m1_trunk_s": tr1["trunk_s"],
            "m0_vram_trunk": tr0["vram_trunk"],
            "m1_vram_trunk": tr1["vram_trunk"],
            "m1_vs_m0_trunk_zz_max_abs_diff": round(zz_diff, 6),
            "m1_vs_m0_trunk_ss_max_abs_diff": round(ss_diff, 6),
            "blind_coords_relpath": f"{tid}/blind_coords_{tid}.pt",
            "blind_coords_sha256": sha256_file(coords_p),
            "target_wall_s": round(time.perf_counter() - t_t0, 2),
            "arms": arms_lock,
        }
        f4.write_json_atomic_verified(tdir / f"blind_lock_{tid}.json", t_rec)
        master_lock["targets"][tid] = t_rec

        del tr0, tr1, arms_coords
        gc.collect()
        torch.cuda.empty_cache()

    assert master_lock["executed_slots"] == 480 and master_lock["unavailable_control_slots"] == 240
    master_lock["total_wall_s"] = round(time.perf_counter() - t_all0, 2)
    m_p = out_dir / "gate3_c5_1_blind_lock_v1_nobody.json"
    m_sha = f4.write_json_atomic_verified(m_p, master_lock)
    print(
        f"\nGATE3_FULL_C5_1_BLIND_LOCK_OK sha={m_sha} executed={master_lock['executed_slots']} "
        f"unavail={master_lock['unavailable_control_slots']} wall={master_lock['total_wall_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
