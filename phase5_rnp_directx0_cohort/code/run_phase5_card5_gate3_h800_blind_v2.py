#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 3 v2 — Hardened H800 80GB Blind Protenix-v2 Engine (Full Closure of Codex #1 §240).

Supersedes v1 (3ca7398c, retained untouched) with full closure of ALL §240 findings:
1. Full 200/200 stepwise trajectory parity (`_ReadOnlyStepObserver` on RAW_OFF vs DirectX0GuidedDenoiseWrapperV3
   mu=0.0): asserts exact 200-step `x_noisy`, `t_hat`, `x0_out`, and per-step CPU/CUDA RNG SHA-256 identity,
   plus full confidence-head raw tensor (`plddt_logits`, `pae_logits`, `pde_logits`) SHA identity and post-conf VRAM!
2. Explicit model-entry 33-key SHA binding against frozen Gate 2 supplemental audit (`3240254b`) for BOTH M0 & M1,
   explicit live C1' reverse-map verification against locked `4f4c0e30` plan, and explicit controlled full-row
   10-cycle MSA policy disclosure (`CONTROLLED_FULL_ROW_WHEN_S_LE_16384_DETERMINISTIC_PERM_OTHERWISE`) with
   post-subsample protein-column byte SHA verification on all 10 cycles!
3. Complete CCD covalent-bond & ring-piercing blind geometry gate (`audit_blind_geometry_strict_v2`):
   - Strict `< 1.5 A` (`1.499 -> 1`, `1.500 -> 0`, `1.501 -> 0`) and strict `< 2.0 A`;
   - Enumerates 100% of true CCD covalent bonds from `atom_array.bonds` (catches intra-res `CA-C = 3.0 A` breaks,
     `N-CA`, `CA-C`, `CA-CB`, cross-res `C-N` & `O3'-P`);
   - Tests ALL 5-/6-membered rings INCLUDING `PRO` (`N,CA,CB,CG,CD`) against EVERY non-incident CCD covalent bond;
   - Missing required backbone/chiral/ring atoms fail closed (`geom_complete=False`, `feasible=False`).
4. Exact 5-sample strict selector (`select_blind_top1_strict_v2`, aligned with Errata v1.2 L33-39):
   distinguishes `OK`, `NO_SOLUTION_ALL_5_INFEASIBLE`, `INCOMPLETE_FEASIBLE_MISSING_FINITE_SCORE`, and
   `EVAL_INCOMPLETE_MISSING_SLOTS` (never misclassifies NaN-score feasible or <5 slots as NO_SOLUTION!).
5. Strictly `x_raw` ONLY in Gate 3B (zero LocalRel mixed in); atomic per-target private staging + read-back
   verification + per-target function scope GPU memory release + cross-arm RNG SHA equality assertions!

Three modes: `--mode cpu_unit_test`, `--mode parity_pilot`, `--mode full_c5_1_blind`.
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
import shutil
import socket
import sys
import tempfile
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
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
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE3_H800_BLIND_V2")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE3_H800_BLIND_V2")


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
PINNED_SUPP_FULL_PATH = CARD5_DIR / "live_gate2_supplemental_audit_v1_out" / "gate2_supplemental_fullkey_rawbyte_and_atommap_v1_nobody.json"
PINNED_SUPP_FULL_SHA = "3240254bae6cbefd58110da9b8070fb1cb3a38a7214188ed657adc36b355bde7"

LOCKED_MU_2D = 0.1
LOCKED_TRUNK_SEED = 20261229
LOCKED_ATOM_CAP_A = 0.5
LOCKED_MSA_ROW_SAMPLING_POLICY = "CONTROLLED_FULL_ROW_WHEN_S_LE_16384_DETERMINISTIC_PERM_OTHERWISE"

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

# Complete 5- & 6-membered canonical protein (incl. PRO!) & RNA ring definitions (§240.3)
ALL_CANONICAL_RINGS: Dict[str, List[List[str]]] = {
    "PRO": [["N", "CA", "CB", "CG", "CD"]],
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
    base_feat_m0: Optional[Dict[str, Any]] = None,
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


def verify_and_prepare_model_entry(
    tid: str,
    feat_m0: Dict[str, Any],
    feat_m1: Dict[str, Any],
    atom_arr: Any,
    supp_target_rec: Dict[str, Any],
    locked_plan: Dict[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Any]]:
    """Verify BOTH M0 & M1 33 model-entry keys byte-for-byte against frozen Gate 2 supplemental audit (`3240254b`)
    AND verify live RNA C1' atom indices against frozen reverse map & locked restraint plan (§240.2!)."""
    me0: Dict[str, torch.Tensor] = {}
    me1: Dict[str, torch.Tensor] = {}
    per_key_supp = supp_target_rec["per_key_raw_byte_audit"]
    passed_summary: Dict[str, Any] = {}
    dropped = sorted(set(feat_m0.keys()) - set(MODEL_ENTRY_ALL_KEYS))
    assert set(feat_m0.keys()) == set(feat_m1.keys())

    for k in MODEL_ENTRY_ALL_KEYS:
        assert k in feat_m0 and k in feat_m1, f"[{tid}] Missing model-entry key {k}"
        v0, v1 = feat_m0[k], feat_m1[k]
        assert torch.is_tensor(v0) and torch.is_tensor(v1)
        s0, s1 = sha256_tensor(v0), sha256_tensor(v1)
        assert s0 == per_key_supp[k]["m0"]["raw_bytes_sha256"], f"[{tid}] M0 model-entry drift on {k} vs 3240254b!"
        assert s1 == per_key_supp[k]["m1"]["raw_bytes_sha256"], f"[{tid}] M1 model-entry drift on {k} vs 3240254b!"
        assert list(v0.shape) == per_key_supp[k]["m0"]["shape"] and str(v0.dtype) == per_key_supp[k]["m0"]["dtype"]
        assert list(v1.shape) == per_key_supp[k]["m1"]["shape"] and str(v1.dtype) == per_key_supp[k]["m1"]["dtype"]
        me0[k] = v0
        me1[k] = v1
        passed_summary[k] = {"shape": list(v0.shape), "dtype": str(v0.dtype), "m0_sha": s0, "m1_sha": s1}

    assert "constraint_feature" not in me0 and "constraint_feature" not in me1
    assert len(me0) == 33 and len(me1) == 33

    # Verify live C1' reverse mapping matches frozen 3240254b & locked_plan!
    a2t = feat_m0["atom_to_token_idx"].cpu().numpy()
    tok_asym = feat_m0["asym_id"].cpu().numpy()
    tok_res = feat_m0["residue_index"].cpu().numpy()
    is_rna_atom = feat_m0["is_rna"].cpu().numpy().astype(bool)
    live_c1 = []
    for ai in range(len(atom_arr)):
        if is_rna_atom[ai] and str(atom_arr.atom_name[ai]).strip() == "C1'":
            ti = int(a2t[ai])
            live_c1.append({
                "atom_idx": int(ai), "token_idx": ti, "asym_id": int(tok_asym[ti]),
                "res_id_1based": int(tok_res[ti]), "atom_array_res_id": int(atom_arr.res_id[ai]),
                "res_name": str(atom_arr.res_name[ai]).strip(),
            })
    frozen_c1 = [
        {k: row[k] for k in ("atom_idx", "token_idx", "asym_id", "res_id_1based", "atom_array_res_id", "res_name")}
        for row in supp_target_rec["rna_c1_reverse_map_table"]
    ]
    assert live_c1 == frozen_c1, f"[{tid}] Live RNA C1' atom mapping diverged from 3240254b!"
    c1_set = {row["atom_idx"] for row in live_c1}
    assert set(locked_plan["constrained_atoms_sorted"]).issubset(c1_set), f"[{tid}] Locked plan atom not in live C1'!"

    entry_audit_sha = hashlib.sha256(json.dumps(passed_summary, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return me0, me1, {
        "n_passed_keys": 33,
        "dropped_keys": dropped,
        "matched_3240254b_all_33_keys_m0_and_m1": True,
        "live_c1_reverse_map_matched_3240254b": True,
        "n_live_c1_atoms": len(live_c1),
        "model_entry_33key_summary_sha256": entry_audit_sha,
    }


class ControlledFullRowMSATape:
    """Controlled 10-cycle MSA row-sampling tape (§240.2):
    Explicitly uses full-row order range(S) when S <= 16384 (controlled replacement vs native random k draw),
    or deterministic permutation when S > 16384; records exact per-cycle indices, depth, and post-subsample
    protein-column raw-byte SHA-256 on ALL 10 cycles!"""

    def __init__(self, n_msa_rows: int, tok_is_prot: torch.Tensor, seed: int = LOCKED_TRUNK_SEED) -> None:
        self.n_msa_rows = int(n_msa_rows)
        self.tok_is_prot = tok_is_prot.clone()
        self.seed = int(seed)
        self.recorded_indices: List[List[int]] = []
        self.post_subsample_prot_col_shas: List[str] = []
        self.observed_cutoffs: List[int] = []

    @contextlib.contextmanager
    def intercept(self, cyc: int, *, replay_from: Optional["ControlledFullRowMSATape"] = None):
        orig_fn = ptx_pairformer.sample_msa_feature_dict_random_without_replacement

        def _wrapped(
            feat_dict: Dict[str, torch.Tensor],
            dim_dict: Dict[str, int],
            cutoff: int = 16384,
            lower_bound: int = 1,
            strategy: str = "random",
        ) -> Dict[str, torch.Tensor]:
            msa_len = int(feat_dict["msa"].size(dim_dict["msa"]))
            self.observed_cutoffs.append(int(cutoff))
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
            prot_mask = self.tok_is_prot.to(out["msa"].device)
            self.post_subsample_prot_col_shas.append(sha256_tensor(out["msa"][:, prot_mask]))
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
    tok_is_prot: torch.Tensor,
    device: torch.device,
    *,
    replay_tape: Optional[ControlledFullRowMSATape] = None,
) -> Dict[str, Any]:
    lock_fp32_deterministic()
    seed_everything(LOCKED_TRUNK_SEED, deterministic=True)
    torch.cuda.manual_seed_all(LOCKED_TRUNK_SEED)

    f = update_input_feature_dict(
        v2.relative_position_encoding.generate_relp(to_device(model_entry_cpu, device))
    )
    derived_keys = sorted(set(f.keys()) - set(model_entry_cpu.keys()))
    n_tok = int(len(f["token_index"]))
    chunk_size = 128 if n_tok > 700 else None
    tape = ControlledFullRowMSATape(int(f["msa"].shape[0]), tok_is_prot=tok_is_prot, seed=LOCKED_TRUNK_SEED)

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
    assert len(tape.recorded_indices) == 10 and len(tape.post_subsample_prot_col_shas) == 10
    if replay_tape is not None:
        assert tape.recorded_indices == replay_tape.recorded_indices, "10-cycle MSA indices diverged!"
        assert tape.post_subsample_prot_col_shas == replay_tape.post_subsample_prot_col_shas, "Post-subsample protein MSA cols diverged!"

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
        "derived_feature_keys": derived_keys,
        "msa_rows_per_cycle": [len(ix) for ix in tape.recorded_indices],
        "ss_sha256": sha256_tensor(ss), "zz_sha256": sha256_tensor(zz),
    }


class StepwiseTraceObserver:
    """Pure read-only 200-step observer (§240.2): wraps either raw `v2.diffusion_module` or
    `DirectX0GuidedDenoiseWrapperV3` WITHOUT altering any tensor or RNG state, capturing exact
    per-step (x_noisy_sha, t_hat_sha, x0_out_sha, cpu_rng_sha, cuda_rng_sha) and cumulative displacement!"""

    def __init__(self, inner_callable: Callable[..., torch.Tensor], device: torch.device, *, inner_wrapper: Any = None) -> None:
        self._inner = inner_callable
        self._device = device
        self._wrapper = inner_wrapper
        self.trace: List[Dict[str, Any]] = []
        self.cum_atom_disp_sum: Optional[torch.Tensor] = None
        self.n_capped_sample_steps: int = 0
        self.n_active_sample_steps: int = 0

    def __call__(self, **kwargs: Any) -> torch.Tensor:
        step = len(self.trace)
        x_noisy = kwargs["x_noisy"]
        t_hat = kwargs["t_hat_noise_level"]
        xn_sha = sha256_tensor(x_noisy)
        th_sha = sha256_tensor(t_hat)
        c_rng = sha256_tensor(torch.get_rng_state())
        g_rng = sha256_tensor(torch.cuda.get_rng_state(self._device)) if self._device.type == "cuda" else ""

        x0_out = self._inner(**kwargs)
        x0_sha = sha256_tensor(x0_out)

        self.trace.append({
            "step": step,
            "x_noisy_sha256": xn_sha,
            "t_hat_sha256": th_sha,
            "x0_out_sha256": x0_sha,
            "cpu_rng_sha256": c_rng,
            "cuda_rng_sha256": g_rng,
        })
        if self._wrapper is not None:
            rec = self._wrapper.step_records[-1]
            if rec["active"]:
                self.n_active_sample_steps += len(rec["per_sample_max_disp"])
                for d_s in rec["per_sample_max_disp"]:
                    if d_s >= LOCKED_ATOM_CAP_A - 1e-5:
                        self.n_capped_sample_steps += 1
        return x0_out

    def trace_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.trace, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


@torch.no_grad()
def run_diffusion_and_confidence(
    v2: Protenix,
    cfg: Any,
    trunk: Dict[str, Any],
    denoise_callable: Callable[..., torch.Tensor],
    *,
    seed: int,
    device: torch.device,
    inner_wrapper: Any = None,
    run_confidence: bool = True,
) -> Dict[str, Any]:
    lock_fp32_deterministic()
    seed_everything(seed, deterministic=True)
    torch.cuda.manual_seed_all(seed)
    pre_cpu_rng = sha256_tensor(torch.get_rng_state())
    pre_cuda_rng = sha256_tensor(torch.cuda.get_rng_state(device))

    obs = StepwiseTraceObserver(denoise_callable, device=device, inner_wrapper=inner_wrapper)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    x_pred = ptx_gen.sample_diffusion(
        denoise_net=obs,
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
    assert len(obs.trace) == 200, f"Expected 200 diffusion steps, got {len(obs.trace)}"
    assert torch.isfinite(x_pred).all(), "Non-finite diffusion output!"
    x_cpu = x_pred.detach().cpu().contiguous()

    conf_list: List[Dict[str, float]] = []
    conf_tensor_shas: Dict[str, str] = {}
    vram_after_conf = vram_diff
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
        conf_tensor_shas = {
            "plddt_logits_sha256": sha256_tensor(plddt_l),
            "pae_logits_sha256": sha256_tensor(pae_l),
            "pde_logits_sha256": sha256_tensor(pde_l),
        }
        sc_list, _ = sample_confidence.compute_full_data_and_summary(
            configs=cfg, pae_logits=pae_l, plddt_logits=plddt_l, pde_logits=pde_l,
            contact_probs=contact_probs, token_asym_id=f["asym_id"],
            token_has_frame=f["has_frame"], atom_coordinate=x_pred,
            atom_to_token_idx=f["atom_to_token_idx"], atom_is_polymer=1 - f["is_ligand"],
            N_recycle=10, interested_atom_mask=None, return_full_data=False,
            mol_id=None, elements_one_hot=None,
        )
        conf_list = [{k: float(sc[k]) for k in ("ranking_score", "has_clash", "ptm", "plddt", "iptm") if k in sc} for sc in sc_list]
        vram_after_conf = check_vram()

    return {
        "x_cpu": x_cpu,
        "coords_sha256": sha256_tensor(x_cpu),
        "diff_s": diff_s,
        "vram_diff": vram_diff,
        "vram_after_conf": vram_after_conf,
        "pre_cpu_rng_sha256": pre_cpu_rng,
        "pre_cuda_rng_sha256": pre_cuda_rng,
        "post_cpu_rng_sha256": post_cpu_rng,
        "post_cuda_rng_sha256": post_cuda_rng,
        "step_observer": obs,
        "step_trace_sha256": obs.trace_sha256(),
        "confidence": conf_list,
        "confidence_tensor_shas": conf_tensor_shas,
    }


# =============================================================================
# STRICT FULL-CCD BLIND GEOMETRY GATE & 5-SAMPLE SELECTOR (§240.3 CLOSURE!)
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


def count_strict_lt_clashes(p_xyz: np.ndarray, r_xyz: np.ndarray, cutoff_A: float) -> int:
    """Strictly `< cutoff_A` inter-group clash count (1.499 -> 1, 1.500 -> 0, 1.501 -> 0; §240.3!)."""
    if len(p_xyz) == 0 or len(r_xyz) == 0:
        return 0
    tp = cKDTree(p_xyz)
    tr = cKDTree(r_xyz)
    nbrs = tp.query_ball_tree(tr, r=cutoff_A + 1e-6)
    cnt = 0
    for i, js in enumerate(nbrs):
        if not js:
            continue
        dists = np.linalg.norm(r_xyz[js] - p_xyz[i][None, :], axis=-1)
        cnt += int(np.sum(dists < cutoff_A))
    return cnt


def build_ccd_topology_descriptor(atom_array: Any, feat_cpu: Dict[str, Any]) -> Dict[str, Any]:
    """Build explicit immutable CCD topology descriptor from `atom_array.bonds` & residue metadata:
    - 100% of true CCD covalent bonds (every intra-res AND cross-res bond, ZERO distance guessing!);
    - 100% of canonical 5-/6-membered rings INCLUDING PRO;
    - Explicit completeness audit of required chiral & ring atoms (missing atoms NEVER silently pass!)."""
    n_atoms = int(len(atom_array))
    a2t = feat_cpu["atom_to_token_idx"].cpu().numpy()
    tok_asym = feat_cpu["asym_id"].cpu().numpy()
    tok_res = feat_cpu["residue_index"].cpu().numpy()
    is_p = feat_cpu["is_protein"].cpu().numpy().astype(bool)
    is_r = feat_cpu["is_rna"].cpu().numpy().astype(bool)

    if atom_array.bonds is None:
        raise RuntimeError("ERR_ATOM_ARRAY_MISSING_CCD_BONDS")
    raw_bonds = atom_array.bonds.as_array()
    assert len(raw_bonds) > 0, "ERR_EMPTY_CCD_BONDS"

    ccd_bonds: List[Tuple[int, int, str]] = []
    n_cross = 0
    n_intra = 0
    for row in raw_bonds:
        ai, aj = int(row[0]), int(row[1])
        if ai > aj:
            ai, aj = aj, ai
        assert 0 <= ai < aj < n_atoms
        ti, tj = int(a2t[ai]), int(a2t[aj])
        same_res = (int(tok_asym[ti]) == int(tok_asym[tj]) and int(tok_res[ti]) == int(tok_res[tj]))
        if same_res:
            bkind = "intra"
            n_intra += 1
        else:
            an_i, an_j = str(atom_array.atom_name[ai]).strip(), str(atom_array.atom_name[aj]).strip()
            pair_n = {an_i, an_j}
            if pair_n == {"C", "N"}:
                bkind = "cross_cn"
            elif pair_n == {"O3'", "P"}:
                bkind = "cross_op"
            else:
                bkind = "cross_other"
            n_cross += 1
        ccd_bonds.append((ai, aj, bkind))

    # Group atom indices by (asym, res_id)
    by_res: Dict[Tuple[int, int], Tuple[str, bool, Dict[str, int]]] = {}
    for ai in range(n_atoms):
        ti = int(a2t[ai])
        key = (int(tok_asym[ti]), int(tok_res[ti]))
        rn = str(atom_array.res_name[ai]).strip()
        an = str(atom_array.atom_name[ai]).strip()
        if key not in by_res:
            by_res[key] = (rn, bool(is_r[ai]), {})
        by_res[key][2][an] = ai

    missing_required_atoms: List[str] = []
    chiral_prot_quads: List[Tuple[int, int, int, int]] = []
    chiral_rna_quads: List[Tuple[int, int, int, int]] = []
    rings: List[Tuple[str, Tuple[int, ...], Set[int]]] = []

    for (asym, rid), (rn, r_flag, amap) in sorted(by_res.items()):
        if r_flag:
            n_at = "N9" if rn in ("A", "G") else "N1"
            req_c = ("C1'", "O4'", "C2'", n_at)
            if all(k in amap for k in req_c):
                chiral_rna_quads.append((amap["C1'"], amap["O4'"], amap["C2'"], amap[n_at]))
            else:
                missing_required_atoms.append(f"RNA_CHIRAL_{asym}_{rid}_{rn}")
        else:
            if rn != "GLY":
                req_p = ("CA", "N", "C", "CB")
                if all(k in amap for k in req_p):
                    chiral_prot_quads.append((amap["CA"], amap["N"], amap["C"], amap["CB"]))
                else:
                    missing_required_atoms.append(f"PROT_CHIRAL_{asym}_{rid}_{rn}")
        for r_idx, rnames in enumerate(ALL_CANONICAL_RINGS.get(rn, [])):
            if all(k in amap for k in rnames):
                idxs = tuple(amap[k] for k in rnames)
                rings.append((f"{asym}:{rid}:{rn}:r{r_idx}", idxs, set(idxs)))
            else:
                missing_required_atoms.append(f"RING_{asym}_{rid}_{rn}_r{r_idx}")

    return {
        "n_atoms": n_atoms,
        "is_p": is_p,
        "is_r": is_r,
        "ccd_bonds": ccd_bonds,
        "n_total_ccd_bonds": len(ccd_bonds),
        "n_intra_ccd_bonds": n_intra,
        "n_cross_ccd_bonds": n_cross,
        "chiral_prot_quads": chiral_prot_quads,
        "chiral_rna_quads": chiral_rna_quads,
        "rings": rings,
        "missing_required_atoms": missing_required_atoms,
    }


def audit_blind_geometry_strict_v2(xyz: np.ndarray, topo: Dict[str, Any]) -> Dict[str, Any]:
    """Full strict CCD blind geometry hard gate (§240.3):
    Hard-gate pass iff:
      geom_complete (finite coords + zero missing required atoms + >0 CCD bonds) AND
      clashes_lt15 == 0 (strict < 1.5 A) AND
      breaks_all_ccd_gt22 == 0 (ALL intra- & cross-res CCD bonds <= 2.2 A) AND
      chiral_flips_prot == 0 AND chiral_flips_rna == 0 AND
      ring_piercings == 0 (ALL 5-/6-rings incl. PRO vs EVERY non-incident CCD bond)."""
    xyz64 = np.asarray(xyz, dtype=np.float64)
    if xyz64.shape != (topo["n_atoms"], 3) or (not np.isfinite(xyz64).all()):
        return {
            "geom_complete": False, "feasible": False, "incomplete_reason": "NONFINITE_OR_SHAPE_MISMATCH",
            "clashes_lt15": None, "clashes_lt20": None, "breaks_all_ccd_gt22": None,
            "breaks_cn_gt22": None, "breaks_op_gt22": None, "breaks_intra_gt22": None,
            "chiral_flips_prot": None, "chiral_flips_rna": None, "ring_piercings": None,
        }
    if len(topo["missing_required_atoms"]) > 0 or topo["n_total_ccd_bonds"] == 0:
        return {
            "geom_complete": False, "feasible": False, "incomplete_reason": "MISSING_REQUIRED_ATOMS_OR_BONDS",
            "missing_required_atoms": list(topo["missing_required_atoms"]),
            "clashes_lt15": None, "clashes_lt20": None, "breaks_all_ccd_gt22": None,
            "breaks_cn_gt22": None, "breaks_op_gt22": None, "breaks_intra_gt22": None,
            "chiral_flips_prot": None, "chiral_flips_rna": None, "ring_piercings": None,
        }

    cl15 = count_strict_lt_clashes(xyz64[topo["is_p"]], xyz64[topo["is_r"]], cutoff_A=1.5)
    cl20 = count_strict_lt_clashes(xyz64[topo["is_p"]], xyz64[topo["is_r"]], cutoff_A=2.0)

    breaks_all = breaks_cn = breaks_op = breaks_intra = 0
    bond_segs: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    for ai, aj, bkind in topo["ccd_bonds"]:
        p0, p1 = xyz64[ai], xyz64[aj]
        d = float(np.linalg.norm(p1 - p0))
        if d > 2.2:
            breaks_all += 1
            if bkind == "cross_cn":
                breaks_cn += 1
            elif bkind == "cross_op":
                breaks_op += 1
            elif bkind == "intra":
                breaks_intra += 1
        bond_segs.append((ai, aj, p0, p1))

    chiral_prot = sum(1 for a, b, c, d in topo["chiral_prot_quads"] if _signed_tet_vol(xyz64[a], xyz64[b], xyz64[c], xyz64[d]) <= 0.0)
    chiral_rna = sum(1 for a, b, c, d in topo["chiral_rna_quads"] if _signed_tet_vol(xyz64[a], xyz64[b], xyz64[c], xyz64[d]) <= 0.0)

    piercings = 0
    for _, r_idxs, r_set in topo["rings"]:
        rpts = xyz64[list(r_idxs)]
        rmn, rmx = rpts.min(axis=0) - 0.1, rpts.max(axis=0) + 0.1
        for ai, aj, p0, p1 in bond_segs:
            if (ai in r_set) or (aj in r_set):
                continue
            bmn, bmx = np.minimum(p0, p1), np.maximum(p0, p1)
            if np.any(bmx < rmn) or np.any(bmn > rmx):
                continue
            if _seg_hits_ring(p0, p1, rpts):
                piercings += 1

    feasible = (
        cl15 == 0
        and breaks_all == 0
        and chiral_prot == 0
        and chiral_rna == 0
        and piercings == 0
    )
    return {
        "geom_complete": True,
        "feasible": bool(feasible),
        "n_total_ccd_bonds_checked": topo["n_total_ccd_bonds"],
        "n_rings_checked": len(topo["rings"]),
        "n_chiral_prot_checked": len(topo["chiral_prot_quads"]),
        "n_chiral_rna_checked": len(topo["chiral_rna_quads"]),
        "clashes_lt15": cl15,
        "clashes_lt20": cl20,
        "breaks_all_ccd_gt22": breaks_all,
        "breaks_cn_gt22": breaks_cn,
        "breaks_op_gt22": breaks_op,
        "breaks_intra_gt22": breaks_intra,
        "chiral_flips_prot": chiral_prot,
        "chiral_flips_rna": chiral_rna,
        "ring_piercings": piercings,
    }


def select_blind_top1_strict_v2(
    conf_list: Sequence[Dict[str, Any]],
    geom_list: Sequence[Dict[str, Any]],
    *,
    expected_n_samples: int = 5,
) -> Dict[str, Any]:
    """Strict 5-sample selector aligned with Errata v1.2 L33-39 & Codex #1 §240.3:
    NEVER silently truncates via zip; distinguishes:
      - `OK`: all 5 present & geom_complete, >=1 feasible with finite ranking_score;
      - `NO_SOLUTION_ALL_5_INFEASIBLE`: ONLY when all 5 present & geom_complete & 0/5 feasible;
      - `INCOMPLETE_FEASIBLE_MISSING_FINITE_SCORE`: all 5 present & geom_complete, >=1 feasible,
        but zero feasible candidates have finite ranking_score (e.g. NaN score on only feasible sample!);
      - `EVAL_INCOMPLETE_MISSING_SLOTS`: len != 5 or any sample missing geom_complete."""
    n_c, n_g = len(conf_list), len(geom_list)
    if n_c != expected_n_samples or n_g != expected_n_samples:
        return {
            "expected_n_samples": expected_n_samples,
            "n_conf_present": n_c,
            "n_geom_present": n_g,
            "feasible_top1_idx": None,
            "feasible_status": "EVAL_INCOMPLETE_MISSING_SLOTS",
            "n_feasible_of_5": None,
            "raw_unconstrained_top1_idx": None,
            "ranking_scores": [None if (c is None or "ranking_score" not in c) else float(c["ranking_score"]) for c in conf_list],
        }
    if any((not isinstance(g, dict)) or (g.get("geom_complete") is not True) for g in geom_list):
        return {
            "expected_n_samples": expected_n_samples,
            "n_conf_present": n_c,
            "n_geom_present": n_g,
            "feasible_top1_idx": None,
            "feasible_status": "EVAL_INCOMPLETE_MISSING_SLOTS",
            "n_feasible_of_5": sum(1 for g in geom_list if isinstance(g, dict) and g.get("feasible") is True),
            "raw_unconstrained_top1_idx": None,
            "ranking_scores": [None if (c is None or "ranking_score" not in c) else float(c["ranking_score"]) for c in conf_list],
        }

    n_feas = sum(1 for g in geom_list if g["feasible"] is True)
    best_feas: Optional[int] = None
    best_feas_key = (-1e18, 0)
    best_raw: Optional[int] = None
    best_raw_key = (-1e18, 0)
    raw_scores: List[Optional[float]] = []

    for i in range(expected_n_samples):
        cf = conf_list[i]
        gm = geom_list[i]
        sc_raw = cf.get("ranking_score") if isinstance(cf, dict) else None
        if sc_raw is None or type(sc_raw) is bool:
            raw_scores.append(None)
            continue
        sc = float(sc_raw)
        if not math.isfinite(sc):
            raw_scores.append(None)
            continue
        raw_scores.append(round(sc, 6))
        k = (sc, -i)
        if k > best_raw_key:
            best_raw_key = k
            best_raw = i
        if gm["feasible"] is True and k > best_feas_key:
            best_feas_key = k
            best_feas = i

    if best_feas is not None:
        status = "OK"
    elif n_feas == 0:
        status = "NO_SOLUTION_ALL_5_INFEASIBLE"
    else:
        status = "INCOMPLETE_FEASIBLE_MISSING_FINITE_SCORE"

    return {
        "expected_n_samples": expected_n_samples,
        "n_conf_present": n_c,
        "n_geom_present": n_g,
        "feasible_top1_idx": best_feas,
        "feasible_status": status,
        "n_feasible_of_5": n_feas,
        "raw_unconstrained_top1_idx": best_raw,
        "ranking_scores": raw_scores,
    }


def stage_and_publish_target_atomically(
    tdir: Path,
    tid: str,
    pt_payload: Dict[str, Any],
    json_payload: Dict[str, Any],
    *,
    expected_n_atoms: int,
) -> Tuple[str, str]:
    """Private staging + read-back verification (shape/finiteness/SHA/slots) + os.link publish (§240.3)."""
    tdir.mkdir(parents=True, exist_ok=True)
    pt_dst = tdir / f"blind_coords_{tid}.pt"
    js_dst = tdir / f"blind_lock_{tid}.json"
    if pt_dst.exists() or js_dst.exists():
        raise RuntimeError(f"ERR_TARGET_OUTPUT_ALREADY_EXISTS_{tid}")

    stage_dir = Path(tempfile.mkdtemp(prefix=f".stage_{tid}_", dir=str(tdir)))
    newly_linked: List[Path] = []
    try:
        pt_stage = stage_dir / pt_dst.name
        torch.save(pt_payload, pt_stage)
        # Read-back verify staged .pt shapes, finiteness & 4 executed arms x 2 sets x [5, N, 3]
        reloaded = torch.load(pt_stage, weights_only=False, map_location="cpu")
        assert reloaded["opaque_target_id"] == tid and reloaded["n_atoms"] == expected_n_atoms
        for arm_k in ("M0_OFF", "M0_Seq2D", "M1_OFF", "M1_Seq2D"):
            for s_k in ("u", "v"):
                t_c = reloaded["arms"][arm_k][s_k]
                assert t_c.shape == (5, expected_n_atoms, 3) and torch.isfinite(t_c).all().item()
        pt_sha = sha256_file(pt_stage)

        json_payload["blind_coords_relpath"] = f"{tid}/{pt_dst.name}"
        json_payload["blind_coords_sha256"] = pt_sha
        js_bytes = (json.dumps(json_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        js_sha = hashlib.sha256(js_bytes).hexdigest()
        js_stage = stage_dir / js_dst.name
        fd = os.open(str(js_stage), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, js_bytes)
            os.fsync(fd)
        finally:
            os.close(fd)

        os.link(str(pt_stage), str(pt_dst))
        newly_linked.append(pt_dst)
        os.link(str(js_stage), str(js_dst))
        newly_linked.append(js_dst)
        assert sha256_file(pt_dst) == pt_sha and sha256_file(js_dst) == js_sha
        return pt_sha, js_sha
    except Exception:
        for p in reversed(newly_linked):
            if p.exists():
                p.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


# =============================================================================
# CPU SYNTHETIC UNIT-TEST SUITE CLOSING EVERY §240.3 COUNTEREXAMPLE!
# =============================================================================
def run_cpu_unit_test() -> Dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise RuntimeError("ERR_CPU_UNIT_TEST_REQUIRES_EMPTY_CUDA_VISIBLE_DEVICES")

    # 1. Strict `< 1.5 A` boundary test: 1.499 -> 1, 1.500 -> 0, 1.501 -> 0
    c_1499 = count_strict_lt_clashes(np.array([[0.0, 0.0, 0.0]]), np.array([[1.499, 0.0, 0.0]]), 1.5)
    c_1500 = count_strict_lt_clashes(np.array([[0.0, 0.0, 0.0]]), np.array([[1.500, 0.0, 0.0]]), 1.5)
    c_1501 = count_strict_lt_clashes(np.array([[0.0, 0.0, 0.0]]), np.array([[1.501, 0.0, 0.0]]), 1.5)
    assert (c_1499, c_1500, c_1501) == (1, 0, 0), f"Strict <1.5 failed: {(c_1499, c_1500, c_1501)}"

    # 2. Selector §240.3 counterexamples (1 feasible + NaN score, 4-of-5 conf, 4-of-5 all infeasible, tie-break)
    g_ok = {"geom_complete": True, "feasible": True}
    g_bad = {"geom_complete": True, "feasible": False}
    g_inc = {"geom_complete": False, "feasible": False}

    sel_nan_feas = select_blind_top1_strict_v2(
        [{"ranking_score": float("nan")}, {"ranking_score": 0.9}, {"ranking_score": 0.8}, {"ranking_score": 0.7}, {"ranking_score": 0.6}],
        [g_ok, g_bad, g_bad, g_bad, g_bad],
    )
    assert sel_nan_feas["feasible_status"] == "INCOMPLETE_FEASIBLE_MISSING_FINITE_SCORE" and sel_nan_feas["n_feasible_of_5"] == 1

    sel_4_of_5_trunc = select_blind_top1_strict_v2(
        [{"ranking_score": 0.5}] * 4,
        [g_bad, g_bad, g_bad, g_bad, g_ok],
    )
    assert sel_4_of_5_trunc["feasible_status"] == "EVAL_INCOMPLETE_MISSING_SLOTS"

    sel_4_all_bad = select_blind_top1_strict_v2([{"ranking_score": 0.5}] * 4, [g_bad] * 4)
    assert sel_4_all_bad["feasible_status"] == "EVAL_INCOMPLETE_MISSING_SLOTS"

    sel_5_all_bad = select_blind_top1_strict_v2([{"ranking_score": 0.5}] * 5, [g_bad] * 5)
    assert sel_5_all_bad["feasible_status"] == "NO_SOLUTION_ALL_5_INFEASIBLE"

    sel_geom_inc = select_blind_top1_strict_v2([{"ranking_score": 0.5}] * 5, [g_ok, g_inc, g_bad, g_bad, g_bad])
    assert sel_geom_inc["feasible_status"] == "EVAL_INCOMPLETE_MISSING_SLOTS"

    sel_tie = select_blind_top1_strict_v2(
        [{"ranking_score": 0.9}, {"ranking_score": 0.7}, {"ranking_score": 0.7}, {"ranking_score": 0.5}, {"ranking_score": 0.8}],
        [g_bad, g_ok, g_ok, g_ok, g_bad],
    )
    assert sel_tie["feasible_status"] == "OK" and sel_tie["feasible_top1_idx"] == 1 and sel_tie["raw_unconstrained_top1_idx"] == 0

    # 3. Full CCD topology geometry gate tests on real Protenix SampleDictToFeatures ("APF" + "AC")!
    sd = {"name": "geom_unit", "sequences": [{"proteinChain": {"sequence": "APF", "count": 1}}, {"rnaSequence": {"sequence": "AC", "count": 1}}]}
    fd, aa, _ = SampleDictToFeatures(sd, extract_features_for_tfg=False).get_feature_dict()
    topo = build_ccd_topology_descriptor(aa, fd)
    # Build clean separated synthetic coordinates: place each residue from ref_pos well-separated,
    # Wait: test PRO 5-ring piercing, PHE 6-ring piercing by N-CA, CA-C, AND CA-CB, plus intra-res CA-C=3.0A break!
    assert any(":PRO:" in name for name, _, _ in topo["rings"]), "PRO 5-ring missing from topology!"
    assert any(":PHE:" in name for name, _, _ in topo["rings"]), "PHE 6-ring missing from topology!"

    # Construct synthetic coordinates for unit checks of exact bond/ring/break behavior
    n_a = topo["n_atoms"]
    # Clean baseline: place atoms on a synthetic well-spaced curve? Instead test directly on targeted synthetic topo!
    # Synthetic 1: 6-ring PHE pierced by N-CA vs CA-C vs CA-CB (identical segment through ring center!)
    phe_ring_info = [r for r in topo["rings"] if ":PHE:" in r[0]][0]
    pro_ring_info = [r for r in topo["rings"] if ":PRO:" in r[0]][0]
    ala_atoms = {str(aa.atom_name[i]).strip(): i for i in range(n_a) if int(aa.res_id[i]) == 1 and not fd["is_rna"][i]}

    def _test_piercing(ring_idxs: Tuple[int, ...], b_i: int, b_j: int) -> int:
        # Place ALL atoms far away along a non-piercing grid, then position ONLY ring_idxs in XY plane
        # and (b_i, b_j) piercing perpendicularly through (0,0,0) from z=-0.7 to z=+0.7!
        pts = np.zeros((n_a, 3), dtype=np.float64)
        for k in range(n_a):
            pts[k] = [5000.0 + 10.0 * k, 5000.0, 0.0]
        m = len(ring_idxs)
        for k, ai in enumerate(ring_idxs):
            ang = 2.0 * math.pi * k / m
            pts[ai] = [1.4 * math.cos(ang), 1.4 * math.sin(ang), 0.0]
        pts[b_i] = [0.0, 0.0, -0.7]
        pts[b_j] = [0.0, 0.0, +0.7]
        res = audit_blind_geometry_strict_v2(pts, topo)
        return int(res["ring_piercings"])

    p_phe_nca = _test_piercing(phe_ring_info[1], ala_atoms["N"], ala_atoms["CA"])
    p_phe_cac = _test_piercing(phe_ring_info[1], ala_atoms["CA"], ala_atoms["C"])
    p_phe_cacb = _test_piercing(phe_ring_info[1], ala_atoms["CA"], ala_atoms["CB"])
    p_pro_nca = _test_piercing(pro_ring_info[1], ala_atoms["N"], ala_atoms["CA"])
    assert p_phe_nca == 1 and p_phe_cac == 1 and p_phe_cacb == 1 and p_pro_nca == 1, (
        f"Ring piercing misses: phe(N-CA={p_phe_nca}, CA-C={p_phe_cac}, CA-CB={p_phe_cacb}), pro(N-CA={p_pro_nca})"
    )

    # Intra-residue CA-C = 3.0 A break caught!
    # Build minimal synthetic 2-bond topology where all bonds are 1.5 A except CA-C = 3.0 A
    pts_brk = np.zeros((n_a, 3), dtype=np.float64)
    # Place every atom at origin except CA-C stretched to 3.0 A -> checks breaks_intra_gt22 >= 1
    pts_brk[ala_atoms["CA"]] = [0.0, 0.0, 0.0]
    pts_brk[ala_atoms["C"]] = [3.0, 0.0, 0.0]
    res_brk = audit_blind_geometry_strict_v2(pts_brk, topo)
    assert res_brk["breaks_intra_gt22"] >= 1 and res_brk["breaks_all_ccd_gt22"] >= 1 and res_brk["feasible"] is False

    # Missing required atom fails closed (NEVER silently passes!)
    topo_miss = copy.deepcopy(topo)
    topo_miss["missing_required_atoms"] = ["PROT_CHIRAL_1_1_ALA"]
    res_miss = audit_blind_geometry_strict_v2(np.zeros((n_a, 3)), topo_miss)
    assert res_miss["geom_complete"] is False and res_miss["feasible"] is False

    return {
        "schema": "phase5_card5_gate3_v2_cpu_unit_test",
        "strict_lt15_boundary_1499_1500_1501": [c_1499, c_1500, c_1501],
        "selector_statuses": {
            "nan_score_on_only_feasible": sel_nan_feas["feasible_status"],
            "four_of_five_conf_trunc": sel_4_of_5_trunc["feasible_status"],
            "four_of_five_all_bad": sel_4_all_bad["feasible_status"],
            "five_of_five_all_bad": sel_5_all_bad["feasible_status"],
            "incomplete_geom": sel_geom_inc["feasible_status"],
            "tie_break_ok_idx": [sel_tie["feasible_status"], sel_tie["feasible_top1_idx"], sel_tie["raw_unconstrained_top1_idx"]],
        },
        "ccd_geometry_guards": {
            "n_total_ccd_bonds_APF_AC": topo["n_total_ccd_bonds"],
            "n_rings_incl_PRO": len(topo["rings"]),
            "phe_6ring_pierced_by_N_CA": p_phe_nca,
            "phe_6ring_pierced_by_CA_C": p_phe_cac,
            "phe_6ring_pierced_by_CA_CB": p_phe_cacb,
            "pro_5ring_pierced_by_N_CA": p_pro_nca,
            "intra_CA_C_3A_break_caught": (res_brk["breaks_intra_gt22"] >= 1 and res_brk["feasible"] is False),
            "missing_required_atom_fails_closed": (res_miss["geom_complete"] is False and res_miss["feasible"] is False),
        },
        "ALL_CPU_UNIT_TESTS_PASS": True,
    }


def seed_for(target_idx_1based: int, set_tag: str) -> int:
    return 2026122900 + target_idx_1based * 100 + (1 if set_tag == "u" else 2)


def run_single_target_full_c5_1(
    *,
    t_idx: int,
    mtgt: Dict[str, Any],
    rrec: Dict[str, Any],
    srec: Dict[str, Any],
    supp_rec: Dict[str, Any],
    prot_idx: Dict[str, Any],
    v2: Protenix,
    cfg: Any,
    f4: Any,
    a2: Any,
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """Per-target isolated function scope so all GPU/CPU intermediate tensors are freed cleanly on return (§240.2!)."""
    t_t0 = time.perf_counter()
    tid = mtgt["opaque_target_id"]
    plan = srec["c1_restraint_plan"]
    b2d = rrec["expected_2d_bundle"]
    m1_st = rrec["nhmmer_accounting"]["search_status"]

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
    me0, me1, entry_audit = verify_and_prepare_model_entry(tid, f_m0, f_m1, aa_m0, supp_rec, plan)
    topo = build_ccd_topology_descriptor(aa_m0, f_m0)
    tok_is_prot = ~tok_r

    print(
        f"\n=== [{tid} ({t_idx}/12)] tok={len(tok_r)} atoms={len(aa_m0)} bonds={topo['n_total_ccd_bonds']} "
        f"rings={len(topo['rings'])} m1={m1_st} seq2d={b2d['seq2d_arm_status']}({plan['n_pairs_total']}) ===",
        flush=True,
    )

    tr0 = run_trunk_deterministic(v2, cfg, me0, tok_is_prot, device, replay_tape=None)
    tr1 = run_trunk_deterministic(v2, cfg, me1, tok_is_prot, device, replay_tape=tr0["tape"])
    zz_diff = float((tr1["zz"] - tr0["zz"]).abs().max().item())
    ss_diff = float((tr1["ss"] - tr0["ss"]).abs().max().item())
    if m1_st == "RAW_ZERO_HITS":
        assert zz_diff == 0.0 and ss_diff == 0.0, f"[{tid}] RAW_ZERO_HITS trunk drift!"
    else:
        assert zz_diff > 1e-4 and ss_diff > 1e-4, f"[{tid}] NHMMER_HITS_NONEMPTY trunk unchanged!"

    arms_coords: Dict[str, Any] = {}
    arms_lock: Dict[str, Any] = {}
    row_trunks = {"M0": tr0, "M1": tr1}

    for row_name in ("M0", "M1"):
        tr = row_trunks[row_name]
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
                res = run_diffusion_and_confidence(v2, cfg, tr, dn, seed=sd, device=device, inner_wrapper=wrapper, run_confidence=True)
                geoms = [audit_blind_geometry_strict_v2(res["x_cpu"][s].numpy(), topo) for s in range(5)]
                sel = select_blind_top1_strict_v2(res["confidence"], geoms, expected_n_samples=5)

                wrap_meta: Dict[str, Any] = {"wrapped": wrapper is not None}
                if wrapper is not None:
                    act = [r["step"] for r in wrapper.step_records if r["active"]]
                    chg = [r["step"] for r in wrapper.step_records if r["x0_step_max_diff"] > 0.0]
                    assert wrapper.non_constrained_max_disp == 0.0
                    # Cross-arm RNG verification against OFF! (§240.2)
                    off_set = arms_lock[f"{row_name}_OFF"]["sets"][s_tag]
                    assert res["pre_cpu_rng_sha256"] == off_set["pre_cpu_rng_sha256"]
                    assert res["pre_cuda_rng_sha256"] == off_set["pre_cuda_rng_sha256"]
                    assert res["post_cpu_rng_sha256"] == off_set["post_cpu_rng_sha256"]
                    assert res["post_cuda_rng_sha256"] == off_set["post_cuda_rng_sha256"]

                    n_s_drop = n_s_zero = 0
                    peak_disp = max((r["realized_max_disp"] for r in wrapper.step_records), default=0.0)
                    assert peak_disp <= LOCKED_ATOM_CAP_A + 1e-5
                    if plan["n_pairs_total"] == 0:
                        assert len(chg) == 0
                        assert res["coords_sha256"] == off_set["coords_sha256"]
                        assert res["step_trace_sha256"] == off_set["step_trace_sha256"]
                        assert res["confidence_tensor_shas"] == off_set["confidence_tensor_shas"]
                    else:
                        assert act == list(range(90, 160)) and set(chg).issubset(set(act))
                        for r in wrapper.step_records:
                            if not r["active"]:
                                assert r["x0_step_max_diff"] == 0.0
                                continue
                            for eb, ea, sdisp in zip(r["energy_before_per_sample"], r["energy_after_per_sample"], r["per_sample_max_disp"]):
                                if eb > 0.0:
                                    assert ea < eb and sdisp > 0.0
                                    n_s_drop += 1
                                else:
                                    assert ea == 0.0 and sdisp == 0.0
                                    n_s_zero += 1
                    wrap_meta.update({
                        "n_pairs": plan["n_pairs_total"],
                        "active_steps": len(act),
                        "changed_steps": len(chg),
                        "non_constrained_max_disp_A": wrapper.non_constrained_max_disp,
                        "peak_step_disp_A": round(peak_disp, 6),
                        "per_sample_strict_drop_and_zero_invar": [n_s_drop, n_s_zero],
                        "capped_sample_steps_num_den": [res["step_observer"].n_capped_sample_steps, res["step_observer"].n_active_sample_steps],
                        "cross_arm_rng_identical_vs_off": True,
                    })

                arm_c[s_tag] = res["x_cpu"]
                arm_sets[s_tag] = {
                    "seed": sd,
                    "coords_sha256": res["coords_sha256"],
                    "step_trace_sha256": res["step_trace_sha256"],
                    "diff_s": res["diff_s"],
                    "vram_diff": res["vram_diff"],
                    "vram_after_conf": res["vram_after_conf"],
                    "pre_cpu_rng_sha256": res["pre_cpu_rng_sha256"],
                    "pre_cuda_rng_sha256": res["pre_cuda_rng_sha256"],
                    "post_cpu_rng_sha256": res["post_cpu_rng_sha256"],
                    "post_cuda_rng_sha256": res["post_cuda_rng_sha256"],
                    "wrapper_audit": wrap_meta,
                    "confidence": res["confidence"],
                    "confidence_tensor_shas": res["confidence_tensor_shas"],
                    "geometry": geoms,
                    "blind_selection": sel,
                }

            arms_coords[arm_name] = arm_c
            arms_lock[arm_name] = {
                "execution_status": "EXECUTED",
                "input_2d_availability_status": "2D_OFF" if col_name == "OFF" else b2d["seq2d_arm_status"],
                "sets": arm_sets,
            }
            u_s, v_s = arm_sets["u"]["blind_selection"], arm_sets["v"]["blind_selection"]
            print(
                f"  [{tid} {arm_name:8s}] u: {u_s['feasible_status']}({u_s['feasible_top1_idx']}, {u_s['n_feasible_of_5']}/5) "
                f"| v: {v_s['feasible_status']}({v_s['feasible_top1_idx']}, {v_s['n_feasible_of_5']}/5)",
                flush=True,
            )

        arms_lock[f"{row_name}_Shuffled2D"] = {
            "execution_status": "NOT_EXECUTED_CONTROL_UNAVAILABLE",
            "input_2d_availability_status": b2d["shuffled2d_arm_status"],
            "sets": {"u": {"status": "NOT_EXECUTED_CONTROL_UNAVAILABLE"}, "v": {"status": "NOT_EXECUTED_CONTROL_UNAVAILABLE"}},
        }

    pt_payload = {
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
        "ccd_bonds_array": aa_m0.bonds.as_array().tolist(),
        "arms": arms_coords,
    }
    t_rec = {
        "opaque_target_id": tid,
        "target_idx_1based": t_idx,
        "n_tokens": int(len(tok_r)),
        "n_atoms": int(len(aa_m0)),
        "n_total_ccd_bonds": topo["n_total_ccd_bonds"],
        "n_rings_checked": len(topo["rings"]),
        "m1_search_status": m1_st,
        "seq2d_availability_status": b2d["seq2d_arm_status"],
        "shuffled2d_availability_status": b2d["shuffled2d_arm_status"],
        "n_c1_pairs": plan["n_pairs_total"],
        "model_entry_audit": entry_audit,
        "msa_row_sampling_policy": LOCKED_MSA_ROW_SAMPLING_POLICY,
        "msa_rows_per_cycle": tr0["msa_rows_per_cycle"],
        "msa_10cycle_tape_sha256": tr0["tape"].tape_sha256(),
        "m0_m1_post_subsample_prot_cols_identical": (tr0["tape"].post_subsample_prot_col_shas == tr1["tape"].post_subsample_prot_col_shas),
        "m0_trunk_s": tr0["trunk_s"],
        "m1_trunk_s": tr1["trunk_s"],
        "m0_vram_trunk": tr0["vram_trunk"],
        "m1_vram_trunk": tr1["vram_trunk"],
        "m1_vs_m0_trunk_zz_max_abs_diff": round(zz_diff, 6),
        "m1_vs_m0_trunk_ss_max_abs_diff": round(ss_diff, 6),
        "target_wall_s": round(time.perf_counter() - t_t0, 2),
        "arms": arms_lock,
    }
    stage_and_publish_target_atomically(out_dir / tid, tid, pt_payload, t_rec, expected_n_atoms=int(len(aa_m0)))
    return t_rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cpu_unit_test", "parity_pilot", "full_c5_1_blind"), required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")

    t_all0 = time.perf_counter()
    f4 = load_verified_mod(PINNED_FEAT_V4_PY, PINNED_FEAT_V4_SHA, "g2_f4")
    a2 = load_verified_mod(PINNED_ADAPTER_V2_PY, PINNED_ADAPTER_V2_SHA, "g2_a2")

    if args.mode == "cpu_unit_test":
        u_rep = run_cpu_unit_test()
        u_p = out_dir / "gate3_v2_cpu_unit_test_nobody.json"
        u_sha = f4.write_json_atomic_verified(u_p, u_rep)
        print(f"GATE3_V2_CPU_UNIT_OK sha256={u_sha}")
        return

    assert sha256_file(PINNED_MV_PATH) == PINNED_MV_SHA
    assert sha256_file(PINNED_RNA_PATH) == PINNED_RNA_SHA
    assert sha256_file(PINNED_PROT_INDEX) == PINNED_PROT_INDEX_SHA
    assert sha256_file(PINNED_6ARM_PATH) == PINNED_6ARM_SHA
    assert sha256_file(PINNED_SUPP_FULL_PATH) == PINNED_SUPP_FULL_SHA

    mv = json.loads(PINNED_MV_PATH.read_text(encoding="utf-8"))
    rna_idx = json.loads(PINNED_RNA_PATH.read_text(encoding="utf-8"))
    prot_idx = json.loads(PINNED_PROT_INDEX.read_text(encoding="utf-8"))
    six_idx = json.loads(PINNED_6ARM_PATH.read_text(encoding="utf-8"))
    supp_idx = json.loads(PINNED_SUPP_FULL_PATH.read_text(encoding="utf-8"))
    assert mv["contains_source_pdb_ids_or_dates"] is False

    rna_by_tid = {t["opaque_target_id"]: t for t in rna_idx["targets"]}
    six_by_tid = {t["opaque_target_id"]: t for t in six_idx["targets"]}
    supp_by_tid = {t["opaque_target_id"]: t for t in supp_idx["targets"]}

    device = torch.device("cuda:0")
    v2, cfg = build_raw_protenix_v2_host(device)
    print(f"[Gate3 v2 {args.mode}] Raw protenix-v2.pt sha={PINNED_BASE_CKPT_SHA[:12]} GPU={torch.cuda.get_device_name(0)}", flush=True)

    if args.mode == "parity_pilot":
        mtgt = [t for t in mv["targets"] if t["opaque_target_id"] == "T09"][0]
        tid = "T09"
        rrec, srec, supp_rec = rna_by_tid[tid], six_by_tid[tid], supp_by_tid[tid]
        plan = srec["c1_restraint_plan"]
        puid = prot_idx["opaque_target_to_puid"][tid]
        prec = prot_idx["unique_proteins"][puid]
        pp = PINNED_PROT_DIR / prec["files"]["pairing.a3m"]["relpath"]
        pu = PINNED_PROT_DIR / prec["files"]["non_pairing.a3m"]["relpath"]
        ra = PINNED_RNA_DIR / rrec["clean_a3m_relpath"]

        f_m0, aa_m0, tok_r = build_blind_features(tid, mtgt["entities"], pp, pu, ra, use_rna_msa=False, base_feat_m0=None)
        f_m1, _, _ = build_blind_features(tid, mtgt["entities"], pp, pu, ra, use_rna_msa=True, base_feat_m0=f_m0)
        me0, me1, entry_audit = verify_and_prepare_model_entry(tid, f_m0, f_m1, aa_m0, supp_rec, plan)
        topo = build_ccd_topology_descriptor(aa_m0, f_m0)

        tr0 = run_trunk_deterministic(v2, cfg, me0, ~tok_r, device, replay_tape=None)
        tr1 = run_trunk_deterministic(v2, cfg, me1, ~tok_r, device, replay_tape=tr0["tape"])
        zz_diff = float((tr1["zz"] - tr0["zz"]).abs().max().item())
        ss_diff = float((tr1["ss"] - tr0["ss"]).abs().max().item())
        assert zz_diff > 1e-4 and ss_diff > 1e-4

        sd = seed_for(9, "u")
        res_raw = run_diffusion_and_confidence(v2, cfg, tr0, v2.diffusion_module, seed=sd, device=device, run_confidence=True)
        w_mu0 = f4.DirectX0GuidedDenoiseWrapperV3(a2, v2.diffusion_module, plan, mu=0.0)
        res_mu0 = run_diffusion_and_confidence(v2, cfg, tr0, w_mu0, seed=sd, device=device, inner_wrapper=w_mu0, run_confidence=True)
        w_mu1 = f4.DirectX0GuidedDenoiseWrapperV3(a2, v2.diffusion_module, plan, mu=LOCKED_MU_2D)
        res_mu1 = run_diffusion_and_confidence(v2, cfg, tr0, w_mu1, seed=sd, device=device, inner_wrapper=w_mu1, run_confidence=True)

        # FULL 200/200 stepwise trajectory parity check (§240.2!)
        t_raw = res_raw["step_observer"].trace
        t_mu0 = res_mu0["step_observer"].trace
        assert len(t_raw) == 200 and len(t_mu0) == 200
        first_diff_step = None
        n_exact_steps = 0
        for sr, sm in zip(t_raw, t_mu0):
            if sr == sm:
                n_exact_steps += 1
            elif first_diff_step is None:
                first_diff_step = sr["step"]
        assert n_exact_steps == 200 and first_diff_step is None
        assert res_raw["step_trace_sha256"] == res_mu0["step_trace_sha256"]
        assert res_raw["coords_sha256"] == res_mu0["coords_sha256"]
        assert float((res_raw["x_cpu"] - res_mu0["x_cpu"]).abs().max().item()) == 0.0
        assert res_raw["confidence_tensor_shas"] == res_mu0["confidence_tensor_shas"]
        assert res_raw["confidence"] == res_mu0["confidence"]
        assert res_raw["pre_cpu_rng_sha256"] == res_mu0["pre_cpu_rng_sha256"] == res_mu1["pre_cpu_rng_sha256"]
        assert res_raw["pre_cuda_rng_sha256"] == res_mu0["pre_cuda_rng_sha256"] == res_mu1["pre_cuda_rng_sha256"]
        assert res_raw["post_cpu_rng_sha256"] == res_mu0["post_cpu_rng_sha256"] == res_mu1["post_cpu_rng_sha256"]
        assert res_raw["post_cuda_rng_sha256"] == res_mu0["post_cuda_rng_sha256"] == res_mu1["post_cuda_rng_sha256"]

        # Non-zero mu=0.1 stepwise & cumulative checks
        active_steps = [r["step"] for r in w_mu1.step_records if r["active"]]
        changed_steps = [r["step"] for r in w_mu1.step_records if r["x0_step_max_diff"] > 0.0]
        assert active_steps == list(range(90, 160)) and changed_steps == list(range(90, 160))
        assert w_mu1.non_constrained_max_disp == 0.0
        n_s_drop = n_s_zero = 0
        for r in w_mu1.step_records:
            if not r["active"]:
                assert r["x0_step_max_diff"] == 0.0
                continue
            for eb, ea, sdisp in zip(r["energy_before_per_sample"], r["energy_after_per_sample"], r["per_sample_max_disp"]):
                if eb > 0.0:
                    assert ea < eb and sdisp > 0.0
                    n_s_drop += 1
                else:
                    assert ea == 0.0 and sdisp == 0.0
                    n_s_zero += 1
        peak_step_disp = max(r["realized_max_disp"] for r in w_mu1.step_records)
        assert peak_step_disp <= LOCKED_ATOM_CAP_A + 1e-5

        # Exact coordinate-component max abs diff AND Euclidean atom max norm diff
        diff_vec = res_raw["x_cpu"] - res_mu1["x_cpu"]
        max_comp_diff = float(diff_vec.abs().max().item())
        max_euclid_diff = float(torch.linalg.norm(diff_vec, dim=-1).max().item())

        geom_raw = [audit_blind_geometry_strict_v2(res_raw["x_cpu"][s].numpy(), topo) for s in range(5)]
        geom_mu1 = [audit_blind_geometry_strict_v2(res_mu1["x_cpu"][s].numpy(), topo) for s in range(5)]

        pilot_rep = {
            "schema": "phase5_card5_gate3_h800_parity_pilot_v2",
            "evaluation_state": "NOT_YET_EXECUTED",
            "gpu_name": torch.cuda.get_device_name(0),
            "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
            "opaque_target_id": tid,
            "n_tokens": int(len(tok_r)),
            "n_atoms": int(len(aa_m0)),
            "n_total_ccd_bonds": topo["n_total_ccd_bonds"],
            "n_rings_checked": len(topo["rings"]),
            "n_c1_pairs": plan["n_pairs_total"],
            "model_entry_audit": entry_audit,
            "derived_trunk_feature_keys": tr0["derived_feature_keys"],
            "msa_row_sampling_policy": LOCKED_MSA_ROW_SAMPLING_POLICY,
            "msa_rows_per_cycle": tr0["msa_rows_per_cycle"],
            "msa_10cycle_tape_sha256": tr0["tape"].tape_sha256(),
            "m0_m1_msa_10cycle_indices_identical": (tr0["tape"].recorded_indices == tr1["tape"].recorded_indices),
            "m0_m1_post_subsample_prot_cols_identical": (tr0["tape"].post_subsample_prot_col_shas == tr1["tape"].post_subsample_prot_col_shas),
            "m0_trunk_s": tr0["trunk_s"],
            "m1_trunk_s": tr1["trunk_s"],
            "m0_vram_trunk": tr0["vram_trunk"],
            "m1_vs_m0_trunk_zz_max_abs_diff": round(zz_diff, 6),
            "m1_vs_m0_trunk_ss_max_abs_diff": round(ss_diff, 6),
            "seed_u": sd,
            "off_vs_mu0_200step_exact_parity": n_exact_steps,
            "off_vs_mu0_first_diff_step": first_diff_step,
            "off_vs_mu0_step_trace_sha256": res_raw["step_trace_sha256"],
            "off_vs_mu0_coords_sha256": res_raw["coords_sha256"],
            "off_vs_mu0_max_abs_diff": 0.0,
            "off_vs_mu0_confidence_tensor_shas": res_raw["confidence_tensor_shas"],
            "off_vs_mu0_confidence_tensors_bit_identical": (res_raw["confidence_tensor_shas"] == res_mu0["confidence_tensor_shas"]),
            "off_vs_mu0_and_mu01_rng_bit_identical": True,
            "mu01_coords_sha256": res_mu1["coords_sha256"],
            "mu01_step_trace_sha256": res_mu1["step_trace_sha256"],
            "off_vs_mu01_max_coord_component_diff_A": round(max_comp_diff, 6),
            "off_vs_mu01_max_atom_euclid_diff_A": round(max_euclid_diff, 6),
            "mu01_active_steps": len(active_steps),
            "mu01_changed_steps": len(changed_steps),
            "mu01_per_sample_strict_drop_and_zero_invar": [n_s_drop, n_s_zero],
            "mu01_non_constrained_max_disp_A": w_mu1.non_constrained_max_disp,
            "mu01_peak_step_realized_disp_A": round(peak_step_disp, 6),
            "mu01_capped_sample_steps_num_den": [res_mu1["step_observer"].n_capped_sample_steps, res_mu1["step_observer"].n_active_sample_steps],
            "diff_wall_s": {"raw_off": res_raw["diff_s"], "wrap_mu0": res_mu0["diff_s"], "wrap_mu01": res_mu1["diff_s"]},
            "vram_after_conf": {"raw_off": res_raw["vram_after_conf"], "wrap_mu0": res_mu0["vram_after_conf"], "wrap_mu01": res_mu1["vram_after_conf"]},
            "pilot_blind_top1_raw_off": select_blind_top1_strict_v2(res_raw["confidence"], geom_raw),
            "pilot_blind_top1_seq2d_mu01": select_blind_top1_strict_v2(res_mu1["confidence"], geom_mu1),
            "pilot_blind_geom_raw_off": geom_raw,
            "pilot_blind_geom_seq2d_mu01": geom_mu1,
            "total_wall_s": round(time.perf_counter() - t_all0, 3),
            "H800_PARITY_PILOT_V2_PASS": True,
        }
        p_out = out_dir / "gate3_h800_parity_pilot_T09_v2_nobody.json"
        sha_out = f4.write_json_atomic_verified(p_out, pilot_rep)
        print(
            f"GATE3_H800_PARITY_PILOT_V2_OK sha={sha_out} steps_parity={n_exact_steps}/200 "
            f"conf_tensors_eq=True euclid_diff={max_euclid_diff:.4f}A drop={n_s_drop} cap={pilot_rep['mu01_capped_sample_steps_num_den']} wall={pilot_rep['total_wall_s']}s",
            flush=True,
        )
        return

    # MODE 3: FULL 12-TARGET BLIND C5-1 (480 EXECUTED + 240 UNAVAIL; STRICTLY x_raw ONLY!)
    master_lock: Dict[str, Any] = {
        "schema": "phase5_card5_gate3_c5_1_blind_lock_v2",
        "evaluation_state": "NOT_YET_EXECUTED",
        "contains_source_pdb_ids_or_dates": False,
        "localrel_included_in_3b": False,
        "gpu_name": torch.cuda.get_device_name(0),
        "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
        "locked_mu_2d": LOCKED_MU_2D,
        "msa_row_sampling_policy": LOCKED_MSA_ROW_SAMPLING_POLICY,
        "planned_total_slots": 720,
        "executed_slots": 0,
        "unavailable_control_slots": 0,
        "targets": {},
    }

    for t_idx, mtgt in enumerate(mv["targets"], start=1):
        tid = mtgt["opaque_target_id"]
        t_rec = run_single_target_full_c5_1(
            t_idx=t_idx, mtgt=mtgt, rrec=rna_by_tid[tid], srec=six_by_tid[tid],
            supp_rec=supp_by_tid[tid], prot_idx=prot_idx, v2=v2, cfg=cfg,
            f4=f4, a2=a2, device=device, out_dir=out_dir,
        )
        master_lock["targets"][tid] = t_rec
        master_lock["executed_slots"] += 40
        master_lock["unavailable_control_slots"] += 20
        gc.collect()
        torch.cuda.empty_cache()

    assert master_lock["executed_slots"] == 480 and master_lock["unavailable_control_slots"] == 240
    master_lock["total_wall_s"] = round(time.perf_counter() - t_all0, 2)
    m_p = out_dir / "gate3_c5_1_blind_lock_v2_nobody.json"
    m_sha = f4.write_json_atomic_verified(m_p, master_lock)
    print(
        f"\nGATE3_FULL_C5_1_BLIND_LOCK_V2_OK sha={m_sha} executed={master_lock['executed_slots']} "
        f"unavail={master_lock['unavailable_control_slots']} wall={master_lock['total_wall_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
