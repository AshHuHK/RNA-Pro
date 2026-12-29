#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 3 v3 — Hardened H800 80GB Blind Protenix-v2 Engine (Full Closure of Codex #1 §242).

Supersedes v2 (4243845a, retained untouched; existing H800 T09 parity pilot 4807fd67 retained untouched) with
ZERO change to model weights, inference hyperparameters, guidance formula, or sampling semantics, adding ONLY
read-only audit, independent topology verification, cumulative/clipping accounting, blind-lock cross-checks,
and strict RFC 8259 JSON / Errata v1.2 L33-39 status closure for all 5 findings in Codex #1 §242.2:

1. Independent CCD topology completeness verifier (`build_ccd_topology_descriptor_v3`):
   - Explicitly checks every protein & RNA residue against canonical heavy-atom & intra-residue bond templates
     plus exact Protenix terminal exceptions (`OXT` + `C-OXT` at protein C-term; `OP3` + `OP3-P` at RNA 5'-term);
   - Independently checks every consecutive chain backbone bond (`C-N` for protein, `O3'-P` for RNA) & endpoints;
   - Rejects duplicate atom names, missing atoms, missing intra-/cross-residue edges, non-contiguous residue IDs,
     or unknown residues (`topology_complete=False` -> `geom_complete=False, feasible=False`);
   - Locks deterministic `topology_sha256` once per target upstream.
2. Pre-Lock L99 cumulative path length & exact pre-cap clipping vs near-cap separation:
   - Pure read-only `_BaseX0CaptureProbe` captures unmodified `x0_raw` inside `DirectX0GuidedDenoiseWrapperV3`
     (zero mutation, zero RNG consumption) so `StepwiseTraceObserver` accumulates exact FP64 per-(sample, atom)
     realized guidance path length `sum_t ||x0_guided - x0_raw||_2` with explicit aggregation definitions;
   - Separates true pre-cap clipping (`||-mu * grad||_2 > 0.5 A`) from near-cap realized (`>= 0.5 - 1e-5 A`),
     recording exact `(num, den)` for both atom-step events and sample-step events;
   - Validates all 3 per-step vectors (`len == 5`, finite, non-negative) BEFORE `zip` and enforces
     `n_strict_drop + n_zero_plateau == active_steps * 5` (350 on non-empty plans), preserving true zero plateaus.
3. Full blind-lock cross-verification & atomic whole-target commit marker (`COMMIT_{tid}.json`):
   - `verify_blind_target_pair_consistency` reloads staged/published `.pt` + strict JSON and checks `tid`,
     `n_atoms`, full arm/set completeness, `float32` dtype, `(5, N, 3)` shape, finiteness, all 8 group raw-byte
     SHAs, all 40 per-sample slot-order SHAs, and exact re-computed confidence/geometry/selection consistency;
   - Publishes `COMMIT_{tid}.json` ONLY after `.pt` & `.json` are both linked and verified; master ledger
     assembler admits targets ONLY via valid `COMMIT_{tid}.json` + full pair re-verification.
4. Read-only audit completeness:
   - Snapshots `model_entry_cpu` keys BEFORE `to_device` on a shallow copy (never mutates caller dict) and
     records `derived_trunk_feature_keys` for BOTH `M0` & `M1`;
   - Records and checks `observed_cutoffs == [16384]*10` and post-subsample protein-column SHAs for `msa`,
     `deletion_value`, AND `has_deletion` across all 10 cycles;
   - Reuses exact 3-input SHA checks in `parity_pilot`; exports independent 200-step RNG-only projection digest
     `step_rng_trace_sha256` checked equal across M0/M1 and OFF/Seq2D; checks `M1 == M0` final coords & traces
     on `RAW_ZERO_HITS` targets.
5. Strict RFC 8259 JSON (`allow_nan=False`), unified `null` missingness, and exact Errata v1.2 L33-39 status
   mapping (`UNEXECUTED_OR_EVAL_FAILED`, `PARTIAL_CANDIDATES_MISSING`, `NO_SOLUTION_ALL_5_INFEASIBLE`,
   `UNRANKABLE_NO_FINITE_RANKING_SCORE`, `SELECTED_PENDING_REF_EVAL`), preserving `raw_unconstrained_top1_idx`
   whenever all 5 raw ranking scores are finite even if geometry is incomplete.

Strictly `x_raw` ONLY in Gate 3B (`localrel_included_in_3b = False`), nobody (65534:65534), Python `-I -B`,
network hard-blocked, zero `work_codex1` imports, zero PDB IDs/dates.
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
from datetime import datetime, timezone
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
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nobody")
os.environ["PROTENIX_ROOT_DIR"] = (
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root"
)


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE3_H800_BLIND_V3")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE3_H800_BLIND_V3")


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
LOCKED_EXPECTED_MSA_CUTOFF = 16384
LOCKED_MSA_ROW_SAMPLING_POLICY = "CONTROLLED_FULL_ROW_WHEN_S_LE_16384_DETERMINISTIC_PERM_OTHERWISE"
CUM_DISP_AGGREGATION_SPEC = (
    "FP64 sum over active guidance steps of realized per-step Euclidean norm ||x0_guided - x0_raw||_2 "
    "per (sample, atom); summarized per sample as max-over-atoms, mean-over-constrained-atoms, and "
    "sum-over-atoms, plus cohort-level max/mean/sum across the 5 samples."
)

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

# Complete 5- & 6-membered canonical protein (incl. PRO!) & RNA ring definitions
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

# Canonical internal residue heavy-atom & covalent-bond templates (20 standard AAs + 4 standard RNAs).
# Terminal exceptions handled explicitly in `build_ccd_topology_descriptor_v3`:
#   - Protein C-terminus (`r == max_r`): + atom `OXT`, + intra bond `("C", "OXT")`
#   - RNA 5'-terminus (`r == 1`):        + atom `OP3`, + intra bond `("OP3", "P")`
CANONICAL_PROT_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "ALA": {"atoms": frozenset(["C", "CA", "CB", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N")])},
    "CYS": {"atoms": frozenset(["C", "CA", "CB", "N", "O", "SG"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "SG")])},
    "ASP": {"atoms": frozenset(["C", "CA", "CB", "CG", "N", "O", "OD1", "OD2"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CG", "OD1"), ("CG", "OD2")])},
    "GLU": {"atoms": frozenset(["C", "CA", "CB", "CD", "CG", "N", "O", "OE1", "OE2"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD", "CG"), ("CD", "OE1"), ("CD", "OE2")])},
    "PHE": {"atoms": frozenset(["C", "CA", "CB", "CD1", "CD2", "CE1", "CE2", "CG", "CZ", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD1", "CE1"), ("CD1", "CG"), ("CD2", "CE2"), ("CD2", "CG"), ("CE1", "CZ"), ("CE2", "CZ")])},
    "GLY": {"atoms": frozenset(["C", "CA", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "N")])},
    "HIS": {"atoms": frozenset(["C", "CA", "CB", "CD2", "CE1", "CG", "N", "ND1", "NE2", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD2", "CG"), ("CD2", "NE2"), ("CE1", "ND1"), ("CE1", "NE2"), ("CG", "ND1")])},
    "ILE": {"atoms": frozenset(["C", "CA", "CB", "CD1", "CG1", "CG2", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG1"), ("CB", "CG2"), ("CD1", "CG1")])},
    "LYS": {"atoms": frozenset(["C", "CA", "CB", "CD", "CE", "CG", "N", "NZ", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD", "CE"), ("CD", "CG"), ("CE", "NZ")])},
    "LEU": {"atoms": frozenset(["C", "CA", "CB", "CD1", "CD2", "CG", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD1", "CG"), ("CD2", "CG")])},
    "MET": {"atoms": frozenset(["C", "CA", "CB", "CE", "CG", "N", "O", "SD"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CE", "SD"), ("CG", "SD")])},
    "ASN": {"atoms": frozenset(["C", "CA", "CB", "CG", "N", "ND2", "O", "OD1"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CG", "ND2"), ("CG", "OD1")])},
    "PRO": {"atoms": frozenset(["C", "CA", "CB", "CD", "CG", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD", "CG"), ("CD", "N")])},
    "GLN": {"atoms": frozenset(["C", "CA", "CB", "CD", "CG", "N", "NE2", "O", "OE1"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD", "CG"), ("CD", "NE2"), ("CD", "OE1")])},
    "ARG": {"atoms": frozenset(["C", "CA", "CB", "CD", "CG", "CZ", "N", "NE", "NH1", "NH2", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD", "CG"), ("CD", "NE"), ("CZ", "NE"), ("CZ", "NH1"), ("CZ", "NH2")])},
    "SER": {"atoms": frozenset(["C", "CA", "CB", "N", "O", "OG"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "OG")])},
    "THR": {"atoms": frozenset(["C", "CA", "CB", "CG2", "N", "O", "OG1"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG2"), ("CB", "OG1")])},
    "VAL": {"atoms": frozenset(["C", "CA", "CB", "CG1", "CG2", "N", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG1"), ("CB", "CG2")])},
    "TRP": {"atoms": frozenset(["C", "CA", "CB", "CD1", "CD2", "CE2", "CE3", "CG", "CH2", "CZ2", "CZ3", "N", "NE1", "O"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD1", "CG"), ("CD1", "NE1"), ("CD2", "CE2"), ("CD2", "CE3"), ("CD2", "CG"), ("CE2", "CZ2"), ("CE2", "NE1"), ("CE3", "CZ3"), ("CH2", "CZ2"), ("CH2", "CZ3")])},
    "TYR": {"atoms": frozenset(["C", "CA", "CB", "CD1", "CD2", "CE1", "CE2", "CG", "CZ", "N", "O", "OH"]), "bonds": frozenset([("C", "CA"), ("C", "O"), ("CA", "CB"), ("CA", "N"), ("CB", "CG"), ("CD1", "CE1"), ("CD1", "CG"), ("CD2", "CE2"), ("CD2", "CG"), ("CE1", "CZ"), ("CE2", "CZ"), ("CZ", "OH")])},
}

CANONICAL_RNA_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "A": {"atoms": frozenset(["C1'", "C2", "C2'", "C3'", "C4", "C4'", "C5", "C5'", "C6", "C8", "N1", "N3", "N6", "N7", "N9", "O2'", "O3'", "O4'", "O5'", "OP1", "OP2", "P"]), "bonds": frozenset([("C1'", "C2'"), ("C1'", "N9"), ("C1'", "O4'"), ("C2", "N1"), ("C2", "N3"), ("C2'", "C3'"), ("C2'", "O2'"), ("C3'", "C4'"), ("C3'", "O3'"), ("C4", "C5"), ("C4", "N3"), ("C4", "N9"), ("C4'", "C5'"), ("C4'", "O4'"), ("C5", "C6"), ("C5", "N7"), ("C5'", "O5'"), ("C6", "N1"), ("C6", "N6"), ("C8", "N7"), ("C8", "N9"), ("O5'", "P"), ("OP1", "P"), ("OP2", "P")])},
    "C": {"atoms": frozenset(["C1'", "C2", "C2'", "C3'", "C4", "C4'", "C5", "C5'", "C6", "N1", "N3", "N4", "O2", "O2'", "O3'", "O4'", "O5'", "OP1", "OP2", "P"]), "bonds": frozenset([("C1'", "C2'"), ("C1'", "N1"), ("C1'", "O4'"), ("C2", "N1"), ("C2", "N3"), ("C2", "O2"), ("C2'", "C3'"), ("C2'", "O2'"), ("C3'", "C4'"), ("C3'", "O3'"), ("C4", "C5"), ("C4", "N3"), ("C4", "N4"), ("C4'", "C5'"), ("C4'", "O4'"), ("C5", "C6"), ("C5'", "O5'"), ("C6", "N1"), ("O5'", "P"), ("OP1", "P"), ("OP2", "P")])},
    "G": {"atoms": frozenset(["C1'", "C2", "C2'", "C3'", "C4", "C4'", "C5", "C5'", "C6", "C8", "N1", "N2", "N3", "N7", "N9", "O2'", "O3'", "O4'", "O5'", "O6", "OP1", "OP2", "P"]), "bonds": frozenset([("C1'", "C2'"), ("C1'", "N9"), ("C1'", "O4'"), ("C2", "N1"), ("C2", "N2"), ("C2", "N3"), ("C2'", "C3'"), ("C2'", "O2'"), ("C3'", "C4'"), ("C3'", "O3'"), ("C4", "C5"), ("C4", "N3"), ("C4", "N9"), ("C4'", "C5'"), ("C4'", "O4'"), ("C5", "C6"), ("C5", "N7"), ("C5'", "O5'"), ("C6", "N1"), ("C6", "O6"), ("C8", "N7"), ("C8", "N9"), ("O5'", "P"), ("OP1", "P"), ("OP2", "P")])},
    "U": {"atoms": frozenset(["C1'", "C2", "C2'", "C3'", "C4", "C4'", "C5", "C5'", "C6", "N1", "N3", "O2", "O2'", "O3'", "O4", "O4'", "O5'", "OP1", "OP2", "P"]), "bonds": frozenset([("C1'", "C2'"), ("C1'", "N1"), ("C1'", "O4'"), ("C2", "N1"), ("C2", "N3"), ("C2", "O2"), ("C2'", "C3'"), ("C2'", "O2'"), ("C3'", "C4'"), ("C3'", "O3'"), ("C4", "C5"), ("C4", "N3"), ("C4", "O4"), ("C4'", "C5'"), ("C4'", "O4'"), ("C5", "C6"), ("C5'", "O5'"), ("C6", "N1"), ("O5'", "P"), ("OP1", "P"), ("OP2", "P")])},
}


# =============================================================================
# STRICT RFC 8259 JSON & NUMERIC HELPERS (§242.2 #5)
# =============================================================================
def _reject_nonstandard_json_constant(token: str) -> Any:
    raise ValueError(f"ERR_NONSTANDARD_JSON_CONSTANT_{token}")


def json_dumps_strict(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def json_loads_strict(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_nonstandard_json_constant)


def write_json_strict_atomic(dst: Path, obj: Any) -> str:
    payload = json_dumps_strict(obj).encode("utf-8")
    # Round-trip parse verification guarantees zero NaN/Infinity in persisted JSON
    json_loads_strict(payload.decode("utf-8"))
    sha = hashlib.sha256(payload).hexdigest()
    stage = Path(tempfile.mkdtemp(prefix=".tmp_json_", dir=str(dst.parent)))
    try:
        tmp = stage / dst.name
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(str(tmp), str(dst))
        assert sha256_file(dst) == sha
        return sha
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def safe_finite_float_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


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


def resolve_and_verify_target_msa_paths(
    tid: str,
    rrec: Dict[str, Any],
    prot_idx: Dict[str, Any],
) -> Tuple[Path, Path, Path]:
    """Single shared 3-input SHA verification helper used by BOTH parity_pilot and full_c5_1_blind (§242.2 #4)."""
    puid = prot_idx["opaque_target_to_puid"][tid]
    prec = prot_idx["unique_proteins"][puid]
    pp = PINNED_PROT_DIR / prec["files"]["pairing.a3m"]["relpath"]
    pu = PINNED_PROT_DIR / prec["files"]["non_pairing.a3m"]["relpath"]
    ra = PINNED_RNA_DIR / rrec["clean_a3m_relpath"]
    assert sha256_file(pp) == prec["files"]["pairing.a3m"]["sha256"], f"[{tid}] pairing.a3m SHA mismatch!"
    assert sha256_file(pu) == prec["files"]["non_pairing.a3m"]["sha256"], f"[{tid}] non_pairing.a3m SHA mismatch!"
    assert sha256_file(ra) == rrec["nhmmer_accounting"]["clean_a3m_sha256"], f"[{tid}] clean_a3m SHA mismatch!"
    return pp, pu, ra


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


def snapshot_derived_feature_keys(
    input_dict: Dict[str, Any],
    transform_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[str]]:
    """Snapshot caller key set BEFORE calling in-place feature enrichment on a shallow copy (§242.2 #4)."""
    keys_before = frozenset(input_dict.keys())
    work_copy = {k: v for k, v in input_dict.items()}
    out = transform_fn(work_copy)
    derived = sorted(set(out.keys()) - keys_before)
    return out, derived


class ControlledFullRowMSATape:
    """Controlled 10-cycle MSA row-sampling tape (§240.2 + §242.2 #4):
    Records & asserts observed cutoffs == 16384 and post-subsample protein-column raw-byte SHAs for
    `msa`, `deletion_value`, AND `has_deletion` on ALL 10 cycles!"""

    def __init__(self, n_msa_rows: int, tok_is_prot: torch.Tensor, seed: int = LOCKED_TRUNK_SEED) -> None:
        self.n_msa_rows = int(n_msa_rows)
        self.tok_is_prot = tok_is_prot.clone()
        self.seed = int(seed)
        self.recorded_indices: List[List[int]] = []
        self.observed_cutoffs: List[int] = []
        self.post_subsample_prot_msa_shas: List[str] = []
        self.post_subsample_prot_del_val_shas: List[str] = []
        self.post_subsample_prot_has_del_shas: List[str] = []

    @contextlib.contextmanager
    def intercept(self, cyc: int, *, replay_from: Optional["ControlledFullRowMSATape"] = None):
        orig_fn = ptx_pairformer.sample_msa_feature_dict_random_without_replacement

        def _wrapped(
            feat_dict: Dict[str, torch.Tensor],
            dim_dict: Dict[str, int],
            cutoff: int = LOCKED_EXPECTED_MSA_CUTOFF,
            lower_bound: int = 1,
            strategy: str = "random",
        ) -> Dict[str, torch.Tensor]:
            msa_len = int(feat_dict["msa"].size(dim_dict["msa"]))
            self.observed_cutoffs.append(int(cutoff))
            assert int(cutoff) == LOCKED_EXPECTED_MSA_CUTOFF, f"Unexpected MSA cutoff {cutoff} != {LOCKED_EXPECTED_MSA_CUTOFF}"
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
            self.post_subsample_prot_msa_shas.append(sha256_tensor(out["msa"][:, prot_mask]))
            self.post_subsample_prot_del_val_shas.append(sha256_tensor(out["deletion_value"][:, prot_mask]))
            self.post_subsample_prot_has_del_shas.append(sha256_tensor(out["has_deletion"][:, prot_mask]))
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

    f, derived_keys = snapshot_derived_feature_keys(
        model_entry_cpu,
        lambda d: update_input_feature_dict(v2.relative_position_encoding.generate_relp(to_device(d, device))),
    )
    assert {"relp", "d_lm", "v_lm", "pad_info"}.issubset(set(derived_keys)), f"Unexpected derived keys: {derived_keys}"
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
    assert len(tape.recorded_indices) == 10 and tape.observed_cutoffs == [LOCKED_EXPECTED_MSA_CUTOFF] * 10
    assert (
        len(tape.post_subsample_prot_msa_shas) == 10
        and len(tape.post_subsample_prot_del_val_shas) == 10
        and len(tape.post_subsample_prot_has_del_shas) == 10
    )
    if replay_tape is not None:
        assert tape.recorded_indices == replay_tape.recorded_indices, "10-cycle MSA indices diverged!"
        assert tape.post_subsample_prot_msa_shas == replay_tape.post_subsample_prot_msa_shas, "Post-subsample protein MSA cols diverged!"
        assert tape.post_subsample_prot_del_val_shas == replay_tape.post_subsample_prot_del_val_shas, "Post-subsample protein deletion_value cols diverged!"
        assert tape.post_subsample_prot_has_del_shas == replay_tape.post_subsample_prot_has_del_shas, "Post-subsample protein has_deletion cols diverged!"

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
        "msa_observed_cutoffs": list(tape.observed_cutoffs),
        "msa_rows_per_cycle": [len(ix) for ix in tape.recorded_indices],
        "ss_sha256": sha256_tensor(ss), "zz_sha256": sha256_tensor(zz),
    }


# =============================================================================
# PURE READ-ONLY STEPWISE OBSERVER + PRE-LOCK L99 CUMULATIVE & PRE-CAP CLIPPING
# =============================================================================
class BaseX0CaptureProbe:
    """Zero-mutation, zero-RNG read-only pass-through capturing base denoiser `x0_raw` inside
    `DirectX0GuidedDenoiseWrapperV3` so cumulative path length & true pre-cap clipping are measured
    exact-to-bit without touching frozen `f4`/`a2` or altering any trajectory bit (§242.2 #2)."""

    def __init__(self, base_net: Callable[..., torch.Tensor]) -> None:
        self._base = base_net
        self.last_x0_raw: Optional[torch.Tensor] = None

    def __call__(self, **kwargs: Any) -> torch.Tensor:
        out = self._base(**kwargs)
        self.last_x0_raw = out
        return out


class StepwiseTraceObserver:
    """Pure read-only 200-step observer (§240.2 + §242.2 #2, #4):
    - Captures per-step (x_noisy_sha, t_hat_sha, x0_out_sha, cpu_rng_sha, cuda_rng_sha);
    - Exposes BOTH full `trace_sha256()` AND RNG-only projection `rng_only_trace_sha256()`;
    - Accumulates exact FP64 per-(sample, atom) realized guidance path length `cum_atom_disp_sum`;
    - Strictly separates true pre-cap clipping (`||-mu*grad||_2 > atom_cap`) from near-cap realized
      (`||dx_realized||_2 >= atom_cap - 1e-5`), recording exact `(num, den)` for both atom-steps and sample-steps."""

    def __init__(
        self,
        inner_callable: Callable[..., torch.Tensor],
        device: torch.device,
        *,
        inner_wrapper: Any = None,
        base_probe: Optional[BaseX0CaptureProbe] = None,
        adapter_v2_mod: Any = None,
        restraint_plan: Optional[Dict[str, Any]] = None,
        mu: float = LOCKED_MU_2D,
        atom_cap: float = LOCKED_ATOM_CAP_A,
    ) -> None:
        self._inner = inner_callable
        self._device = device
        self._wrapper = inner_wrapper
        self._base_probe = base_probe
        self._a2 = adapter_v2_mod
        self._plan = restraint_plan
        self._mu = float(mu)
        self._atom_cap = float(atom_cap)
        self.trace: List[Dict[str, Any]] = []

        self.cum_atom_disp_sum: Optional[torch.Tensor] = None  # [S, N_atom] FP64 on CPU
        self.n_active_steps_observed: int = 0
        self.n_active_sample_steps: int = 0
        self.n_active_constrained_atom_steps: int = 0
        self.pre_cap_clipped_sample_steps: int = 0
        self.pre_cap_clipped_atom_events: int = 0
        self.pre_cap_max_proposed_disp_A: float = 0.0
        self.near_cap_realized_sample_steps: int = 0
        self.near_cap_realized_atom_events: int = 0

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

        if self._wrapper is not None and self._base_probe is not None and self._plan is not None and self._a2 is not None:
            rec = self._wrapper.step_records[-1]
            if rec["active"] and len(self._plan["pair_i"]) > 0 and self._mu > 0.0:
                x0_raw = self._base_probe.last_x0_raw
                assert x0_raw is not None, "ERR_BASE_PROBE_MISSING_X0_RAW"
                assert x0_raw.shape == x0_out.shape and x0_raw.ndim >= 2 and x0_raw.shape[-1] == 3
                n_atoms = int(x0_raw.shape[-2])
                x_raw_f64 = x0_raw.detach().reshape(-1, n_atoms, 3).to(dtype=torch.float64)
                x_out_f64 = x0_out.detach().reshape(-1, n_atoms, 3).to(dtype=torch.float64)
                B = int(x_raw_f64.shape[0])

                # 1. Realized per-(sample, atom) Euclidean path increment in FP64
                dx_real = x_out_f64 - x_raw_f64
                step_mag = torch.linalg.norm(dx_real, dim=-1).cpu()  # [B, N_atom] FP64
                if self.cum_atom_disp_sum is None:
                    self.cum_atom_disp_sum = torch.zeros((B, n_atoms), dtype=torch.float64)
                self.cum_atom_disp_sum += step_mag

                con_atoms = list(self._plan["constrained_atoms_sorted"])
                con_idx_cpu = torch.tensor(con_atoms, dtype=torch.long)
                con_mag = step_mag[:, con_idx_cpu]  # [B, 2M]

                # 2. True pre-cap clipping from exact unmodified Cauchy gradient on x0_raw (read-only, zero RNG!)
                pi_t = torch.tensor(self._plan["pair_i"], dtype=torch.long, device=x_raw_f64.device)
                pj_t = torch.tensor(self._plan["pair_j"], dtype=torch.long, device=x_raw_f64.device)
                pw_t = torch.tensor(self._plan["weights"], dtype=torch.float64, device=x_raw_f64.device)
                _, grad_f64 = self._a2.rna2d_frozen_energy_and_grad_f64(x_raw_f64, pi_t, pj_t, pw_t)
                raw_norms = torch.linalg.norm(-self._mu * grad_f64, dim=-1).cpu()  # [B, N_atom]
                con_raw = raw_norms[:, con_idx_cpu]  # [B, 2M]
                max_prop = float(con_raw.max().item())
                if max_prop > self.pre_cap_max_proposed_disp_A:
                    self.pre_cap_max_proposed_disp_A = max_prop

                pre_clip_mask = con_raw > self._atom_cap
                near_cap_mask = con_mag >= (self._atom_cap - 1e-5)

                self.n_active_steps_observed += 1
                self.n_active_sample_steps += B
                self.n_active_constrained_atom_steps += B * len(con_atoms)
                self.pre_cap_clipped_atom_events += int(pre_clip_mask.sum().item())
                self.pre_cap_clipped_sample_steps += int(pre_clip_mask.any(dim=-1).sum().item())
                self.near_cap_realized_atom_events += int(near_cap_mask.sum().item())
                self.near_cap_realized_sample_steps += int(near_cap_mask.any(dim=-1).sum().item())

        return x0_out

    def trace_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.trace, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def rng_only_trace_sha256(self) -> str:
        proj = [
            {"step": s["step"], "cpu_rng_sha256": s["cpu_rng_sha256"], "cuda_rng_sha256": s["cuda_rng_sha256"]}
            for s in self.trace
        ]
        return hashlib.sha256(json.dumps(proj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def summarize_guidance_stats(self, *, expected_n_samples: int = 5) -> Dict[str, Any]:
        con_atoms = list(self._plan["constrained_atoms_sorted"]) if self._plan is not None else []
        if self.cum_atom_disp_sum is None:
            per_s_max = [0.0] * expected_n_samples
            per_s_mean_con = [0.0] * expected_n_samples
            per_s_tot = [0.0] * expected_n_samples
            overall_max = 0.0
            overall_mean_con = 0.0
            overall_tot = 0.0
        else:
            c = self.cum_atom_disp_sum  # [B, N_atom]
            per_s_max = [round(float(c[s].max().item()), 6) for s in range(c.shape[0])]
            per_s_tot = [round(float(c[s].sum().item()), 6) for s in range(c.shape[0])]
            if con_atoms:
                con_t = c[:, torch.tensor(con_atoms, dtype=torch.long)]
                per_s_mean_con = [round(float(con_t[s].mean().item()), 6) for s in range(c.shape[0])]
                overall_mean_con = round(float(con_t.mean().item()), 6)
            else:
                per_s_mean_con = [0.0] * c.shape[0]
                overall_mean_con = 0.0
            overall_max = round(float(c.max().item()), 6)
            overall_tot = round(float(c.sum().item()), 6)

        return {
            "cum_disp_aggregation_spec": CUM_DISP_AGGREGATION_SPEC,
            "n_active_steps_observed": self.n_active_steps_observed,
            "per_sample_max_atom_cum_disp_A": per_s_max,
            "per_sample_mean_constrained_atom_cum_disp_A": per_s_mean_con,
            "per_sample_total_atom_cum_disp_A": per_s_tot,
            "overall_max_atom_cum_disp_A": overall_max,
            "overall_mean_constrained_atom_cum_disp_A": overall_mean_con,
            "overall_total_atom_cum_disp_A": overall_tot,
            "pre_cap_max_proposed_disp_A": round(self.pre_cap_max_proposed_disp_A, 6),
            "pre_cap_clipped_sample_steps_num_den": [self.pre_cap_clipped_sample_steps, self.n_active_sample_steps],
            "pre_cap_clipped_atom_events_num_den": [self.pre_cap_clipped_atom_events, self.n_active_constrained_atom_steps],
            "near_cap_realized_sample_steps_num_den": [self.near_cap_realized_sample_steps, self.n_active_sample_steps],
            "near_cap_realized_atom_events_num_den": [self.near_cap_realized_atom_events, self.n_active_constrained_atom_steps],
        }


def validate_and_count_wrapper_steps(
    step_records: Sequence[Dict[str, Any]],
    *,
    n_pairs: int,
    expected_n_samples: int = 5,
    expected_active_steps: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Strictly validate per-step energy/disp vectors BEFORE zipping (§242.2 #2):
    - Every active step MUST have `len == expected_n_samples` for all 3 vectors;
    - Every element MUST be strict real finite non-negative (never bool/None/NaN/Inf/<0);
    - Enforces `n_strict_drop + n_zero_plateau == len(active_steps) * expected_n_samples` on non-empty plans,
      explicitly preserving true flat-bottom zero-energy plateaus (`eb == 0 -> ea == 0 & disp == 0`)."""
    act_steps = [int(r["step"]) for r in step_records if r.get("active")]
    chg_steps = [int(r["step"]) for r in step_records if float(r.get("x0_step_max_diff", 0.0)) > 0.0]

    def _validate_vec(vec: Any, name: str, step: int) -> List[float]:
        if not isinstance(vec, (list, tuple)) or len(vec) != expected_n_samples:
            raise RuntimeError(f"ERR_WRAPPER_VEC_LEN_{name}_STEP_{step}")
        out: List[float] = []
        for v in vec:
            fv = safe_finite_float_or_none(v)
            if fv is None or fv < 0.0:
                raise RuntimeError(f"ERR_WRAPPER_VEC_INVALID_VAL_{name}_STEP_{step}")
            out.append(fv)
        return out

    n_s_drop = 0
    n_s_zero = 0
    peak_disp = 0.0
    for r in step_records:
        st = int(r["step"])
        rd = safe_finite_float_or_none(r.get("realized_max_disp", 0.0))
        if rd is None or rd < 0.0:
            raise RuntimeError(f"ERR_WRAPPER_INVALID_REALIZED_DISP_STEP_{st}")
        if rd > peak_disp:
            peak_disp = rd
        if not r.get("active"):
            if float(r.get("x0_step_max_diff", 0.0)) != 0.0:
                raise RuntimeError(f"ERR_WRAPPER_INACTIVE_STEP_DRIFT_{st}")
            continue
        if n_pairs == 0:
            raise RuntimeError(f"ERR_WRAPPER_ACTIVE_ON_EMPTY_PLAN_STEP_{st}")
        eb_v = _validate_vec(r.get("energy_before_per_sample"), "energy_before", st)
        ea_v = _validate_vec(r.get("energy_after_per_sample"), "energy_after", st)
        sd_v = _validate_vec(r.get("per_sample_max_disp"), "per_sample_max_disp", st)
        for eb, ea, sdisp in zip(eb_v, ea_v, sd_v):
            if eb > 0.0:
                if not (ea < eb and sdisp > 0.0):
                    raise RuntimeError(f"ERR_WRAPPER_NON_DECREASING_ENERGY_STEP_{st}")
                n_s_drop += 1
            else:
                if not (ea == 0.0 and sdisp == 0.0):
                    raise RuntimeError(f"ERR_WRAPPER_ZERO_PLATEAU_BROKEN_STEP_{st}")
                n_s_zero += 1

    if peak_disp > LOCKED_ATOM_CAP_A + 1e-5:
        raise RuntimeError(f"ERR_WRAPPER_PEAK_DISP_EXCEEDS_CAP_{peak_disp}")
    if n_pairs == 0:
        if len(act_steps) != 0 or len(chg_steps) != 0:
            raise RuntimeError("ERR_WRAPPER_NONZERO_ACTIVITY_ON_EMPTY_PLAN")
    else:
        if expected_active_steps is not None and act_steps != expected_active_steps:
            raise RuntimeError(f"ERR_WRAPPER_ACTIVE_STEPS_MISMATCH_GOT_{len(act_steps)}")
        if not set(chg_steps).issubset(set(act_steps)):
            raise RuntimeError("ERR_WRAPPER_CHANGED_OUTSIDE_ACTIVE")
        expected_total = len(act_steps) * expected_n_samples
        if n_s_drop + n_s_zero != expected_total:
            raise RuntimeError(f"ERR_WRAPPER_SAMPLE_STEP_COUNT_MISMATCH_{n_s_drop}+{n_s_zero}!={expected_total}")

    return {
        "active_steps": len(act_steps),
        "changed_steps": len(chg_steps),
        "peak_step_disp_A": round(peak_disp, 6),
        "per_sample_strict_drop_and_zero_plateau": [n_s_drop, n_s_zero],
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
    inner_wrapper: Any = None,
    base_probe: Optional[BaseX0CaptureProbe] = None,
    adapter_v2_mod: Any = None,
    restraint_plan: Optional[Dict[str, Any]] = None,
    mu: float = LOCKED_MU_2D,
    run_confidence: bool = True,
) -> Dict[str, Any]:
    lock_fp32_deterministic()
    seed_everything(seed, deterministic=True)
    torch.cuda.manual_seed_all(seed)
    pre_cpu_rng = sha256_tensor(torch.get_rng_state())
    pre_cuda_rng = sha256_tensor(torch.cuda.get_rng_state(device))

    obs = StepwiseTraceObserver(
        denoise_callable,
        device=device,
        inner_wrapper=inner_wrapper,
        base_probe=base_probe,
        adapter_v2_mod=adapter_v2_mod,
        restraint_plan=restraint_plan,
        mu=mu,
    )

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
    assert x_cpu.dtype == torch.float32 and x_cpu.shape[0] == 5

    conf_list: List[Dict[str, Optional[float]]] = []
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
        # Unified null on None/NaN/Inf; zero float(None) TypeError (§242.2 #5!)
        conf_list = [
            {k: safe_finite_float_or_none(sc[k]) for k in ("ranking_score", "has_clash", "ptm", "plddt", "iptm") if k in sc}
            for sc in sc_list
        ]
        vram_after_conf = check_vram()

    return {
        "x_cpu": x_cpu,
        "coords_sha256": sha256_tensor(x_cpu),
        "per_sample_coords_sha256": [sha256_tensor(x_cpu[s]) for s in range(5)],
        "diff_s": diff_s,
        "vram_diff": vram_diff,
        "vram_after_conf": vram_after_conf,
        "pre_cpu_rng_sha256": pre_cpu_rng,
        "pre_cuda_rng_sha256": pre_cuda_rng,
        "post_cpu_rng_sha256": post_cpu_rng,
        "post_cuda_rng_sha256": post_cuda_rng,
        "step_observer": obs,
        "step_trace_sha256": obs.trace_sha256(),
        "step_rng_trace_sha256": obs.rng_only_trace_sha256(),
        "confidence": conf_list,
        "confidence_tensor_shas": conf_tensor_shas,
    }


# =============================================================================
# INDEPENDENT FULL-CCD TOPOLOGY COMPLETENESS & BLIND GEOMETRY GATE (§242.2 #1)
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


def build_ccd_topology_descriptor_v3(atom_array: Any, feat_cpu: Dict[str, Any]) -> Dict[str, Any]:
    """Independent per-chain, per-residue CCD topology completeness verifier (§242.2 #1):
    NEVER trusts received `atom_array.bonds` blindly! Independently validates:
      1. Zero duplicate atom names per residue, zero mixed polymer flags, contiguous 1..L residues per chain;
      2. Exact canonical residue heavy-atom set + terminal exceptions (`OXT` at protein C-term, `OP3` at RNA 5'-term);
      3. Every expected canonical intra-residue covalent bond (incl. terminal `C-OXT` / `OP3-P`) present in `bonds`;
      4. Every expected consecutive cross-residue polymer backbone bond (`C-N` for protein, `O3'-P` for RNA) AND
         required endpoints present in `bonds`;
      5. All required chiral quads & 5-/6-membered rings (incl. `PRO`) complete;
      6. Locks deterministic `topology_sha256` once upstream per target!"""
    n_atoms = int(len(atom_array))
    a2t = feat_cpu["atom_to_token_idx"].cpu().numpy()
    tok_asym = feat_cpu["asym_id"].cpu().numpy()
    tok_res = feat_cpu["residue_index"].cpu().numpy()
    is_p = feat_cpu["is_protein"].cpu().numpy().astype(bool)
    is_r = feat_cpu["is_rna"].cpu().numpy().astype(bool)

    topology_errors: List[str] = []
    if len(a2t) != n_atoms or len(is_p) != n_atoms or len(is_r) != n_atoms:
        topology_errors.append("ATOM_ARRAY_FEATURE_LEN_MISMATCH")

    # 1. Collect received bond set safely (fail closed on missing/invalid bonds rather than silently passing)
    bond_edge_set: Set[Tuple[int, int]] = set()
    ccd_bonds: List[Tuple[int, int, str]] = []
    n_cross_cn = n_cross_op = n_cross_other = n_intra = 0
    if atom_array.bonds is None:
        topology_errors.append("MISSING_ATOM_ARRAY_BONDS")
    else:
        raw_bonds = atom_array.bonds.as_array()
        if len(raw_bonds) == 0:
            topology_errors.append("EMPTY_ATOM_ARRAY_BONDS")
        for row in raw_bonds:
            ai, aj = int(row[0]), int(row[1])
            if ai == aj or ai < 0 or aj < 0 or ai >= n_atoms or aj >= n_atoms:
                topology_errors.append(f"INVALID_BOND_ATOM_IDX_{ai}_{aj}")
                continue
            if ai > aj:
                ai, aj = aj, ai
            if (ai, aj) in bond_edge_set:
                topology_errors.append(f"DUPLICATE_BOND_EDGE_{ai}_{aj}")
                continue
            bond_edge_set.add((ai, aj))
            ti, tj = int(a2t[ai]), int(a2t[aj])
            same_res = (int(tok_asym[ti]) == int(tok_asym[tj]) and int(tok_res[ti]) == int(tok_res[tj]))
            if same_res:
                bkind = "intra"
                n_intra += 1
            else:
                pair_n = {str(atom_array.atom_name[ai]).strip(), str(atom_array.atom_name[aj]).strip()}
                if pair_n == {"C", "N"}:
                    bkind = "cross_cn"
                    n_cross_cn += 1
                elif pair_n == {"O3'", "P"}:
                    bkind = "cross_op"
                    n_cross_op += 1
                else:
                    bkind = "cross_other"
                    n_cross_other += 1
            ccd_bonds.append((ai, aj, bkind))
    ccd_bonds.sort()

    # 2. Group atoms by (asym, res_id) detecting duplicate atom names, mixed res_names, mixed polymer flags
    by_res: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for ai in range(n_atoms):
        ti = int(a2t[ai])
        asym = int(tok_asym[ti])
        rid = int(tok_res[ti])
        if int(atom_array.res_id[ai]) != rid:
            topology_errors.append(f"ATOM_ARRAY_RESID_MISMATCH_{asym}_{rid}_{ai}")
        rn = str(atom_array.res_name[ai]).strip()
        an = str(atom_array.atom_name[ai]).strip()
        p_flag = bool(is_p[ai])
        r_flag = bool(is_r[ai])
        if p_flag == r_flag:
            topology_errors.append(f"INVALID_POLY_FLAG_{asym}_{rid}_{an}")
        key = (asym, rid)
        if key not in by_res:
            by_res[key] = {"res_name": rn, "is_rna": r_flag, "amap": {}}
        else:
            if by_res[key]["res_name"] != rn:
                topology_errors.append(f"MIXED_RES_NAME_{asym}_{rid}")
            if by_res[key]["is_rna"] != r_flag:
                topology_errors.append(f"MIXED_POLY_TYPE_{asym}_{rid}")
        if an in by_res[key]["amap"]:
            topology_errors.append(f"DUP_ATOM_NAME_{asym}_{rid}_{rn}_{an}")
        else:
            by_res[key]["amap"][an] = ai

    # 3. Organize chains & validate per-residue atoms/intra-bonds + per-chain consecutive C-N / O3'-P bonds!
    chains: Dict[int, List[int]] = {}
    chain_is_rna: Dict[int, bool] = {}
    for (asym, rid), info in sorted(by_res.items()):
        chains.setdefault(asym, []).append(rid)
        if asym not in chain_is_rna:
            chain_is_rna[asym] = bool(info["is_rna"])
        elif chain_is_rna[asym] != bool(info["is_rna"]):
            topology_errors.append(f"MIXED_CHAIN_POLY_TYPE_{asym}")

    expected_intra_bonds = 0
    expected_cross_cn = 0
    expected_cross_op = 0
    chiral_prot_quads: List[Tuple[int, int, int, int]] = []
    chiral_rna_quads: List[Tuple[int, int, int, int]] = []
    rings: List[Tuple[str, Tuple[int, ...], Set[int]]] = []

    for asym, rids in sorted(chains.items()):
        rids_sorted = sorted(rids)
        r_min, r_max = rids_sorted[0], rids_sorted[-1]
        is_rna_ch = chain_is_rna[asym]
        if rids_sorted != list(range(1, len(rids_sorted) + 1)):
            topology_errors.append(f"NONCONTIGUOUS_RESID_CHAIN_{asym}")

        for rid in rids_sorted:
            info = by_res[(asym, rid)]
            rn = info["res_name"]
            amap = info["amap"]
            tmpl_tbl = CANONICAL_RNA_TEMPLATES if is_rna_ch else CANONICAL_PROT_TEMPLATES
            if rn not in tmpl_tbl:
                topology_errors.append(f"UNKNOWN_RESIDUE_{asym}_{rid}_{rn}")
                continue
            exp_atoms = set(tmpl_tbl[rn]["atoms"])
            exp_bonds = set(tmpl_tbl[rn]["bonds"])
            if (not is_rna_ch) and (rid == r_max):
                exp_atoms.add("OXT")
                exp_bonds.add(("C", "OXT"))
            if is_rna_ch and (rid == 1):
                exp_atoms.add("OP3")
                exp_bonds.add(("OP3", "P"))

            obs_atoms = set(amap.keys())
            for ma in sorted(exp_atoms - obs_atoms):
                topology_errors.append(f"MISSING_ATOM_{asym}_{rid}_{rn}_{ma}")
            for xa in sorted(obs_atoms - exp_atoms):
                topology_errors.append(f"UNEXPECTED_ATOM_{asym}_{rid}_{rn}_{xa}")

            expected_intra_bonds += len(exp_bonds)
            for a1, a2 in sorted(exp_bonds):
                if a1 in amap and a2 in amap:
                    i1, i2 = amap[a1], amap[a2]
                    edge = (i1, i2) if i1 < i2 else (i2, i1)
                    if edge not in bond_edge_set:
                        topology_errors.append(f"MISSING_INTRA_BOND_{asym}_{rid}_{rn}_{a1}_{a2}")

            # Chiral & ring descriptors
            if is_rna_ch:
                n_at = "N9" if rn in ("A", "G") else "N1"
                if all(k in amap for k in ("C1'", "O4'", "C2'", n_at)):
                    chiral_rna_quads.append((amap["C1'"], amap["O4'"], amap["C2'"], amap[n_at]))
                else:
                    topology_errors.append(f"MISSING_RNA_CHIRAL_{asym}_{rid}_{rn}")
            else:
                if rn != "GLY":
                    if all(k in amap for k in ("CA", "N", "C", "CB")):
                        chiral_prot_quads.append((amap["CA"], amap["N"], amap["C"], amap["CB"]))
                    else:
                        topology_errors.append(f"MISSING_PROT_CHIRAL_{asym}_{rid}_{rn}")
            for r_idx, rnames in enumerate(ALL_CANONICAL_RINGS.get(rn, [])):
                if all(k in amap for k in rnames):
                    idxs = tuple(amap[k] for k in rnames)
                    rings.append((f"{asym}:{rid}:{rn}:r{r_idx}", idxs, set(idxs)))
                else:
                    topology_errors.append(f"MISSING_RING_ATOM_{asym}_{rid}_{rn}_r{r_idx}")

        # Consecutive cross-residue polymer backbone bonds (C-N / O3'-P) & endpoints
        for pos in range(len(rids_sorted) - 1):
            r_cur, r_nxt = rids_sorted[pos], rids_sorted[pos + 1]
            if r_nxt != r_cur + 1:
                continue
            am_cur = by_res[(asym, r_cur)]["amap"]
            am_nxt = by_res[(asym, r_nxt)]["amap"]
            if not is_rna_ch:
                expected_cross_cn += 1
                if "C" not in am_cur or "N" not in am_nxt:
                    topology_errors.append(f"MISSING_CROSS_CN_ENDPOINT_{asym}_{r_cur}_{r_nxt}")
                else:
                    i1, i2 = am_cur["C"], am_nxt["N"]
                    edge = (i1, i2) if i1 < i2 else (i2, i1)
                    if edge not in bond_edge_set:
                        topology_errors.append(f"MISSING_CROSS_CN_BOND_{asym}_{r_cur}_{r_nxt}")
            else:
                expected_cross_op += 1
                if "O3'" not in am_cur or "P" not in am_nxt:
                    topology_errors.append(f"MISSING_CROSS_OP_ENDPOINT_{asym}_{r_cur}_{r_nxt}")
                else:
                    i1, i2 = am_cur["O3'"], am_nxt["P"]
                    edge = (i1, i2) if i1 < i2 else (i2, i1)
                    if edge not in bond_edge_set:
                        topology_errors.append(f"MISSING_CROSS_OP_BOND_{asym}_{r_cur}_{r_nxt}")

    if n_cross_cn != expected_cross_cn:
        topology_errors.append(f"CROSS_CN_COUNT_MISMATCH_OBS_{n_cross_cn}_EXP_{expected_cross_cn}")
    if n_cross_op != expected_cross_op:
        topology_errors.append(f"CROSS_OP_COUNT_MISMATCH_OBS_{n_cross_op}_EXP_{expected_cross_op}")
    if n_intra != expected_intra_bonds:
        topology_errors.append(f"INTRA_BOND_COUNT_MISMATCH_OBS_{n_intra}_EXP_{expected_intra_bonds}")
    if n_cross_other != 0:
        topology_errors.append(f"UNEXPECTED_CROSS_OTHER_BONDS_{n_cross_other}")

    topology_complete = (len(topology_errors) == 0 and len(ccd_bonds) > 0)
    topo_hash_payload = {
        "n_atoms": n_atoms,
        "topology_complete": topology_complete,
        "topology_errors": sorted(set(topology_errors)),
        "ccd_bonds": ccd_bonds,
        "chiral_prot_quads": chiral_prot_quads,
        "chiral_rna_quads": chiral_rna_quads,
        "rings": [(name, list(idxs)) for name, idxs, _ in rings],
    }
    topology_sha256 = hashlib.sha256(
        json.dumps(topo_hash_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "n_atoms": n_atoms,
        "is_p": is_p,
        "is_r": is_r,
        "ccd_bonds": ccd_bonds,
        "n_total_ccd_bonds": len(ccd_bonds),
        "n_intra_ccd_bonds": n_intra,
        "expected_intra_ccd_bonds": expected_intra_bonds,
        "n_cross_cn_bonds": n_cross_cn,
        "expected_cross_cn_bonds": expected_cross_cn,
        "n_cross_op_bonds": n_cross_op,
        "expected_cross_op_bonds": expected_cross_op,
        "n_cross_other_bonds": n_cross_other,
        "chiral_prot_quads": chiral_prot_quads,
        "chiral_rna_quads": chiral_rna_quads,
        "rings": rings,
        "topology_complete": topology_complete,
        "topology_errors": sorted(set(topology_errors)),
        "topology_sha256": topology_sha256,
    }


def topology_public_summary(topo: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "topology_complete": bool(topo["topology_complete"]),
        "topology_sha256": str(topo["topology_sha256"]),
        "topology_errors": list(topo["topology_errors"]),
        "n_atoms": int(topo["n_atoms"]),
        "n_total_ccd_bonds": int(topo["n_total_ccd_bonds"]),
        "n_intra_ccd_bonds": int(topo["n_intra_ccd_bonds"]),
        "expected_intra_ccd_bonds": int(topo["expected_intra_ccd_bonds"]),
        "n_cross_cn_bonds": int(topo["n_cross_cn_bonds"]),
        "expected_cross_cn_bonds": int(topo["expected_cross_cn_bonds"]),
        "n_cross_op_bonds": int(topo["n_cross_op_bonds"]),
        "expected_cross_op_bonds": int(topo["expected_cross_op_bonds"]),
        "n_cross_other_bonds": int(topo["n_cross_other_bonds"]),
        "n_chiral_prot": len(topo["chiral_prot_quads"]),
        "n_chiral_rna": len(topo["chiral_rna_quads"]),
        "n_rings_checked": len(topo["rings"]),
    }


def audit_blind_geometry_strict_v3(xyz: np.ndarray, topo: Dict[str, Any]) -> Dict[str, Any]:
    xyz64 = np.asarray(xyz, dtype=np.float64)
    if xyz64.shape != (topo["n_atoms"], 3) or (not np.isfinite(xyz64).all()):
        return {
            "geom_complete": False, "feasible": False, "incomplete_reason": "NONFINITE_OR_SHAPE_MISMATCH",
            "topology_sha256": topo["topology_sha256"],
            "clashes_lt15": None, "clashes_lt20": None, "breaks_all_ccd_gt22": None,
            "breaks_cn_gt22": None, "breaks_op_gt22": None, "breaks_intra_gt22": None,
            "chiral_flips_prot": None, "chiral_flips_rna": None, "ring_piercings": None,
        }
    if not topo["topology_complete"]:
        return {
            "geom_complete": False, "feasible": False, "incomplete_reason": "INCOMPLETE_TOPOLOGY",
            "topology_sha256": topo["topology_sha256"],
            "topology_errors": list(topo["topology_errors"]),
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
        "topology_sha256": topo["topology_sha256"],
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


# =============================================================================
# STRICT ERRATA v1.2 L33-39 5-SAMPLE SELECTOR (§242.2 #5)
# =============================================================================
def select_blind_top1_strict_v3(
    conf_list: Optional[Sequence[Any]],
    geom_list: Optional[Sequence[Any]],
    *,
    executed: bool = True,
    expected_n_samples: int = 5,
) -> Dict[str, Any]:
    """Exact Errata v1.2 L33-39 pre-eval status partition (§242.2 #5):
    - Unifies all missing/None/NaN/Inf/bool scores as `None` (JSON `null`, zero TypeError, strict RFC 8259).
    - Always computes `raw_unconstrained_top1_idx` whenever all 5 raw ranking scores are finite, EVEN IF
      geometry is incomplete!
    - Disjoint pre-eval statuses:
      1. `UNEXECUTED_OR_EVAL_FAILED`          (`binary_endpoint_pre_eval_state = "UNKNOWN"`)
      2. `PARTIAL_CANDIDATES_MISSING`         (`binary_endpoint_pre_eval_state = "UNKNOWN"`)
      3. `NO_SOLUTION_ALL_5_INFEASIBLE`       (`binary_endpoint_pre_eval_state = "ZERO_NO_SOLUTION"`)
      4. `UNRANKABLE_NO_FINITE_RANKING_SCORE` (`binary_endpoint_pre_eval_state = "UNKNOWN"`)
      5. `SELECTED_PENDING_REF_EVAL`          (`binary_endpoint_pre_eval_state = "PENDING_REF_EVAL"` —
                                               blind feasible Top-1 chosen; awaiting locked reference eval!)."""
    n_c = 0 if conf_list is None else len(conf_list)
    n_g = 0 if geom_list is None else len(geom_list)

    norm_scores_full: List[Optional[float]] = []
    norm_scores_disp: List[Optional[float]] = []
    if conf_list is not None:
        for cf in conf_list:
            fv = safe_finite_float_or_none(cf.get("ranking_score") if isinstance(cf, dict) else None)
            norm_scores_full.append(fv)
            norm_scores_disp.append(None if fv is None else round(fv, 6))

    n_finite_raw = sum(1 for v in norm_scores_full if v is not None)
    raw_unconstrained_top1_idx: Optional[int] = None
    if n_c == expected_n_samples and n_finite_raw == expected_n_samples:
        best_raw_key = (-float("inf"), 0)
        for i, sc in enumerate(norm_scores_full):
            assert sc is not None
            k = (sc, -i)
            if k > best_raw_key:
                best_raw_key = k
                raw_unconstrained_top1_idx = i

    n_geom_eval_complete = (
        0 if geom_list is None else sum(1 for g in geom_list if isinstance(g, dict) and g.get("geom_complete") is True)
    )
    n_feasible_among_complete = (
        0 if geom_list is None else sum(
            1 for g in geom_list if isinstance(g, dict) and g.get("geom_complete") is True and g.get("feasible") is True
        )
    )

    if (
        (not executed)
        or conf_list is None
        or geom_list is None
        or n_c == 0
        or n_g == 0
        or n_c > expected_n_samples
        or n_g > expected_n_samples
        or n_geom_eval_complete == 0
    ):
        return {
            "expected_n_samples": expected_n_samples,
            "n_conf_present": n_c,
            "n_geom_present": n_g,
            "n_geom_eval_complete": n_geom_eval_complete,
            "n_finite_raw_scores": n_finite_raw,
            "feasible_top1_idx": None,
            "errata_v12_pre_eval_status": "UNEXECUTED_OR_EVAL_FAILED",
            "binary_endpoint_pre_eval_state": "UNKNOWN",
            "n_feasible_of_5": None,
            "raw_unconstrained_top1_idx": raw_unconstrained_top1_idx,
            "ranking_scores": norm_scores_disp,
        }

    if n_c < expected_n_samples or n_g < expected_n_samples or n_geom_eval_complete < expected_n_samples:
        return {
            "expected_n_samples": expected_n_samples,
            "n_conf_present": n_c,
            "n_geom_present": n_g,
            "n_geom_eval_complete": n_geom_eval_complete,
            "n_finite_raw_scores": n_finite_raw,
            "feasible_top1_idx": None,
            "errata_v12_pre_eval_status": "PARTIAL_CANDIDATES_MISSING",
            "binary_endpoint_pre_eval_state": "UNKNOWN",
            "n_feasible_of_5": None,
            "n_feasible_among_complete": n_feasible_among_complete,
            "raw_unconstrained_top1_idx": raw_unconstrained_top1_idx,
            "ranking_scores": norm_scores_disp,
        }

    # All 5/5 slots present & geometry-evaluated
    best_feas: Optional[int] = None
    best_feas_key = (-float("inf"), 0)
    for i in range(expected_n_samples):
        gm = geom_list[i]
        sc = norm_scores_full[i]
        if gm["feasible"] is True and sc is not None:
            k = (sc, -i)
            if k > best_feas_key:
                best_feas_key = k
                best_feas = i

    if best_feas is not None:
        status = "SELECTED_PENDING_REF_EVAL"
        ep_state = "PENDING_REF_EVAL"
    elif n_feasible_among_complete == 0:
        status = "NO_SOLUTION_ALL_5_INFEASIBLE"
        ep_state = "ZERO_NO_SOLUTION"
    else:
        status = "UNRANKABLE_NO_FINITE_RANKING_SCORE"
        ep_state = "UNKNOWN"

    return {
        "expected_n_samples": expected_n_samples,
        "n_conf_present": n_c,
        "n_geom_present": n_g,
        "n_geom_eval_complete": n_geom_eval_complete,
        "n_finite_raw_scores": n_finite_raw,
        "feasible_top1_idx": best_feas,
        "errata_v12_pre_eval_status": status,
        "binary_endpoint_pre_eval_state": ep_state,
        "n_feasible_of_5": n_feasible_among_complete,
        "raw_unconstrained_top1_idx": raw_unconstrained_top1_idx,
        "ranking_scores": norm_scores_disp,
    }


# =============================================================================
# FULL BLIND-LOCK CROSS-VERIFICATION & WHOLE-TARGET COMMIT MARKER (§242.2 #3)
# =============================================================================
EXECUTED_ARMS_ORDER = ("M0_OFF", "M0_Seq2D", "M1_OFF", "M1_Seq2D")
UNAVAIL_ARMS_ORDER = ("M0_Shuffled2D", "M1_Shuffled2D")
ALL_ARMS_SET = set(EXECUTED_ARMS_ORDER) | set(UNAVAIL_ARMS_ORDER)


def verify_blind_target_pair_consistency(
    pt_path: Path,
    json_path: Path,
    *,
    expected_tid: str,
    expected_n_atoms: int,
    expected_topology_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Strict independent cross-check of paired `.pt` and `.json` blind lock files (§242.2 #3):
    Catches u/v swaps, per-sample slot permutations, dtype/shape/finiteness corruption, arm/set omissions,
    selection tampering, and non-standard JSON NaN/Infinity."""
    if not pt_path.is_file() or not json_path.is_file():
        raise RuntimeError(f"ERR_MISSING_PAIR_FILES_{expected_tid}")

    js = json_loads_strict(json_path.read_text(encoding="utf-8"))
    pt = torch.load(pt_path, weights_only=False, map_location="cpu")

    if js.get("opaque_target_id") != expected_tid or pt.get("opaque_target_id") != expected_tid:
        raise RuntimeError(f"ERR_TID_MISMATCH_{expected_tid}")
    if int(js.get("n_atoms", -1)) != expected_n_atoms or int(pt.get("n_atoms", -1)) != expected_n_atoms:
        raise RuntimeError(f"ERR_NATOMS_MISMATCH_{expected_tid}")

    pt_sha = sha256_file(pt_path)
    js_sha = sha256_file(json_path)
    if js.get("blind_coords_sha256") != pt_sha:
        raise RuntimeError(f"ERR_PT_FILE_SHA_MISMATCH_{expected_tid}")
    if js.get("blind_coords_relpath") != f"{expected_tid}/{pt_path.name}":
        raise RuntimeError(f"ERR_PT_RELPATH_MISMATCH_{expected_tid}")

    topo_sha = js.get("topology_summary", {}).get("topology_sha256")
    if expected_topology_sha256 is not None and topo_sha != expected_topology_sha256:
        raise RuntimeError(f"ERR_TOPOLOGY_SHA_MISMATCH_{expected_tid}")

    pt_arms = pt.get("arms")
    js_arms = js.get("arms")
    if not isinstance(pt_arms, dict) or set(pt_arms.keys()) != set(EXECUTED_ARMS_ORDER):
        raise RuntimeError(f"ERR_PT_ARMS_SET_MISMATCH_{expected_tid}")
    if not isinstance(js_arms, dict) or set(js_arms.keys()) != ALL_ARMS_SET:
        raise RuntimeError(f"ERR_JS_ARMS_SET_MISMATCH_{expected_tid}")

    for arm_u in UNAVAIL_ARMS_ORDER:
        if js_arms[arm_u].get("execution_status") != "NOT_EXECUTED_CONTROL_UNAVAILABLE":
            raise RuntimeError(f"ERR_UNAVAIL_ARM_STATUS_{expected_tid}_{arm_u}")

    for arm_k in EXECUTED_ARMS_ORDER:
        if js_arms[arm_k].get("execution_status") != "EXECUTED":
            raise RuntimeError(f"ERR_EXEC_ARM_STATUS_{expected_tid}_{arm_k}")
        if set(pt_arms[arm_k].keys()) != {"u", "v"} or set(js_arms[arm_k].get("sets", {}).keys()) != {"u", "v"}:
            raise RuntimeError(f"ERR_SET_KEYS_MISMATCH_{expected_tid}_{arm_k}")
        for s_k in ("u", "v"):
            t_c = pt_arms[arm_k][s_k]
            js_s = js_arms[arm_k]["sets"][s_k]
            if not isinstance(t_c, torch.Tensor) or t_c.dtype != torch.float32:
                raise RuntimeError(f"ERR_COORD_DTYPE_{expected_tid}_{arm_k}_{s_k}")
            if tuple(t_c.shape) != (5, expected_n_atoms, 3) or not torch.isfinite(t_c).all().item():
                raise RuntimeError(f"ERR_COORD_SHAPE_OR_NONFINITE_{expected_tid}_{arm_k}_{s_k}")
            if sha256_tensor(t_c) != js_s.get("coords_sha256"):
                raise RuntimeError(f"ERR_GROUP_COORDS_SHA_MISMATCH_{expected_tid}_{arm_k}_{s_k}")
            per_s_shas = [sha256_tensor(t_c[i]) for i in range(5)]
            if per_s_shas != js_s.get("per_sample_coords_sha256"):
                raise RuntimeError(f"ERR_SAMPLE_SLOT_ORDER_SHA_MISMATCH_{expected_tid}_{arm_k}_{s_k}")

            conf_l = js_s.get("confidence")
            geom_l = js_s.get("geometry")
            if not isinstance(conf_l, list) or len(conf_l) != 5 or not isinstance(geom_l, list) or len(geom_l) != 5:
                raise RuntimeError(f"ERR_CONF_OR_GEOM_LEN_{expected_tid}_{arm_k}_{s_k}")
            if topo_sha is not None:
                for g in geom_l:
                    if g.get("topology_sha256") != topo_sha:
                        raise RuntimeError(f"ERR_GEOM_TOPO_SHA_MISMATCH_{expected_tid}_{arm_k}_{s_k}")
            recomputed_sel = select_blind_top1_strict_v3(conf_l, geom_l, executed=True, expected_n_samples=5)
            if recomputed_sel != js_s.get("blind_selection"):
                raise RuntimeError(f"ERR_SELECTION_CONSISTENCY_MISMATCH_{expected_tid}_{arm_k}_{s_k}")

    return {"tid": expected_tid, "pt_sha256": pt_sha, "js_sha256": js_sha, "topology_sha256": topo_sha, "verified_groups": 8}


def stage_and_publish_target_atomically(
    tdir: Path,
    tid: str,
    pt_payload: Dict[str, Any],
    json_payload: Dict[str, Any],
    *,
    expected_n_atoms: int,
    expected_topology_sha256: str,
) -> Dict[str, str]:
    """Private staging + full `.pt`/`.json` cross-verification + publish + atomic whole-target commit marker
    (`COMMIT_{tid}.json`) so crash/kill between `.pt` and `.json` link can NEVER enter master ledger (§242.2 #3)."""
    tdir.mkdir(parents=True, exist_ok=True)
    pt_dst = tdir / f"blind_coords_{tid}.pt"
    js_dst = tdir / f"blind_lock_{tid}.json"
    cm_dst = tdir / f"COMMIT_{tid}.json"
    if pt_dst.exists() or js_dst.exists() or cm_dst.exists():
        raise RuntimeError(f"ERR_TARGET_OUTPUT_ALREADY_EXISTS_{tid}")

    stage_dir = Path(tempfile.mkdtemp(prefix=f".stage_{tid}_", dir=str(tdir)))
    newly_linked: List[Path] = []
    try:
        pt_stage = stage_dir / pt_dst.name
        torch.save(pt_payload, pt_stage)
        pt_sha = sha256_file(pt_stage)

        json_payload["blind_coords_relpath"] = f"{tid}/{pt_dst.name}"
        json_payload["blind_coords_sha256"] = pt_sha
        js_bytes = json_dumps_strict(json_payload).encode("utf-8")
        js_stage = stage_dir / js_dst.name
        fd = os.open(str(js_stage), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, js_bytes)
            os.fsync(fd)
        finally:
            os.close(fd)
        js_sha = sha256_file(js_stage)

        # Full cross-check BEFORE linking any file!
        verify_blind_target_pair_consistency(
            pt_stage, js_stage,
            expected_tid=tid, expected_n_atoms=expected_n_atoms, expected_topology_sha256=expected_topology_sha256,
        )

        os.link(str(pt_stage), str(pt_dst))
        newly_linked.append(pt_dst)
        os.link(str(js_stage), str(js_dst))
        newly_linked.append(js_dst)

        # Full cross-check AFTER linking both files, BEFORE writing whole-target commit marker!
        verify_blind_target_pair_consistency(
            pt_dst, js_dst,
            expected_tid=tid, expected_n_atoms=expected_n_atoms, expected_topology_sha256=expected_topology_sha256,
        )

        commit_obj = {
            "schema": "phase5_card5_gate3_target_commit_v3",
            "opaque_target_id": tid,
            "n_atoms": expected_n_atoms,
            "topology_sha256": expected_topology_sha256,
            "pt_relpath": f"{tid}/{pt_dst.name}",
            "pt_sha256": pt_sha,
            "json_relpath": f"{tid}/{js_dst.name}",
            "json_sha256": js_sha,
            "verified_executed_groups": 8,
            "committed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "commit_verified": True,
        }
        cm_bytes = json_dumps_strict(commit_obj).encode("utf-8")
        cm_stage = stage_dir / cm_dst.name
        fd2 = os.open(str(cm_stage), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd2, cm_bytes)
            os.fsync(fd2)
        finally:
            os.close(fd2)
        os.link(str(cm_stage), str(cm_dst))
        newly_linked.append(cm_dst)
        cm_sha = sha256_file(cm_dst)
        assert sha256_file(pt_dst) == pt_sha and sha256_file(js_dst) == js_sha
        return {"pt_sha256": pt_sha, "js_sha256": js_sha, "commit_sha256": cm_sha}
    except Exception:
        for p in reversed(newly_linked):
            if p.exists():
                p.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def verify_and_admit_committed_target(
    out_dir: Path,
    tid: str,
    *,
    expected_n_atoms: int,
    expected_topology_sha256: str,
) -> Dict[str, Any]:
    """Master ledger admission gate: ONLY admits a target if `COMMIT_{tid}.json` exists AND both
    `.pt`/`.json` pass full SHA + cross-consistency re-verification on disk (§242.2 #3)."""
    tdir = out_dir / tid
    cm_p = tdir / f"COMMIT_{tid}.json"
    if not cm_p.is_file():
        raise RuntimeError(f"ERR_MISSING_TARGET_COMMIT_MARKER_{tid}")
    cm = json_loads_strict(cm_p.read_text(encoding="utf-8"))
    if (
        cm.get("commit_verified") is not True
        or cm.get("opaque_target_id") != tid
        or int(cm.get("n_atoms", -1)) != expected_n_atoms
        or cm.get("topology_sha256") != expected_topology_sha256
        or cm.get("pt_relpath") != f"{tid}/blind_coords_{tid}.pt"
        or cm.get("json_relpath") != f"{tid}/blind_lock_{tid}.json"
    ):
        raise RuntimeError(f"ERR_INVALID_TARGET_COMMIT_MARKER_{tid}")
    pt_p = out_dir / cm["pt_relpath"]
    js_p = out_dir / cm["json_relpath"]
    ver = verify_blind_target_pair_consistency(
        pt_p, js_p,
        expected_tid=tid, expected_n_atoms=expected_n_atoms, expected_topology_sha256=expected_topology_sha256,
    )
    if ver["pt_sha256"] != cm["pt_sha256"] or ver["js_sha256"] != cm["json_sha256"]:
        raise RuntimeError(f"ERR_COMMIT_MARKER_SHA_MISMATCH_{tid}")
    rec = json_loads_strict(js_p.read_text(encoding="utf-8"))
    rec["commit_marker_sha256"] = sha256_file(cm_p)
    return rec


# =============================================================================
# CPU UNIT-TEST SUITE CLOSING EVERY §240 & §242.2 COUNTEREXAMPLE!
# =============================================================================
class _MutableBondHolder:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=np.int64)

    def as_array(self) -> np.ndarray:
        return self._arr


class _SyntheticAtomArrayProxy:
    """Thin proxy over a real Protenix AtomArray allowing controlled topology corruption tests
    without hand-editing downstream `missing` flags (§242.2 #1)."""

    def __init__(self, aa: Any, *, bonds_arr: Optional[np.ndarray] = None, atom_names: Optional[List[str]] = None, keep_mask: Optional[np.ndarray] = None) -> None:
        if keep_mask is not None:
            keep_idx = np.where(keep_mask)[0]
            old_to_new = {int(old): new for new, old in enumerate(keep_idx)}
            self.atom_name = np.array([str(aa.atom_name[i]) for i in keep_idx])
            self.res_name = np.array([str(aa.res_name[i]) for i in keep_idx])
            self.res_id = np.array([int(aa.res_id[i]) for i in keep_idx])
            raw = aa.bonds.as_array() if bonds_arr is None else bonds_arr
            kept_b = []
            for row in raw:
                i, j = int(row[0]), int(row[1])
                if i in old_to_new and j in old_to_new:
                    kept_b.append([old_to_new[i], old_to_new[j], int(row[2]) if len(row) > 2 else 1])
            self.bonds = _MutableBondHolder(np.array(kept_b, dtype=np.int64).reshape(-1, 3))
        else:
            self.atom_name = np.array(atom_names) if atom_names is not None else np.array([str(x) for x in aa.atom_name])
            self.res_name = np.array([str(x) for x in aa.res_name])
            self.res_id = np.array([int(x) for x in aa.res_id])
            raw = aa.bonds.as_array() if bonds_arr is None else bonds_arr
            self.bonds = _MutableBondHolder(raw)

    def __len__(self) -> int:
        return len(self.atom_name)


def run_cpu_unit_test(f4: Any, a2: Any, scratch_parent: Path) -> Dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise RuntimeError("ERR_CPU_UNIT_TEST_REQUIRES_EMPTY_CUDA_VISIBLE_DEVICES")

    # --- 1. Strict `< 1.5 A` boundary ---
    c_1499 = count_strict_lt_clashes(np.array([[0.0, 0.0, 0.0]]), np.array([[1.499, 0.0, 0.0]]), 1.5)
    c_1500 = count_strict_lt_clashes(np.array([[0.0, 0.0, 0.0]]), np.array([[1.500, 0.0, 0.0]]), 1.5)
    c_1501 = count_strict_lt_clashes(np.array([[0.0, 0.0, 0.0]]), np.array([[1.501, 0.0, 0.0]]), 1.5)
    assert (c_1499, c_1500, c_1501) == (1, 0, 0)

    # --- 2. Selector Errata v1.2 L33-39 full 1024 exhaustive + partial/null/incomplete-geom (§242.2 #5) ---
    g_ok = {"geom_complete": True, "feasible": True}
    g_bad = {"geom_complete": True, "feasible": False}
    g_inc = {"geom_complete": False, "feasible": False}

    # 2a. Exact 32 x 32 = 1024 exhaustive complete 5-slot mask check (incl. ties)
    counts_1024 = {"SELECTED_PENDING_REF_EVAL": 0, "NO_SOLUTION_ALL_5_INFEASIBLE": 0, "UNRANKABLE_NO_FINITE_RANKING_SCORE": 0}
    tie_scores = [0.7, 0.7, 0.5, 0.9, 0.9]
    for fm in range(32):
        for sm in range(32):
            gl = [g_ok if ((fm >> i) & 1) else g_bad for i in range(5)]
            cl = [{"ranking_score": tie_scores[i] if ((sm >> i) & 1) else None} for i in range(5)]
            out = select_blind_top1_strict_v3(cl, gl, executed=True, expected_n_samples=5)
            st = out["errata_v12_pre_eval_status"]
            counts_1024[st] += 1
            # Verify strict JSON serialization on every single output (zero NaN!)
            json_loads_strict(json_dumps_strict(out))
            if fm == 0:
                assert st == "NO_SOLUTION_ALL_5_INFEASIBLE" and out["binary_endpoint_pre_eval_state"] == "ZERO_NO_SOLUTION"
            elif (fm & sm) == 0:
                assert st == "UNRANKABLE_NO_FINITE_RANKING_SCORE" and out["binary_endpoint_pre_eval_state"] == "UNKNOWN"
            else:
                assert st == "SELECTED_PENDING_REF_EVAL" and out["binary_endpoint_pre_eval_state"] == "PENDING_REF_EVAL"
                exp_idx = max([i for i in range(5) if ((fm & sm) >> i) & 1], key=lambda i: (tie_scores[i], -i))
                assert out["feasible_top1_idx"] == exp_idx
    assert counts_1024 == {"SELECTED_PENDING_REF_EVAL": 781, "NO_SOLUTION_ALL_5_INFEASIBLE": 32, "UNRANKABLE_NO_FINITE_RANKING_SCORE": 211}

    # 2b. Partial slots + null score (zero TypeError, strict JSON!)
    sel_partial_null = select_blind_top1_strict_v3(
        [{"ranking_score": None}, {"ranking_score": 0.5}, {"ranking_score": float("nan")}],
        [g_ok, g_bad, g_bad],
    )
    assert sel_partial_null["errata_v12_pre_eval_status"] == "PARTIAL_CANDIDATES_MISSING"
    assert sel_partial_null["binary_endpoint_pre_eval_state"] == "UNKNOWN"
    assert sel_partial_null["ranking_scores"] == [None, 0.5, None]
    json_loads_strict(json_dumps_strict(sel_partial_null))

    # 2c. Unexecuted / 0-evaluated vs partial-geom with 5 complete raw scores preserving raw_unconstrained_top1_idx!
    sel_unexec = select_blind_top1_strict_v3(None, None, executed=False)
    assert sel_unexec["errata_v12_pre_eval_status"] == "UNEXECUTED_OR_EVAL_FAILED" and sel_unexec["binary_endpoint_pre_eval_state"] == "UNKNOWN"
    five_complete_scores = [{"ranking_score": 0.4}, {"ranking_score": 0.85}, {"ranking_score": 0.85}, {"ranking_score": 0.3}, {"ranking_score": 0.2}]
    sel_geom_part_raw5 = select_blind_top1_strict_v3(five_complete_scores, [g_ok, g_inc, g_bad, g_bad, g_bad])
    assert sel_geom_part_raw5["errata_v12_pre_eval_status"] == "PARTIAL_CANDIDATES_MISSING"
    assert sel_geom_part_raw5["raw_unconstrained_top1_idx"] == 1
    sel_geom_all0_raw5 = select_blind_top1_strict_v3(five_complete_scores, [g_inc] * 5)
    assert sel_geom_all0_raw5["errata_v12_pre_eval_status"] == "UNEXECUTED_OR_EVAL_FAILED"
    assert sel_geom_all0_raw5["raw_unconstrained_top1_idx"] == 1

    # --- 3. Independent topology completeness & Codex #1 §242.2 #1 counterexamples (NO hand-edited flags!) ---
    # 3a. Exact Codex #1 counterexample: two consecutive GLY-GLY with C-N = 4.2 A, intact vs C-N edge deleted!
    sd_gg = {"name": "gg_unit", "sequences": [{"proteinChain": {"sequence": "GG", "count": 1}}]}
    fd_gg, aa_gg, _ = SampleDictToFeatures(sd_gg, extract_features_for_tfg=False).get_feature_dict()
    topo_gg_ok = build_ccd_topology_descriptor_v3(aa_gg, fd_gg)
    assert topo_gg_ok["topology_complete"] is True and topo_gg_ok["n_cross_cn_bonds"] == 1
    # Place GLY1 near origin and GLY2 shifted so C(1)-N(2) == 4.2 A while all intra bonds == 1.4 A
    pts_gg = fd_gg["ref_pos"].numpy().astype(np.float64).copy()
    r1_mask = (fd_gg["residue_index"].numpy()[fd_gg["atom_to_token_idx"].numpy()] == 1)
    r2_mask = ~r1_mask
    c1_idx = [i for i in range(len(aa_gg)) if r1_mask[i] and str(aa_gg.atom_name[i]).strip() == "C"][0]
    n2_idx = [i for i in range(len(aa_gg)) if r2_mask[i] and str(aa_gg.atom_name[i]).strip() == "N"][0]
    # Shift residue 2 along +X so ||C1 - N2|| == 4.2 A exactly
    shift = (pts_gg[c1_idx] + np.array([4.2, 0.0, 0.0])) - pts_gg[n2_idx]
    pts_gg[r2_mask] += shift[None, :]
    res_gg_intact = audit_blind_geometry_strict_v3(pts_gg, topo_gg_ok)
    assert res_gg_intact["geom_complete"] is True and res_gg_intact["breaks_cn_gt22"] == 1 and res_gg_intact["feasible"] is False

    # Now DELETE the C-N edge from atom_array.bonds! Must fail closed as topology_complete=False!
    raw_b_gg = aa_gg.bonds.as_array()
    keep_b_no_cn = np.array([row for row in raw_b_gg if {int(row[0]), int(row[1])} != {c1_idx, n2_idx}], dtype=np.int64)
    aa_gg_nocn = _SyntheticAtomArrayProxy(aa_gg, bonds_arr=keep_b_no_cn)
    topo_gg_nocn = build_ccd_topology_descriptor_v3(aa_gg_nocn, fd_gg)
    res_gg_nocn = audit_blind_geometry_strict_v3(pts_gg, topo_gg_nocn)
    assert topo_gg_nocn["topology_complete"] is False and any("MISSING_CROSS_CN_BOND" in e for e in topo_gg_nocn["topology_errors"])
    assert res_gg_nocn["geom_complete"] is False and res_gg_nocn["feasible"] is False

    # 3b. APF + AC real Protenix features: test O3'-P deletion, intra CA-C deletion, dup atom name, missing CB atom, + ring piercing!
    sd_apf = {"name": "geom_unit", "sequences": [{"proteinChain": {"sequence": "APF", "count": 1}}, {"rnaSequence": {"sequence": "AC", "count": 1}}]}
    fd_apf, aa_apf, _ = SampleDictToFeatures(sd_apf, extract_features_for_tfg=False).get_feature_dict()
    topo_apf = build_ccd_topology_descriptor_v3(aa_apf, fd_apf)
    assert topo_apf["topology_complete"] is True and topo_apf["n_cross_cn_bonds"] == 2 and topo_apf["n_cross_op_bonds"] == 1

    # Delete O3'-P bond
    raw_b_apf = aa_apf.bonds.as_array()
    op_edge = [(i, j) for i, j, k in topo_apf["ccd_bonds"] if k == "cross_op"][0]
    aa_no_op = _SyntheticAtomArrayProxy(
        aa_apf, bonds_arr=np.array([r for r in raw_b_apf if {int(r[0]), int(r[1])} != set(op_edge)], dtype=np.int64)
    )
    topo_no_op = build_ccd_topology_descriptor_v3(aa_no_op, fd_apf)
    assert topo_no_op["topology_complete"] is False and any("MISSING_CROSS_OP_BOND" in e for e in topo_no_op["topology_errors"])

    # Delete intra-residue CA-C bond on ALA1
    n_a = topo_apf["n_atoms"]
    ala_atoms = {str(aa_apf.atom_name[i]).strip(): i for i in range(n_a) if int(aa_apf.res_id[i]) == 1 and not fd_apf["is_rna"][i]}
    aa_no_intra = _SyntheticAtomArrayProxy(
        aa_apf, bonds_arr=np.array([r for r in raw_b_apf if {int(r[0]), int(r[1])} != {ala_atoms["CA"], ala_atoms["C"]}], dtype=np.int64)
    )
    topo_no_intra = build_ccd_topology_descriptor_v3(aa_no_intra, fd_apf)
    assert topo_no_intra["topology_complete"] is False and any("MISSING_INTRA_BOND" in e for e in topo_no_intra["topology_errors"])

    # Duplicate atom name inside ALA1 (rename CB -> CA)
    dup_names = [str(x).strip() for x in aa_apf.atom_name]
    dup_names[ala_atoms["CB"]] = "CA"
    topo_dup = build_ccd_topology_descriptor_v3(_SyntheticAtomArrayProxy(aa_apf, atom_names=dup_names), fd_apf)
    assert topo_dup["topology_complete"] is False and any("DUP_ATOM_NAME" in e for e in topo_dup["topology_errors"])

    # Physically remove CB atom from ALA1 (consistent feature mask, zero hand-edited missing flag!)
    keep_mask = np.ones(n_a, dtype=bool)
    keep_mask[ala_atoms["CB"]] = False
    fd_drop_cb = {
        "atom_to_token_idx": fd_apf["atom_to_token_idx"][keep_mask],
        "asym_id": fd_apf["asym_id"],
        "residue_index": fd_apf["residue_index"],
        "is_protein": fd_apf["is_protein"][keep_mask],
        "is_rna": fd_apf["is_rna"][keep_mask],
    }
    topo_drop_cb = build_ccd_topology_descriptor_v3(_SyntheticAtomArrayProxy(aa_apf, keep_mask=keep_mask), fd_drop_cb)
    res_drop_cb = audit_blind_geometry_strict_v3(np.zeros((int(keep_mask.sum()), 3)), topo_drop_cb)
    assert topo_drop_cb["topology_complete"] is False and any("MISSING_ATOM" in e and "_CB" in e for e in topo_drop_cb["topology_errors"])
    assert res_drop_cb["geom_complete"] is False and res_drop_cb["feasible"] is False

    # Ring piercing positive controls (PHE 6-ring by N-CA/CA-C/CA-CB + PRO 5-ring by N-CA)
    phe_ring_info = [r for r in topo_apf["rings"] if ":PHE:" in r[0]][0]
    pro_ring_info = [r for r in topo_apf["rings"] if ":PRO:" in r[0]][0]

    def _test_piercing(ring_idxs: Tuple[int, ...], b_i: int, b_j: int) -> int:
        pts = np.zeros((n_a, 3), dtype=np.float64)
        for k in range(n_a):
            pts[k] = [5000.0 + 10.0 * k, 5000.0, 0.0]
        m = len(ring_idxs)
        for k, ai in enumerate(ring_idxs):
            ang = 2.0 * math.pi * k / m
            pts[ai] = [1.4 * math.cos(ang), 1.4 * math.sin(ang), 0.0]
        pts[b_i] = [0.0, 0.0, -0.7]
        pts[b_j] = [0.0, 0.0, +0.7]
        return int(audit_blind_geometry_strict_v3(pts, topo_apf)["ring_piercings"])

    p_phe_nca = _test_piercing(phe_ring_info[1], ala_atoms["N"], ala_atoms["CA"])
    p_phe_cac = _test_piercing(phe_ring_info[1], ala_atoms["CA"], ala_atoms["C"])
    p_phe_cacb = _test_piercing(phe_ring_info[1], ala_atoms["CA"], ala_atoms["CB"])
    p_pro_nca = _test_piercing(pro_ring_info[1], ala_atoms["N"], ala_atoms["CA"])
    assert (p_phe_nca, p_phe_cac, p_phe_cacb, p_pro_nca) == (1, 1, 1, 1)

    # 3c. Verify ALL 12 real blind targets pass independent topology verification on CPU & lock their topology SHAs!
    assert sha256_file(PINNED_MV_PATH) == PINNED_MV_SHA
    mv = json_loads_strict(PINNED_MV_PATH.read_text(encoding="utf-8"))
    real12_topo_shas: Dict[str, Any] = {}
    for mtgt in mv["targets"]:
        tid = mtgt["opaque_target_id"]
        seqs = [
            {"proteinChain": {"sequence": e["canonical_seq"], "count": e["ba1_copies"]}}
            if e["norm_poly_type"] == "proteinChain"
            else {"rnaSequence": {"sequence": e["canonical_seq"], "count": e["ba1_copies"]}}
            for e in mtgt["entities"]
        ]
        fd_t, aa_t, _ = SampleDictToFeatures({"name": tid.lower(), "sequences": seqs}, extract_features_for_tfg=False).get_feature_dict()
        tp_t = build_ccd_topology_descriptor_v3(aa_t, fd_t)
        assert tp_t["topology_complete"] is True and len(tp_t["topology_errors"]) == 0, f"[{tid}] Real topology failed: {tp_t['topology_errors']}"
        real12_topo_shas[tid] = {
            "topology_sha256": tp_t["topology_sha256"],
            "n_atoms": tp_t["n_atoms"],
            "n_total_ccd_bonds": tp_t["n_total_ccd_bonds"],
            "n_cross_cn": tp_t["n_cross_cn_bonds"],
            "n_cross_op": tp_t["n_cross_op_bonds"],
            "n_rings": len(tp_t["rings"]),
        }

    # --- 4. Pre-Lock L99 cumulative path length, true pre-cap clipping vs near-cap, reversal & zero plateau (§242.2 #2) ---
    # Exact analytic Cauchy step magnitude: mu * w * k * v / (1 + (v/delta)^2) with k=2, delta=4, w=1.0:
    # Solve for v such that mu=0.5 (note: test uses mu=0.63 so max force > 0.5A, AND test exact 0.499995 A!)
    # With w=1, k=2, delta=4: max(k*v/(1+(v/4)^2)) at v=4 is 4.0.
    # For mu=0.125: at v=4, raw_norm = 0.500000. At v=3.98212... wait: solve 0.125 * 2*v/(1+v^2/16) = 0.499995!
    # At v = 4 - dv: 0.5 / (1 + (dv/4)^2) -> (dv/4)^2 = 1e-5 -> dv = 4 * sqrt(1e-5) = 0.01264911 -> v = 3.98735089 -> dist = 11.4 + v = 15.38735089!
    # Let's check exact mu=0.15 so:
    #   - Step 0 (near-cap, NOT clipped!): pick v0 where 0.15 * 2*v0/(1 + v0^2/16) = 0.499995 -> 0.3*v0 = 0.499995*(1 + v0^2/16)
    #     -> 0.0312496875 v0^2 - 0.3 v0 + 0.499995 = 0 -> v0 = (0.3 - sqrt(0.09 - 4*0.0312496875*0.499995)) / (2*0.0312496875) = 2.13808...
    #   - Step 1 (TRUE pre-cap clipped!): v1 = 4.0 -> raw_norm = 0.600000 > 0.500000!
    #   - Step 2 (OPPOSITE direction, below d_low = 9.8 -> pushes outward, proving cumulative path length != final diff!): dist = 7.6619 -> v2 = 2.13808!
    #   - Step 3 (TRUE zero-energy flat-bottom plateau!): dist = 10.6 in [9.8, 11.4] -> eb == 0, ea == 0, disp == 0!
    a_q = 0.499995 / 16.0
    b_q = -0.3
    c_q = 0.499995
    v_near = (-b_q - math.sqrt(b_q * b_q - 4.0 * a_q * c_q)) / (2.0 * a_q)
    d_near_hi = 11.4 + v_near       # raw_norm = 0.499995 < 0.5 (NOT clipped, IS near-cap!)
    d_clip_hi = 11.4 + 4.0          # raw_norm = 0.600000 > 0.5 (IS clipped AND near-cap!)
    d_near_lo = 9.8 - v_near        # pushes outward by 0.499995 (reversal!)
    d_flat = 10.6                   # exact zero-energy flat-bottom plateau!

    synth_plan = {"pair_i": [0], "pair_j": [1], "weights": [1.0], "constrained_atoms_sorted": [0, 1], "n_pairs_total": 1}
    step_dists = [d_near_hi, d_clip_hi, d_near_lo, d_flat]
    step_counter = {"k": 0}

    def _dummy_base(**kwargs: Any) -> torch.Tensor:
        d = step_dists[step_counter["k"]]
        step_counter["k"] += 1
        x = torch.zeros((5, 3, 3), dtype=torch.float32)
        x[:, 1, 0] = float(d)
        x[:, 2, 0] = 50.0
        return x

    probe_u = BaseX0CaptureProbe(_dummy_base)
    wrap_u = f4.DirectX0GuidedDenoiseWrapperV3(a2, probe_u, synth_plan, mu=0.15)
    obs_u = StepwiseTraceObserver(
        wrap_u, device=torch.device("cpu"), inner_wrapper=wrap_u, base_probe=probe_u,
        adapter_v2_mod=a2, restraint_plan=synth_plan, mu=0.15,
    )
    x_dummy = torch.zeros((5, 3, 3), dtype=torch.float32)
    t_act = torch.full((5,), 50.0, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(4):
            obs_u(x_noisy=x_dummy, t_hat_noise_level=t_act)

    g_stats = obs_u.summarize_guidance_stats(expected_n_samples=5)
    w_val = validate_and_count_wrapper_steps(wrap_u.step_records, n_pairs=1, expected_n_samples=5, expected_active_steps=[0, 1, 2, 3])
    # Step 0 (0.499995, NOT clipped, IS near-cap), Step 1 (0.60, IS clipped, IS near-cap),
    # Step 2 (0.499995 reverse, NOT clipped, IS near-cap), Step 3 (0.0 plateau, NEITHER)
    assert g_stats["pre_cap_clipped_sample_steps_num_den"] == [5, 20], f"Pre-cap sample steps wrong: {g_stats}"
    assert g_stats["pre_cap_clipped_atom_events_num_den"] == [10, 40], f"Pre-cap atom events wrong: {g_stats}"
    assert g_stats["near_cap_realized_sample_steps_num_den"] == [15, 20], f"Near-cap sample steps wrong: {g_stats}"
    assert g_stats["near_cap_realized_atom_events_num_den"] == [30, 40], f"Near-cap atom events wrong: {g_stats}"
    assert abs(g_stats["pre_cap_max_proposed_disp_A"] - 0.6) < 1e-4
    # Cumulative path length per constrained atom == 0.499995 + 0.500000 + 0.499995 + 0.0 == 1.499990 A!
    assert abs(g_stats["overall_max_atom_cum_disp_A"] - 1.49999) < 2e-4, f"Cum disp wrong: {g_stats}"
    assert w_val["per_sample_strict_drop_and_zero_plateau"] == [15, 5], f"Drop+plateau wrong: {w_val}"

    # Verify empty-plan (n_pairs_total == 0) path (used by 10/12 real targets): zero activity, zero cum disp!
    empty_plan = {"pair_i": [], "pair_j": [], "weights": [], "constrained_atoms_sorted": [], "n_pairs_total": 0}
    probe_e = BaseX0CaptureProbe(lambda **kw: torch.zeros((5, 3, 3), dtype=torch.float32))
    wrap_e = f4.DirectX0GuidedDenoiseWrapperV3(a2, probe_e, empty_plan, mu=LOCKED_MU_2D)
    obs_e = StepwiseTraceObserver(
        wrap_e, device=torch.device("cpu"), inner_wrapper=wrap_e, base_probe=probe_e,
        adapter_v2_mod=a2, restraint_plan=empty_plan, mu=LOCKED_MU_2D,
    )
    with torch.no_grad():
        obs_e(x_noisy=x_dummy, t_hat_noise_level=t_act)
    w_val_e = validate_and_count_wrapper_steps(wrap_e.step_records, n_pairs=0, expected_n_samples=5, expected_active_steps=[])
    g_stats_e = obs_e.summarize_guidance_stats(expected_n_samples=5)
    assert w_val_e["active_steps"] == 0 and w_val_e["changed_steps"] == 0 and g_stats_e["overall_max_atom_cum_disp_A"] == 0.0

    # Verify truncated / NaN / negative wrapper vectors rejected BEFORE zip!
    bad_vec_caught = 0
    for bad_rec in (
        [{"step": 0, "active": True, "x0_step_max_diff": 0.1, "realized_max_disp": 0.1, "energy_before_per_sample": [1.0]*4, "energy_after_per_sample": [0.5]*5, "per_sample_max_disp": [0.1]*5}],
        [{"step": 0, "active": True, "x0_step_max_diff": 0.1, "realized_max_disp": 0.1, "energy_before_per_sample": [float("nan")]*5, "energy_after_per_sample": [0.5]*5, "per_sample_max_disp": [0.1]*5}],
        [{"step": 0, "active": True, "x0_step_max_diff": 0.1, "realized_max_disp": 0.1, "energy_before_per_sample": [-1.0]*5, "energy_after_per_sample": [0.5]*5, "per_sample_max_disp": [0.1]*5}],
    ):
        try:
            validate_and_count_wrapper_steps(bad_rec, n_pairs=1, expected_n_samples=5, expected_active_steps=[0])
        except RuntimeError:
            bad_vec_caught += 1
    assert bad_vec_caught == 3

    # --- 5. Snapshot derived keys test (non-mutating caller dict, §242.2 #4) ---
    caller_d = {"a": 1, "b": 2}
    out_d, deriv_k = snapshot_derived_feature_keys(caller_d, lambda d: (d.update({"relp": 3, "d_lm": 4}) or d))
    assert set(caller_d.keys()) == {"a", "b"} and deriv_k == ["d_lm", "relp"] and "relp" in out_d

    # --- 6. Blind-lock cross-check + u/v swap + sample-order swap + selection tamper + missing COMMIT (§242.2 #3) ---
    tmp_bl = Path(tempfile.mkdtemp(prefix=".g3v3_bl_unit_", dir=str(scratch_parent)))
    try:
        tid_u = "T99"
        n_at_u = 4
        tsha_u = "a" * 64
        arms_pt = {}
        arms_js = {}
        for ai, ak in enumerate(EXECUTED_ARMS_ORDER):
            arms_pt[ak] = {}
            arms_js[ak] = {"execution_status": "EXECUTED", "sets": {}}
            for si, sk in enumerate(("u", "v")):
                t_c = torch.arange(5 * n_at_u * 3, dtype=torch.float32).reshape(5, n_at_u, 3) + float(ai * 100 + si * 10)
                arms_pt[ak][sk] = t_c
                cf_l = [{"ranking_score": 0.1 * (i + 1) + 0.01 * si} for i in range(5)]
                gm_l = [{"geom_complete": True, "feasible": (i % 2 == 0), "topology_sha256": tsha_u} for i in range(5)]
                arms_js[ak]["sets"][sk] = {
                    "coords_sha256": sha256_tensor(t_c),
                    "per_sample_coords_sha256": [sha256_tensor(t_c[i]) for i in range(5)],
                    "confidence": cf_l,
                    "geometry": gm_l,
                    "blind_selection": select_blind_top1_strict_v3(cf_l, gm_l, executed=True, expected_n_samples=5),
                }
        for ak in UNAVAIL_ARMS_ORDER:
            arms_js[ak] = {"execution_status": "NOT_EXECUTED_CONTROL_UNAVAILABLE", "sets": {"u": {}, "v": {}}}
        pt_p0 = {"opaque_target_id": tid_u, "n_atoms": n_at_u, "arms": arms_pt}
        js_p0 = {"opaque_target_id": tid_u, "n_atoms": n_at_u, "topology_summary": {"topology_sha256": tsha_u}, "arms": arms_js}

        # 6a. Positive publish + commit + admit
        pub = stage_and_publish_target_atomically(tmp_bl / tid_u, tid_u, pt_p0, copy.deepcopy(js_p0), expected_n_atoms=n_at_u, expected_topology_sha256=tsha_u)
        adm = verify_and_admit_committed_target(tmp_bl, tid_u, expected_n_atoms=n_at_u, expected_topology_sha256=tsha_u)
        assert adm["commit_marker_sha256"] == pub["commit_sha256"]

        # 6b. Exact Codex #1 counterexample: swap u/v in .pt without changing JSON!
        pt_swap_uv = copy.deepcopy(pt_p0)
        pt_swap_uv["arms"]["M0_OFF"]["u"], pt_swap_uv["arms"]["M0_OFF"]["v"] = pt_swap_uv["arms"]["M0_OFF"]["v"], pt_swap_uv["arms"]["M0_OFF"]["u"]
        swap_uv_caught = False
        try:
            stage_and_publish_target_atomically(tmp_bl / "T98", "T98", {**pt_swap_uv, "opaque_target_id": "T98"}, {**copy.deepcopy(js_p0), "opaque_target_id": "T98"}, expected_n_atoms=n_at_u, expected_topology_sha256=tsha_u)
        except RuntimeError as e:
            swap_uv_caught = ("ERR_GROUP_COORDS_SHA_MISMATCH" in str(e))
        assert swap_uv_caught, "u/v swap in .pt was NOT caught!"

        # 6c. Swap sample 0 and sample 1 inside M0_OFF/u in .pt (with updated group SHA? No, test sample-slot check too!)
        pt_swap_s = copy.deepcopy(pt_p0)
        t_sw = pt_swap_s["arms"]["M0_OFF"]["u"].clone()
        t_sw[0], t_sw[1] = t_sw[1].clone(), t_sw[0].clone()
        pt_swap_s["arms"]["M0_OFF"]["u"] = t_sw
        js_swap_s = copy.deepcopy(js_p0)
        # Even if attacker updates group SHA to match swapped tensor, per_sample_coords_sha256 MUST still catch slot swap!
        js_swap_s["arms"]["M0_OFF"]["sets"]["u"]["coords_sha256"] = sha256_tensor(t_sw)
        slot_swap_caught = False
        try:
            stage_and_publish_target_atomically(tmp_bl / "T97", "T97", {**pt_swap_s, "opaque_target_id": "T97"}, {**js_swap_s, "opaque_target_id": "T97"}, expected_n_atoms=n_at_u, expected_topology_sha256=tsha_u)
        except RuntimeError as e:
            slot_swap_caught = ("ERR_SAMPLE_SLOT_ORDER_SHA_MISMATCH" in str(e))
        assert slot_swap_caught, "Sample slot permutation was NOT caught!"

        # 6d. Tamper blind_selection in JSON -> MUST reject!
        js_tamp = copy.deepcopy(js_p0)
        js_tamp["arms"]["M0_OFF"]["sets"]["u"]["blind_selection"]["feasible_top1_idx"] = 0
        sel_tamp_caught = False
        try:
            stage_and_publish_target_atomically(tmp_bl / "T96", "T96", {**pt_p0, "opaque_target_id": "T96"}, {**js_tamp, "opaque_target_id": "T96"}, expected_n_atoms=n_at_u, expected_topology_sha256=tsha_u)
        except RuntimeError as e:
            sel_tamp_caught = ("ERR_SELECTION_CONSISTENCY_MISMATCH" in str(e))
        assert sel_tamp_caught, "Tampered selection was NOT caught!"

        # 6e. Missing COMMIT marker (simulating crash between .pt and .json links) -> master admit MUST reject!
        (tmp_bl / tid_u / f"COMMIT_{tid_u}.json").unlink()
        missing_cm_caught = False
        try:
            verify_and_admit_committed_target(tmp_bl, tid_u, expected_n_atoms=n_at_u, expected_topology_sha256=tsha_u)
        except RuntimeError as e:
            missing_cm_caught = ("ERR_MISSING_TARGET_COMMIT_MARKER" in str(e))
        assert missing_cm_caught, "Missing COMMIT marker was NOT caught!"
    finally:
        shutil.rmtree(tmp_bl, ignore_errors=True)

    return {
        "schema": "phase5_card5_gate3_v3_cpu_unit_test",
        "strict_lt15_boundary_1499_1500_1501": [c_1499, c_1500, c_1501],
        "selector_errata_v12": {
            "exhaustive_1024_counts": counts_1024,
            "partial_with_null_status": sel_partial_null["errata_v12_pre_eval_status"],
            "unexecuted_status": sel_unexec["errata_v12_pre_eval_status"],
            "geom_partial_with_5_raw_scores": [sel_geom_part_raw5["errata_v12_pre_eval_status"], sel_geom_part_raw5["raw_unconstrained_top1_idx"]],
            "geom_zero_with_5_raw_scores": [sel_geom_all0_raw5["errata_v12_pre_eval_status"], sel_geom_all0_raw5["raw_unconstrained_top1_idx"]],
        },
        "topology_guards_v3": {
            "gly_gly_4p2A_intact_breaks_cn_and_infeasible": [res_gg_intact["geom_complete"], res_gg_intact["breaks_cn_gt22"], res_gg_intact["feasible"]],
            "gly_gly_deleted_cn_fails_closed": [topo_gg_nocn["topology_complete"], res_gg_nocn["geom_complete"], res_gg_nocn["feasible"]],
            "rna_deleted_op_fails_closed": (not topo_no_op["topology_complete"]),
            "prot_deleted_intra_cac_fails_closed": (not topo_no_intra["topology_complete"]),
            "dup_atom_name_fails_closed": (not topo_dup["topology_complete"]),
            "physically_missing_cb_fails_closed": [topo_drop_cb["topology_complete"], res_drop_cb["geom_complete"], res_drop_cb["feasible"]],
            "ring_piercing_phe_nca_cac_cacb_pro_nca": [p_phe_nca, p_phe_cac, p_phe_cacb, p_pro_nca],
            "real12_blind_targets_all_topology_complete": len(real12_topo_shas) == 12,
            "real12_topology_digests": real12_topo_shas,
        },
        "guidance_cum_and_precap_guards_v3": {
            "pre_cap_clipped_sample_steps_num_den": g_stats["pre_cap_clipped_sample_steps_num_den"],
            "pre_cap_clipped_atom_events_num_den": g_stats["pre_cap_clipped_atom_events_num_den"],
            "near_cap_realized_sample_steps_num_den": g_stats["near_cap_realized_sample_steps_num_den"],
            "near_cap_realized_atom_events_num_den": g_stats["near_cap_realized_atom_events_num_den"],
            "pre_cap_max_proposed_disp_A": g_stats["pre_cap_max_proposed_disp_A"],
            "overall_max_atom_cum_disp_A": g_stats["overall_max_atom_cum_disp_A"],
            "per_sample_strict_drop_and_zero_plateau": w_val["per_sample_strict_drop_and_zero_plateau"],
            "empty_plan_zero_activity_verified": (w_val_e["active_steps"] == 0 and g_stats_e["overall_max_atom_cum_disp_A"] == 0.0),
            "malformed_wrapper_vectors_caught": bad_vec_caught,
        },
        "derived_key_snapshot_non_mutating": True,
        "blind_lock_crosscheck_guards_v3": {
            "positive_commit_admitted": True,
            "uv_swap_in_pt_rejected": swap_uv_caught,
            "sample_slot_order_swap_rejected": slot_swap_caught,
            "selection_tamper_rejected": sel_tamp_caught,
            "missing_commit_marker_rejected": missing_cm_caught,
        },
        "ALL_CPU_UNIT_TESTS_V3_PASS": True,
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
) -> Tuple[int, str]:
    """Per-target isolated scope; writes & verifies `.pt` + `.json` + `COMMIT_{tid}.json`, returning
    `(n_atoms, topology_sha256)` so master ledger independently re-reads via `verify_and_admit_committed_target`."""
    t_t0 = time.perf_counter()
    tid = mtgt["opaque_target_id"]
    plan = srec["c1_restraint_plan"]
    b2d = rrec["expected_2d_bundle"]
    m1_st = rrec["nhmmer_accounting"]["search_status"]

    pp, pu, ra = resolve_and_verify_target_msa_paths(tid, rrec, prot_idx)
    f_m0, aa_m0, tok_r = build_blind_features(tid, mtgt["entities"], pp, pu, ra, use_rna_msa=False, base_feat_m0=None)
    f_m1, _, _ = build_blind_features(tid, mtgt["entities"], pp, pu, ra, use_rna_msa=True, base_feat_m0=f_m0)
    me0, me1, entry_audit = verify_and_prepare_model_entry(tid, f_m0, f_m1, aa_m0, supp_rec, plan)
    topo = build_ccd_topology_descriptor_v3(aa_m0, f_m0)
    assert topo["topology_complete"] is True, f"[{tid}] Incomplete CCD topology: {topo['topology_errors']}"
    tok_is_prot = ~tok_r

    print(
        f"\n=== [{tid} ({t_idx}/12)] tok={len(tok_r)} atoms={len(aa_m0)} bonds={topo['n_total_ccd_bonds']} "
        f"rings={len(topo['rings'])} topo={topo['topology_sha256'][:10]} m1={m1_st} seq2d={b2d['seq2d_arm_status']}({plan['n_pairs_total']}) ===",
        flush=True,
    )

    tr0 = run_trunk_deterministic(v2, cfg, me0, tok_is_prot, device, replay_tape=None)
    tr1 = run_trunk_deterministic(v2, cfg, me1, tok_is_prot, device, replay_tape=tr0["tape"])
    assert tr0["derived_feature_keys"] == tr1["derived_feature_keys"]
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
                    base_probe = None
                else:
                    base_probe = BaseX0CaptureProbe(v2.diffusion_module)
                    wrapper = f4.DirectX0GuidedDenoiseWrapperV3(a2, base_probe, plan, mu=LOCKED_MU_2D)
                    dn = wrapper
                res = run_diffusion_and_confidence(
                    v2, cfg, tr, dn, seed=sd, device=device,
                    inner_wrapper=wrapper, base_probe=base_probe,
                    adapter_v2_mod=a2, restraint_plan=plan, mu=LOCKED_MU_2D,
                    run_confidence=True,
                )
                geoms = [audit_blind_geometry_strict_v3(res["x_cpu"][s].numpy(), topo) for s in range(5)]
                sel = select_blind_top1_strict_v3(res["confidence"], geoms, executed=True, expected_n_samples=5)

                # Cross-row M1 vs M0 RNG projection & RAW_ZERO_HITS exact final parity (§242.2 #4)
                if row_name == "M1":
                    m0_peer = arms_lock[f"M0_{col_name}"]["sets"][s_tag]
                    assert res["step_rng_trace_sha256"] == m0_peer["step_rng_trace_sha256"], f"[{tid}] M1 vs M0 step RNG diverged!"
                    assert res["pre_cpu_rng_sha256"] == m0_peer["pre_cpu_rng_sha256"]
                    assert res["pre_cuda_rng_sha256"] == m0_peer["pre_cuda_rng_sha256"]
                    assert res["post_cpu_rng_sha256"] == m0_peer["post_cpu_rng_sha256"]
                    assert res["post_cuda_rng_sha256"] == m0_peer["post_cuda_rng_sha256"]
                    if m1_st == "RAW_ZERO_HITS":
                        assert res["coords_sha256"] == m0_peer["coords_sha256"], f"[{tid}] RAW_ZERO_HITS M1 vs M0 coords drift!"
                        assert res["step_trace_sha256"] == m0_peer["step_trace_sha256"]
                        assert res["confidence_tensor_shas"] == m0_peer["confidence_tensor_shas"]

                wrap_meta: Dict[str, Any] = {"wrapped": wrapper is not None}
                if wrapper is not None:
                    assert wrapper.non_constrained_max_disp == 0.0
                    off_set = arms_lock[f"{row_name}_OFF"]["sets"][s_tag]
                    assert res["step_rng_trace_sha256"] == off_set["step_rng_trace_sha256"]
                    assert res["pre_cpu_rng_sha256"] == off_set["pre_cpu_rng_sha256"]
                    assert res["pre_cuda_rng_sha256"] == off_set["pre_cuda_rng_sha256"]
                    assert res["post_cpu_rng_sha256"] == off_set["post_cpu_rng_sha256"]
                    assert res["post_cuda_rng_sha256"] == off_set["post_cuda_rng_sha256"]

                    w_val = validate_and_count_wrapper_steps(
                        wrapper.step_records,
                        n_pairs=plan["n_pairs_total"],
                        expected_n_samples=5,
                        expected_active_steps=list(range(90, 160)) if plan["n_pairs_total"] > 0 else [],
                    )
                    if plan["n_pairs_total"] == 0:
                        assert res["coords_sha256"] == off_set["coords_sha256"]
                        assert res["step_trace_sha256"] == off_set["step_trace_sha256"]
                        assert res["confidence_tensor_shas"] == off_set["confidence_tensor_shas"]
                    g_stats = res["step_observer"].summarize_guidance_stats(expected_n_samples=5)
                    wrap_meta.update({
                        "n_pairs": plan["n_pairs_total"],
                        "non_constrained_max_disp_A": wrapper.non_constrained_max_disp,
                        "cross_arm_step_rng_identical_vs_off": True,
                        **w_val,
                        **g_stats,
                    })

                arm_c[s_tag] = res["x_cpu"]
                arm_sets[s_tag] = {
                    "seed": sd,
                    "coords_sha256": res["coords_sha256"],
                    "per_sample_coords_sha256": res["per_sample_coords_sha256"],
                    "step_trace_sha256": res["step_trace_sha256"],
                    "step_rng_trace_sha256": res["step_rng_trace_sha256"],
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
                f"  [{tid} {arm_name:8s}] u: {u_s['errata_v12_pre_eval_status']}({u_s['feasible_top1_idx']}, raw={u_s['raw_unconstrained_top1_idx']}, {u_s['n_feasible_of_5']}/5) "
                f"| v: {v_s['errata_v12_pre_eval_status']}({v_s['feasible_top1_idx']}, raw={v_s['raw_unconstrained_top1_idx']}, {v_s['n_feasible_of_5']}/5)",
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
        "topology_sha256": topo["topology_sha256"],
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
        "topology_summary": topology_public_summary(topo),
        "m1_search_status": m1_st,
        "seq2d_availability_status": b2d["seq2d_arm_status"],
        "shuffled2d_availability_status": b2d["shuffled2d_arm_status"],
        "n_c1_pairs": plan["n_pairs_total"],
        "model_entry_audit": entry_audit,
        "m0_derived_trunk_feature_keys": tr0["derived_feature_keys"],
        "m1_derived_trunk_feature_keys": tr1["derived_feature_keys"],
        "msa_row_sampling_policy": LOCKED_MSA_ROW_SAMPLING_POLICY,
        "msa_observed_cutoffs_m0": tr0["msa_observed_cutoffs"],
        "msa_observed_cutoffs_m1": tr1["msa_observed_cutoffs"],
        "msa_rows_per_cycle": tr0["msa_rows_per_cycle"],
        "msa_10cycle_tape_sha256": tr0["tape"].tape_sha256(),
        "m0_m1_post_subsample_prot_msa_identical": (tr0["tape"].post_subsample_prot_msa_shas == tr1["tape"].post_subsample_prot_msa_shas),
        "m0_m1_post_subsample_prot_deletion_value_identical": (tr0["tape"].post_subsample_prot_del_val_shas == tr1["tape"].post_subsample_prot_del_val_shas),
        "m0_m1_post_subsample_prot_has_deletion_identical": (tr0["tape"].post_subsample_prot_has_del_shas == tr1["tape"].post_subsample_prot_has_del_shas),
        "m0_trunk_s": tr0["trunk_s"],
        "m1_trunk_s": tr1["trunk_s"],
        "m0_vram_trunk": tr0["vram_trunk"],
        "m1_vram_trunk": tr1["vram_trunk"],
        "m1_vs_m0_trunk_zz_max_abs_diff": round(zz_diff, 6),
        "m1_vs_m0_trunk_ss_max_abs_diff": round(ss_diff, 6),
        "m0_m1_cross_row_u_step_rng_identical": (arms_lock["M0_OFF"]["sets"]["u"]["step_rng_trace_sha256"] == arms_lock["M1_OFF"]["sets"]["u"]["step_rng_trace_sha256"]),
        "m0_m1_cross_row_v_step_rng_identical": (arms_lock["M0_OFF"]["sets"]["v"]["step_rng_trace_sha256"] == arms_lock["M1_OFF"]["sets"]["v"]["step_rng_trace_sha256"]),
        "target_wall_s": round(time.perf_counter() - t_t0, 2),
        "arms": arms_lock,
    }
    stage_and_publish_target_atomically(
        out_dir / tid, tid, pt_payload, t_rec,
        expected_n_atoms=int(len(aa_m0)), expected_topology_sha256=topo["topology_sha256"],
    )
    return int(len(aa_m0)), topo["topology_sha256"]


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
        u_rep = run_cpu_unit_test(f4, a2, out_dir)
        u_p = out_dir / "gate3_v3_cpu_unit_test_nobody.json"
        u_sha = write_json_strict_atomic(u_p, u_rep)
        print(f"GATE3_V3_CPU_UNIT_OK sha256={u_sha}")
        return

    assert sha256_file(PINNED_MV_PATH) == PINNED_MV_SHA
    assert sha256_file(PINNED_RNA_PATH) == PINNED_RNA_SHA
    assert sha256_file(PINNED_PROT_INDEX) == PINNED_PROT_INDEX_SHA
    assert sha256_file(PINNED_6ARM_PATH) == PINNED_6ARM_SHA
    assert sha256_file(PINNED_SUPP_FULL_PATH) == PINNED_SUPP_FULL_SHA

    mv = json_loads_strict(PINNED_MV_PATH.read_text(encoding="utf-8"))
    rna_idx = json_loads_strict(PINNED_RNA_PATH.read_text(encoding="utf-8"))
    prot_idx = json_loads_strict(PINNED_PROT_INDEX.read_text(encoding="utf-8"))
    six_idx = json_loads_strict(PINNED_6ARM_PATH.read_text(encoding="utf-8"))
    supp_idx = json_loads_strict(PINNED_SUPP_FULL_PATH.read_text(encoding="utf-8"))
    assert mv["contains_source_pdb_ids_or_dates"] is False

    rna_by_tid = {t["opaque_target_id"]: t for t in rna_idx["targets"]}
    six_by_tid = {t["opaque_target_id"]: t for t in six_idx["targets"]}
    supp_by_tid = {t["opaque_target_id"]: t for t in supp_idx["targets"]}

    device = torch.device("cuda:0")
    v2, cfg = build_raw_protenix_v2_host(device)
    print(f"[Gate3 v3 {args.mode}] Raw protenix-v2.pt sha={PINNED_BASE_CKPT_SHA[:12]} GPU={torch.cuda.get_device_name(0)}", flush=True)

    if args.mode == "parity_pilot":
        mtgt = [t for t in mv["targets"] if t["opaque_target_id"] == "T09"][0]
        tid = "T09"
        rrec, srec, supp_rec = rna_by_tid[tid], six_by_tid[tid], supp_by_tid[tid]
        plan = srec["c1_restraint_plan"]
        pp, pu, ra = resolve_and_verify_target_msa_paths(tid, rrec, prot_idx)

        f_m0, aa_m0, tok_r = build_blind_features(tid, mtgt["entities"], pp, pu, ra, use_rna_msa=False, base_feat_m0=None)
        f_m1, _, _ = build_blind_features(tid, mtgt["entities"], pp, pu, ra, use_rna_msa=True, base_feat_m0=f_m0)
        me0, me1, entry_audit = verify_and_prepare_model_entry(tid, f_m0, f_m1, aa_m0, supp_rec, plan)
        topo = build_ccd_topology_descriptor_v3(aa_m0, f_m0)
        assert topo["topology_complete"] is True

        tr0 = run_trunk_deterministic(v2, cfg, me0, ~tok_r, device, replay_tape=None)
        tr1 = run_trunk_deterministic(v2, cfg, me1, ~tok_r, device, replay_tape=tr0["tape"])
        zz_diff = float((tr1["zz"] - tr0["zz"]).abs().max().item())
        ss_diff = float((tr1["ss"] - tr0["ss"]).abs().max().item())
        assert zz_diff > 1e-4 and ss_diff > 1e-4

        sd = seed_for(9, "u")
        res_raw = run_diffusion_and_confidence(v2, cfg, tr0, v2.diffusion_module, seed=sd, device=device, run_confidence=True)
        bp0 = BaseX0CaptureProbe(v2.diffusion_module)
        w_mu0 = f4.DirectX0GuidedDenoiseWrapperV3(a2, bp0, plan, mu=0.0)
        res_mu0 = run_diffusion_and_confidence(v2, cfg, tr0, w_mu0, seed=sd, device=device, inner_wrapper=w_mu0, base_probe=bp0, adapter_v2_mod=a2, restraint_plan=plan, mu=0.0, run_confidence=True)
        bp1 = BaseX0CaptureProbe(v2.diffusion_module)
        w_mu1 = f4.DirectX0GuidedDenoiseWrapperV3(a2, bp1, plan, mu=LOCKED_MU_2D)
        res_mu1 = run_diffusion_and_confidence(v2, cfg, tr0, w_mu1, seed=sd, device=device, inner_wrapper=w_mu1, base_probe=bp1, adapter_v2_mod=a2, restraint_plan=plan, mu=LOCKED_MU_2D, run_confidence=True)

        assert res_raw["step_observer"].trace == res_mu0["step_observer"].trace
        assert res_raw["step_trace_sha256"] == res_mu0["step_trace_sha256"]
        assert res_raw["coords_sha256"] == res_mu0["coords_sha256"]
        assert res_raw["confidence_tensor_shas"] == res_mu0["confidence_tensor_shas"]
        assert res_raw["step_rng_trace_sha256"] == res_mu0["step_rng_trace_sha256"] == res_mu1["step_rng_trace_sha256"]

        w_val = validate_and_count_wrapper_steps(w_mu1.step_records, n_pairs=plan["n_pairs_total"], expected_n_samples=5, expected_active_steps=list(range(90, 160)))
        g_stats = res_mu1["step_observer"].summarize_guidance_stats(expected_n_samples=5)
        diff_vec = res_raw["x_cpu"] - res_mu1["x_cpu"]
        geom_raw = [audit_blind_geometry_strict_v3(res_raw["x_cpu"][s].numpy(), topo) for s in range(5)]
        geom_mu1 = [audit_blind_geometry_strict_v3(res_mu1["x_cpu"][s].numpy(), topo) for s in range(5)]

        pilot_rep = {
            "schema": "phase5_card5_gate3_h800_parity_pilot_v3",
            "evaluation_state": "NOT_YET_EXECUTED",
            "gpu_name": torch.cuda.get_device_name(0),
            "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
            "opaque_target_id": tid,
            "topology_summary": topology_public_summary(topo),
            "model_entry_audit": entry_audit,
            "m0_derived_trunk_feature_keys": tr0["derived_feature_keys"],
            "m1_derived_trunk_feature_keys": tr1["derived_feature_keys"],
            "msa_observed_cutoffs_m0": tr0["msa_observed_cutoffs"],
            "msa_observed_cutoffs_m1": tr1["msa_observed_cutoffs"],
            "m0_m1_post_subsample_prot_msa_identical": (tr0["tape"].post_subsample_prot_msa_shas == tr1["tape"].post_subsample_prot_msa_shas),
            "m0_m1_post_subsample_prot_deletion_value_identical": (tr0["tape"].post_subsample_prot_del_val_shas == tr1["tape"].post_subsample_prot_del_val_shas),
            "m0_m1_post_subsample_prot_has_deletion_identical": (tr0["tape"].post_subsample_prot_has_del_shas == tr1["tape"].post_subsample_prot_has_del_shas),
            "off_vs_mu0_200step_exact_parity": 200,
            "off_vs_mu0_coords_sha256": res_raw["coords_sha256"],
            "mu01_coords_sha256": res_mu1["coords_sha256"],
            "step_rng_trace_sha256_all_equal": res_raw["step_rng_trace_sha256"],
            "off_vs_mu01_max_coord_component_diff_A": round(float(diff_vec.abs().max().item()), 6),
            "off_vs_mu01_max_atom_euclid_diff_A": round(float(torch.linalg.norm(diff_vec, dim=-1).max().item()), 6),
            "mu01_wrapper_validation": w_val,
            "mu01_guidance_cum_and_precap_stats": g_stats,
            "pilot_blind_top1_raw_off": select_blind_top1_strict_v3(res_raw["confidence"], geom_raw, executed=True),
            "pilot_blind_top1_seq2d_mu01": select_blind_top1_strict_v3(res_mu1["confidence"], geom_mu1, executed=True),
            "total_wall_s": round(time.perf_counter() - t_all0, 3),
            "H800_PARITY_PILOT_V3_PASS": True,
        }
        p_out = out_dir / "gate3_h800_parity_pilot_T09_v3_nobody.json"
        sha_out = write_json_strict_atomic(p_out, pilot_rep)
        print(f"GATE3_H800_PARITY_PILOT_V3_OK sha={sha_out} wall={pilot_rep['total_wall_s']}s", flush=True)
        return

    # MODE 3: FULL 12-TARGET BLIND C5-1 (480 EXECUTED + 240 UNAVAIL; STRICTLY x_raw ONLY!)
    master_lock: Dict[str, Any] = {
        "schema": "phase5_card5_gate3_c5_1_blind_lock_v3",
        "evaluation_state": "NOT_YET_EXECUTED",
        "contains_source_pdb_ids_or_dates": False,
        "localrel_included_in_3b": False,
        "gpu_name": torch.cuda.get_device_name(0),
        "base_ckpt_sha256": PINNED_BASE_CKPT_SHA,
        "locked_mu_2d": LOCKED_MU_2D,
        "msa_row_sampling_policy": LOCKED_MSA_ROW_SAMPLING_POLICY,
        "expected_msa_cutoff": LOCKED_EXPECTED_MSA_CUTOFF,
        "planned_total_slots": 720,
        "executed_slots": 0,
        "unavailable_control_slots": 0,
        "targets": {},
    }

    committed_meta: List[Tuple[str, int, str]] = []
    for t_idx, mtgt in enumerate(mv["targets"], start=1):
        tid = mtgt["opaque_target_id"]
        n_at, t_sha = run_single_target_full_c5_1(
            t_idx=t_idx, mtgt=mtgt, rrec=rna_by_tid[tid], srec=six_by_tid[tid],
            supp_rec=supp_by_tid[tid], prot_idx=prot_idx, v2=v2, cfg=cfg,
            f4=f4, a2=a2, device=device, out_dir=out_dir,
        )
        committed_meta.append((tid, n_at, t_sha))
        gc.collect()
        torch.cuda.empty_cache()

    # Master admission pass: independently re-verify EVERY target from COMMIT_{tid}.json + .pt + .json on disk!
    for tid, n_at, t_sha in committed_meta:
        admitted_rec = verify_and_admit_committed_target(
            out_dir, tid, expected_n_atoms=n_at, expected_topology_sha256=t_sha
        )
        master_lock["targets"][tid] = admitted_rec
        master_lock["executed_slots"] += 40
        master_lock["unavailable_control_slots"] += 20

    assert len(master_lock["targets"]) == 12
    assert master_lock["executed_slots"] == 480 and master_lock["unavailable_control_slots"] == 240
    master_lock["total_wall_s"] = round(time.perf_counter() - t_all0, 2)
    m_p = out_dir / "gate3_c5_1_blind_lock_v3_nobody.json"
    m_sha = write_json_strict_atomic(m_p, master_lock)
    print(
        f"\nGATE3_FULL_C5_1_BLIND_LOCK_V3_OK sha={m_sha} executed={master_lock['executed_slots']} "
        f"unavail={master_lock['unavailable_control_slots']} wall={master_lock['total_wall_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
