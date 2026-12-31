#!/usr/bin/env python3
"""Phase 5 Card #4 Stage-1 Sub-Stage 1B Case-2 v1:
Deterministic Opaque Restraint Packet Constructor & Reference Eligibility Auditor
(Standalone Case-2 Comparison-Scoped Masks M3/R_W/M4 after Case-1 ELIGIBILITY_STOP per Codex #1 §184; ZERO GPU, ZERO weights, ZERO network, ZERO predicted hits).

Governing Documents (Precedence: 1B Errata v1.2 > 1B Addendum v1.1 > 1B Pre-Lock v1 > 1A Closure v1 > Errata v1.2 > Addendum v1.1 > Pre-Lock v1):
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md            (a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md (185a50462eb88109404765caebd653c6e15fee06e054610e0bf6de6af41cd7b7)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ERRATA_v1.2.md   (2d07f51734bb636323814c0e7a4723b3fd2c359f84fa9bd58921443501546473)
- PHASE5_CARD4_STAGE1A_CLOSURE_NOTE_v1.md                (92c86688607643fc61bc8a310ac1aebc83576b8c1c1951a27c0f3c0cd6a8761d)
- PHASE5_CARD4_STAGE1B_PACKET_PRELOCK_v1.md              (5ac7a4e646183bb3cfebfa1001b8478b9a41a77eb5320ca52b5c7de34240913a)
- PHASE5_CARD4_STAGE1B_PACKET_PRELOCK_ADDENDUM_v1.1.md   (aa7da3690b47adae655a50d02bcaf156960e93889fbd7a153589cfe9d34f087f)
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

# === PRE-IMPORT HARD GUARDS ===
if not __debug__:
    raise RuntimeError("STAGE1B_ASSERTION_FAILED: Running with python -O is forbidden")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("STAGE1B_ASSERTION_FAILED: CUDA_VISIBLE_DEVICES must be empty string ''")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_STAGE1B")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_STAGE1B")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import gemmi  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C4_DIR = ROOT / "RFM_rnp_exec" / "phase5_card4_zero_vjp_guidance"
LOCKED_REAL_OUT_ROOT = C4_DIR / "stage1b_real_v2"
REFS_ASM1_DIR = ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "track_0a_msa" / "refs_asm1"
BLIND_MANIFEST_PATH = ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "blind_workspace" / "blind_inputs_manifest_v2.json"

GOVERNING_SHAS: Dict[str, str] = {
    "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md": "a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2",
    "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md": "185a50462eb88109404765caebd653c6e15fee06e054610e0bf6de6af41cd7b7",
    "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ERRATA_v1.2.md": "2d07f51734bb636323814c0e7a4723b3fd2c359f84fa9bd58921443501546473",
    "PHASE5_CARD4_STAGE1A_CLOSURE_NOTE_v1.md": "92c86688607643fc61bc8a310ac1aebc83576b8c1c1951a27c0f3c0cd6a8761d",
    "PHASE5_CARD4_STAGE1B_PACKET_PRELOCK_v1.md": "5ac7a4e646183bb3cfebfa1001b8478b9a41a77eb5320ca52b5c7de34240913a",
    "PHASE5_CARD4_STAGE1B_PACKET_PRELOCK_ADDENDUM_v1.1.md": "aa7da3690b47adae655a50d02bcaf156960e93889fbd7a153589cfe9d34f087f",
    "PHASE5_CARD4_STAGE1B_PACKET_PRELOCK_ERRATA_v1.2.md": "838ee3c6b83deb9fd997c79a6f0584af16b01cad746bf0e169de2d4174423856",
    "PHASE5_CARD4_STAGE1B_PACKET_PRELOCK_ERRATA_v1.3.md": "5fdb446258cf0dc2be2045ee340a75647bfbc9e43d59c12e8dc68000ec30f267",
    "PHASE5_CARD4_STAGE1B_CASE2_MASK_PRELOCK_v1.md": "93b1281fb82261365fb4d37a7c43b4a12e7045fbce4094da8c2f7dd8de0d448e",
}

BLIND_MANIFEST_SIZE = 18636
BLIND_MANIFEST_SHA256 = "1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac"

AUTHORIZED_REAL_REFS: Dict[str, Dict[str, Any]] = {
    "9ZIF": {
        "cif_path": REFS_ASM1_DIR / "9ZIF-assembly1.cif.gz",
        "size_bytes": 239732,
        "sha256": "6340cb0c09c0c0eb7a0bf776ccb1d550f3cd33bd2e4a8a22a4dc742157fa3631",
        "expected_entities": [
            {"entity_type": "rnaSequence", "count": 1, "length": 417, "seq_sha256": "426faa79f76f3831a12197d1f537f3610be8b5813983811c72a7bcf8bd0e893a"},
            {"entity_type": "proteinChain", "count": 1, "length": 116, "seq_sha256": "26cfeb4e23845ff5f7d59176551852fbb37a6ec622a122b212ec7a58b8d579f0"},
        ],
    },
    "9N9C": {
        "cif_path": REFS_ASM1_DIR / "9N9C-assembly1.cif.gz",
        "size_bytes": 189882,
        "sha256": "d9f51416322c511b030a5fe3e985a3dcf55f78d78a85338f6390af0195738e0f",
        "expected_entities": [
            {"entity_type": "proteinChain", "count": 2, "length": 365, "seq_sha256": "6fdc57cef749870bf580e7db68104be4c2d3a44a5a7000c00905ca936d419753"},
            {"entity_type": "rnaSequence", "count": 1, "length": 93, "seq_sha256": "7cfa2e16028a0d521f9a4e4ad77eeb77ef9fa021545f3660e1d85aa3af7426d5"},
        ],
    },
}

AA3_TO_1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
RNA3_TO_1: Dict[str, str] = {
    "A": "A", "U": "U", "G": "G", "C": "C",
    "ADE": "A", "URA": "U", "GUA": "G", "CYT": "C",
}
CANONICAL_PROT_3 = set(AA3_TO_1.keys())
CANONICAL_RNA_3 = set(RNA3_TO_1.keys())

NATIVE_CONTACT_CUTOFF_A = 5.0
BUILD_CENTROID_CUTOFF_A = 12.0
DECOY_MIN_DIST_A = 30.0
RESTRAINT_DMAX_A = 12.0
K_RESTRAINTS = 5
N_PACKETS = 2
MIN_KEPT_PM2 = 15
MIN_KEPT_PM4 = 10
LOW_SUPPORT_IFACE_THRESH = 5
TIE_EPS = 1e-12

DERANGEMENTS_5: Tuple[Tuple[int, ...], ...] = tuple(
    p for p in itertools.permutations(range(5)) if all(p[i] != i for i in range(5))
)
assert len(DERANGEMENTS_5) == 44

FORBIDDEN_BLIND_TOKENS: Tuple[str, ...] = (
    "clean", "contam20", "permnull", "mismatch_w", "pkt_01", "pkt_02",
    "refs_asm1", "native_dist", "kept_pm2", "kept_pm4", "denom",
    "6340cb0c", "d9f51416", "accidental", "decoy", "asym_id",
    "assembly1", "cif.gz", "coord",
)

ALLOWED_BLIND_TOP_KEYS = {"schema", "governing_documents", "script_sha256", "targets"}
ALLOWED_BLIND_PACKET_KEYS = {"opaque_packet_id", "target", "d_max_A", "restraints"}
ALLOWED_BLIND_RESTRAINT_KEYS = {"group_id", "prot_entity_idx", "prot_res_1based", "rna_entity_idx", "rna_res_1based", "d_max_A"}
ALLOWED_BLIND_MANIFEST_KEYS = {
    "schema", "script_sha256", "blind_packets_file", "blind_packets_size_bytes",
    "blind_packets_sha256", "zero_leakage_scan_passed", "n_targets", "n_opaque_packets_per_target",
}
ALLOWED_RUN_FAILED_KEYS = {
    "schema", "STAGE1B_ELIGIBILITY_PASS", "blind_deliverables_published", "failure_code", "script_sha256",
}

# Independent frozen target entity layouts for real-mode blind schema verification (Closing §178.3.3)
AUTHORIZED_REAL_EXPECTED_LAYOUTS: Dict[str, Dict[str, int]] = {
    "9ZIF": {"prot_entity_idx": 1, "rna_entity_idx": 0, "prot_length": 116, "rna_length": 417},
    "9N9C": {"prot_entity_idx": 0, "rna_entity_idx": 1, "prot_length": 365, "rna_length": 93},
}

# Closed set of 100%-leakage-free external public failure codes (Closing §178.2)
EXTERNAL_PUBLIC_FAILURE_CODES: Set[str] = {
    "ERR_ELIGIBILITY_FAILED",
    "ERR_EXHAUSTION",
    "ERR_INPUT_INTEGRITY",
    "ERR_PARSE_ERROR",
    "ERR_SCHEMA_OR_GUARD",
    "ERR_ROOT_REQUIRED",
    "ERR_OUT_EXISTS",
    "ERR_OUT_PATH_UNLOCKED",
    "ERR_PRECHECK_REFUSED",
    "ERR_INTERNAL",
}
for _ext_c in EXTERNAL_PUBLIC_FAILURE_CODES:
    assert not any(_tok in _ext_c.lower() for _tok in FORBIDDEN_BLIND_TOKENS), f"Unsafe external code: {_ext_c}"

INTERNAL_TO_PUBLIC_CODE: Dict[str, str] = {
    # Precheck / CLI / UID / path refusals
    "BAD_ARGS": "ERR_PRECHECK_REFUSED",
    "UID_MUST_BE_NOBODY": "ERR_PRECHECK_REFUSED",
    "REAL_MODE_REQUIRES_ROOT": "ERR_ROOT_REQUIRED",
    "OUT_ROOT_NOT_LOCKED": "ERR_OUT_PATH_UNLOCKED",
    "OUT_EXISTS": "ERR_OUT_EXISTS",
    # Input integrity & permissions
    "GOVERNING_SHA_MISMATCH": "ERR_INPUT_INTEGRITY",
    "NET_BLOCK_FAIL": "ERR_INPUT_INTEGRITY",
    "REFS_DIR_PERM_VIOLATION": "ERR_INPUT_INTEGRITY",
    "REFS_DIR_PERM_CHANGED": "ERR_INPUT_INTEGRITY",
    "OPEN_NOFOLLOW_FAILED": "ERR_INPUT_INTEGRITY",
    "NOT_REGULAR_FILE": "ERR_INPUT_INTEGRITY",
    "HARDLINK_REJECTED": "ERR_INPUT_INTEGRITY",
    "OWNER_NOT_ROOT": "ERR_INPUT_INTEGRITY",
    "SIZE_MISMATCH": "ERR_INPUT_INTEGRITY",
    "SHA256_MISMATCH": "ERR_INPUT_INTEGRITY",
    "MANIFEST_ENTITY_MISMATCH": "ERR_INPUT_INTEGRITY",
    "MANIFEST_SEQ_BINDING_MISMATCH": "ERR_INPUT_INTEGRITY",
    # Parser errors
    "GZIP_DECODE_FAILED": "ERR_PARSE_ERROR",
    "CIF_PARSE_FAILED": "ERR_PARSE_ERROR",
    "CIF_BLOCK_COUNT": "ERR_PARSE_ERROR",
    "MISSING_ENTITY_POLY": "ERR_PARSE_ERROR",
    "ENTITY_BINDING_AMBIGUOUS": "ERR_PARSE_ERROR",
    "ENTITY_BINDING_DUPLICATE": "ERR_PARSE_ERROR",
    "ENTITY_COUNT_MISMATCH": "ERR_PARSE_ERROR",
    "POLY_SCHEME_INCOMPLETE": "ERR_PARSE_ERROR",
    "POLY_SCHEME_CHAIN_MISMATCH": "ERR_PARSE_ERROR",
    "POLY_SCHEME_UNKNOWN_ENTITY": "ERR_PARSE_ERROR",
    "POLY_SCHEME_GAP": "ERR_PARSE_ERROR",
    "EMPTY_ATOM_SITE": "ERR_PARSE_ERROR",
    "MISSING_MODEL_COL": "ERR_PARSE_ERROR",
    "EMPTY_MODEL1": "ERR_PARSE_ERROR",
    "ASYM_ENTITY_COLLISION": "ERR_PARSE_ERROR",
    "AUTH_ASYM_CONFLICT": "ERR_PARSE_ERROR",
    "SEQ_ID_OOB": "ERR_PARSE_ERROR",
    "NONCANONICAL_ATOM": "ERR_PARSE_ERROR",
    "SEQUENCE_MISMATCH": "ERR_PARSE_ERROR",
    "RES_COMP_CONFLICT": "ERR_PARSE_ERROR",
    "NONFINITE_COORD": "ERR_PARSE_ERROR",
    "DUP_ATOM_CONFLICT": "ERR_PARSE_ERROR",
    "COPY_COUNT_MISMATCH": "ERR_PARSE_ERROR",
    "ENTITY_LAYOUT_UNSUPPORTED": "ERR_PARSE_ERROR",
    "NONFINITE_DIST": "ERR_PARSE_ERROR",
    # Pool exhaustion & eligibility
    "INELIGIBLE_CANDIDATE_EXHAUSTION": "ERR_EXHAUSTION",
    "INELIGIBLE_DECOY_EXHAUSTION": "ERR_EXHAUSTION",
    "ELIGIBILITY_ONE_VOTE_FAILURE": "ERR_ELIGIBILITY_FAILED",
    # Schema, invariants & caller guards
    "CROSS_PKT_OVERLAP": "ERR_SCHEMA_OR_GUARD",
    "PERMNULL_FIXED_POINT": "ERR_SCHEMA_OR_GUARD",
    "CROSS_PKT_EXCLUSION_VIOLATION": "ERR_SCHEMA_OR_GUARD",
    "DECOY_ACCIDENTAL_NATIVE": "ERR_SCHEMA_OR_GUARD",
    "BAD_K": "ERR_SCHEMA_OR_GUARD",
    "DUP_PAIR": "ERR_SCHEMA_OR_GUARD",
    "DUP_PROT_ENDPOINT": "ERR_SCHEMA_OR_GUARD",
    "DUP_RNA_ENDPOINT": "ERR_SCHEMA_OR_GUARD",
    "EMPTY_COPY_CANDS": "ERR_SCHEMA_OR_GUARD",
    "MASK_NESTING_VIOLATION": "ERR_SCHEMA_OR_GUARD",
    "BAD_PACKET_COUNT": "ERR_SCHEMA_OR_GUARD",
    "BLIND_SCHEMA_VIOLATION": "ERR_SCHEMA_OR_GUARD",
    "BLIND_LEAKAGE_DETECTED": "ERR_SCHEMA_OR_GUARD",
    "STAGING_VERIFY_FAILED": "ERR_SCHEMA_OR_GUARD",
    "INVALID_N_ATOMS": "ERR_SCHEMA_OR_GUARD",
    "EMPTY_GROUPS": "ERR_SCHEMA_OR_GUARD",
    "INDEX_NOT_TENSOR": "ERR_SCHEMA_OR_GUARD",
    "INDEX_DTYPE_NOT_LONG": "ERR_SCHEMA_OR_GUARD",
    "INDEX_SHAPE_INVALID": "ERR_SCHEMA_OR_GUARD",
    "DUP_ATOM_IN_GROUP": "ERR_SCHEMA_OR_GUARD",
    "ATOM_INDEX_OOB": "ERR_SCHEMA_OR_GUARD",
    "OVERLAPPING_GROUPS": "ERR_SCHEMA_OR_GUARD",
    "INCOMPLETE_GROUP_COVERAGE": "ERR_SCHEMA_OR_GUARD",
    "UNEXPECTED_INTERNAL_ERROR": "ERR_INTERNAL",
}
ALLOWED_INTERNAL_CODES: Set[str] = set(INTERNAL_TO_PUBLIC_CODE.keys())
assert all(v in EXTERNAL_PUBLIC_FAILURE_CODES for v in INTERNAL_TO_PUBLIC_CODE.values())


def map_internal_to_public_failure_code(internal_code: str) -> str:
    """Total, leakage-free mapping from any internal or unknown code to EXTERNAL_PUBLIC_FAILURE_CODES."""
    pub = INTERNAL_TO_PUBLIC_CODE.get(str(internal_code), "ERR_INTERNAL")
    return pub if pub in EXTERNAL_PUBLIC_FAILURE_CODES else "ERR_INTERNAL"


class Stage1BError(RuntimeError):
    def __init__(self, code: str, message: str = "") -> None:
        safe_internal = code if code in ALLOWED_INTERNAL_CODES else "UNEXPECTED_INTERNAL_ERROR"
        self.code = safe_internal
        self.public_code = map_internal_to_public_failure_code(safe_internal)
        super().__init__(self.public_code)


def _require(cond: bool, code: str, msg: str = "") -> None:
    if not cond:
        raise Stage1BError(code, msg)


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _seed_u64(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("ascii")).digest()[:8], "big")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Carryover Stage-1A Caller Hard Guard (Codex #1 §174.2: Strict 1D torch.long)
# ---------------------------------------------------------------------------

def validate_1d_long_index_groups(groups: Sequence[torch.Tensor], n_atoms: int) -> List[torch.Tensor]:
    _require(_is_strict_int(n_atoms) and n_atoms > 0, "INVALID_N_ATOMS")
    _require(len(groups) > 0, "EMPTY_GROUPS")
    seen: Set[int] = set()
    out: List[torch.Tensor] = []
    for g in groups:
        _require(isinstance(g, torch.Tensor), "INDEX_NOT_TENSOR")
        _require(g.dtype == torch.long, "INDEX_DTYPE_NOT_LONG")
        _require(g.ndim == 1 and g.numel() > 0, "INDEX_SHAPE_INVALID")
        vals = g.detach().cpu().tolist()
        _require(len(set(vals)) == len(vals), "DUP_ATOM_IN_GROUP")
        for v in vals:
            _require(_is_strict_int(v) and 0 <= v < n_atoms, "ATOM_INDEX_OOB")
            _require(v not in seen, "OVERLAPPING_GROUPS")
            seen.add(v)
        out.append(g)
    _require(len(seen) == n_atoms, "INCOMPLETE_GROUP_COVERAGE")
    return out


# ---------------------------------------------------------------------------
# Single-Open O_NOFOLLOW Verified Reader
# ---------------------------------------------------------------------------

def single_open_verified_bytes(
    path: Path,
    *,
    expected_size: Optional[int],
    expected_sha256: str,
    require_nlink_one: bool = True,
    require_root_owner: bool = False,
) -> Tuple[bytes, Dict[str, Any]]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise Stage1BError("OPEN_NOFOLLOW_FAILED") from exc
    try:
        st = os.fstat(fd)
        _require(stat.S_ISREG(st.st_mode), "NOT_REGULAR_FILE")
        if require_nlink_one:
            _require(st.st_nlink == 1, "HARDLINK_REJECTED")
        if require_root_owner:
            _require(st.st_uid == 0 and st.st_gid == 0, "OWNER_NOT_ROOT")
        chunks: List[bytes] = []
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            chunks.append(b)
        raw = b"".join(chunks)
    finally:
        os.close(fd)

    if expected_size is not None:
        _require(len(raw) == expected_size, "SIZE_MISMATCH")
    actual_sha = _sha256_bytes(raw)
    _require(actual_sha == expected_sha256, "SHA256_MISMATCH")
    meta = {
        "path": str(path),
        "size_bytes": len(raw),
        "sha256": actual_sha,
        "mode": oct(stat.S_IMODE(st.st_mode)),
        "uid": int(st.st_uid),
        "gid": int(st.st_gid),
        "nlink": int(st.st_nlink),
    }
    return raw, meta


# ---------------------------------------------------------------------------
# Order-Independent, Strict gemmi mmCIF Parser (Closing Codex #1 §176.3)
# ---------------------------------------------------------------------------

def _cif_raw_col(block: Any, tag: str) -> List[str]:
    col = block.find_values(tag)
    return [str(v) for v in col] if col else []


def _cif_unquote_nonmissing(raw_tok: str) -> str:
    if raw_tok in (".", "?"):
        return raw_tok
    return gemmi.cif.as_string(raw_tok)


def _altloc_rank(raw_alt: str) -> Tuple[int, str]:
    if raw_alt in (".", "?"):
        return (0, "")
    if raw_alt == "A":
        return (1, "A")
    return (2, raw_alt)


def parse_ba1_cif_from_bytes(
    cif_gz_bytes: bytes,
    source_name: str,
    input_sequences: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Decompress single-buffer .cif.gz bytes and parse BA1 mmCIF in strict FP64."""
    try:
        cif_text = gzip.decompress(cif_gz_bytes).decode("utf-8")
    except Exception as exc:
        raise Stage1BError("GZIP_DECODE_FAILED") from exc

    try:
        doc = gemmi.cif.read_string(cif_text)
    except Exception as exc:
        raise Stage1BError("CIF_PARSE_FAILED") from exc
    _require(len(doc) == 1, "CIF_BLOCK_COUNT")
    block = doc.sole_block()

    # 1. Exact _entity_poly 1-to-1 binding against blind manifest sequences
    ep_eids = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_entity_poly.entity_id")]
    ep_seqs = [
        _cif_unquote_nonmissing(v).replace("\n", "").replace(" ", "").upper()
        for v in _cif_raw_col(block, "_entity_poly.pdbx_seq_one_letter_code_can")
    ]
    _require(len(ep_eids) == len(ep_seqs) and len(ep_eids) > 0, "MISSING_ENTITY_POLY")
    _require(len(ep_eids) == len(input_sequences), "ENTITY_COUNT_MISMATCH")
    _require(all(bool(e) and e not in (".", "?") for e in ep_eids), "ENTITY_BINDING_AMBIGUOUS")
    _require(len(set(ep_eids)) == len(ep_eids), "ENTITY_BINDING_DUPLICATE")

    cif_eid_to_inp: Dict[str, int] = {}
    for eid, cseq in zip(ep_eids, ep_seqs):
        _require(eid not in cif_eid_to_inp, "ENTITY_BINDING_DUPLICATE")
        matched = [i for i, inp in enumerate(input_sequences) if str(inp["sequence"]).upper() == cseq]
        _require(len(matched) == 1, "ENTITY_BINDING_AMBIGUOUS")
        _require(matched[0] not in cif_eid_to_inp.values(), "ENTITY_BINDING_DUPLICATE")
        cif_eid_to_inp[eid] = matched[0]
    _require(len(cif_eid_to_inp) == len(input_sequences), "ENTITY_COUNT_MISMATCH")

    # 2. Strict _pdbx_poly_seq_scheme validation (if ANY column present, ALL 4 MUST be complete & cover EVERY chain!)
    s_asym_raw = _cif_raw_col(block, "_pdbx_poly_seq_scheme.asym_id")
    s_eid_raw = _cif_raw_col(block, "_pdbx_poly_seq_scheme.entity_id")
    s_seq_raw = _cif_raw_col(block, "_pdbx_poly_seq_scheme.seq_id")
    s_mon_raw = _cif_raw_col(block, "_pdbx_poly_seq_scheme.mon_id")
    scheme_lens = [len(s_asym_raw), len(s_eid_raw), len(s_seq_raw), len(s_mon_raw)]
    scheme_asym_to_inp: Optional[Dict[str, int]] = None
    polymer_inventory_source = "entity_poly_default_1_to_L"

    if any(n > 0 for n in scheme_lens):
        _require(all(n > 0 and n == scheme_lens[0] for n in scheme_lens), "POLY_SCHEME_INCOMPLETE")
        polymer_inventory_source = "pdbx_poly_seq_scheme"
        per_a: Dict[str, List[Tuple[int, str, str]]] = {}
        for i in range(scheme_lens[0]):
            a = _cif_unquote_nonmissing(s_asym_raw[i])
            e = _cif_unquote_nonmissing(s_eid_raw[i])
            mon = _cif_unquote_nonmissing(s_mon_raw[i]).upper()
            _require(e in cif_eid_to_inp, "POLY_SCHEME_UNKNOWN_ENTITY")
            try:
                snum = int(s_seq_raw[i])
            except ValueError as exc:
                raise Stage1BError("POLY_SCHEME_INCOMPLETE") from exc
            per_a.setdefault(a, []).append((snum, mon, e))

        scheme_asym_to_inp = {}
        scheme_entity_asyms: Dict[int, Set[str]] = {i: set() for i in range(len(input_sequences))}
        for a, rows in sorted(per_a.items()):
            eids_here = {r[2] for r in rows}
            _require(len(eids_here) == 1, "ASYM_ENTITY_COLLISION")
            eid_a = next(iter(eids_here))
            inp_idx = cif_eid_to_inp[eid_a]
            exp_len = len(str(input_sequences[inp_idx]["sequence"]))
            rows.sort(key=lambda x: x[0])
            _require([r[0] for r in rows] == list(range(1, exp_len + 1)), "POLY_SCHEME_GAP")
            scheme_asym_to_inp[a] = inp_idx
            scheme_entity_asyms[inp_idx].add(a)

        for inp_idx, inp in enumerate(input_sequences):
            _require(len(scheme_entity_asyms[inp_idx]) == int(inp["count"]), "POLY_SCHEME_CHAIN_MISMATCH")

    # 3. Parse _atom_site preserving raw '.' and '?' (strict Model 1 column required!)
    groups = [_cif_unquote_nonmissing(v).upper() for v in _cif_raw_col(block, "_atom_site.group_PDB")]
    models = _cif_raw_col(block, "_atom_site.pdbx_PDB_model_num")
    eids = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_atom_site.label_entity_id")]
    asyms = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_atom_site.label_asym_id")]
    auth_asyms = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_atom_site.auth_asym_id")]
    seq_ids_raw = _cif_raw_col(block, "_atom_site.label_seq_id")
    comp_ids = [_cif_unquote_nonmissing(v).upper() for v in _cif_raw_col(block, "_atom_site.label_comp_id")]
    atom_ids = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_atom_site.label_atom_id")]
    elems = [_cif_unquote_nonmissing(v).upper() for v in _cif_raw_col(block, "_atom_site.type_symbol")]
    alt_ids_raw = _cif_raw_col(block, "_atom_site.label_alt_id")
    xs = _cif_raw_col(block, "_atom_site.Cartn_x")
    ys = _cif_raw_col(block, "_atom_site.Cartn_y")
    zs = _cif_raw_col(block, "_atom_site.Cartn_z")

    n_rows = len(groups)
    _require(n_rows > 0, "EMPTY_ATOM_SITE")
    _require(len(models) == n_rows, "MISSING_MODEL_COL")
    if not auth_asyms:
        auth_asyms = list(asyms)
    if not alt_ids_raw:
        alt_ids_raw = ["."] * n_rows
    for col in (eids, asyms, auth_asyms, seq_ids_raw, comp_ids, atom_ids, elems, alt_ids_raw, xs, ys, zs):
        _require(len(col) == n_rows, "CIF_PARSE_FAILED")

    entity_asyms_set: Dict[int, Set[str]] = {i: set() for i in range(len(input_sequences))}
    asym_to_entity: Dict[str, int] = {}
    asym_to_auth: Dict[str, str] = {}
    # Order-independent altloc tracking: record ALL ranks seen per atom key BEFORE picking best!
    atom_candidates: Dict[Tuple[int, str, int, str], Dict[Tuple[int, str], Dict[str, Any]]] = {}
    modified_hetatm_by_res: Dict[str, int] = {}
    canonical_hetatm_normalized: Dict[str, int] = {}
    res_comp_seen: Dict[Tuple[int, str, int], str] = {}
    n_model_skipped = 0
    n_h_stripped = 0
    n_nonpoly_stripped = 0
    n_dup_atom_conflicts = 0

    for idx in range(n_rows):
        if models[idx] != "1":
            n_model_skipped += 1
            continue
        el = elems[idx]
        if el in ("H", "D"):
            n_h_stripped += 1
            continue
        eid = eids[idx]
        if eid not in cif_eid_to_inp:
            n_nonpoly_stripped += 1
            continue
        sid_raw = seq_ids_raw[idx]
        if sid_raw in (".", "?"):
            n_nonpoly_stripped += 1
            continue

        inp_idx = cif_eid_to_inp[eid]
        etype = str(input_sequences[inp_idx]["entity_type"])
        asym = asyms[idx]
        aasym = auth_asyms[idx]
        try:
            res1 = int(sid_raw)
        except ValueError as exc:
            raise Stage1BError("SEQ_ID_OOB") from exc
        comp = comp_ids[idx]
        aname = atom_ids[idx]
        alt_raw = _cif_unquote_nonmissing(alt_ids_raw[idx])
        grp = groups[idx]

        # Enforce unique asym -> entity_idx across entire CIF!
        if asym in asym_to_entity:
            _require(asym_to_entity[asym] == inp_idx, "ASYM_ENTITY_COLLISION")
        else:
            asym_to_entity[asym] = inp_idx
        if scheme_asym_to_inp is not None:
            _require(asym in scheme_asym_to_inp and scheme_asym_to_inp[asym] == inp_idx, "POLY_SCHEME_CHAIN_MISMATCH")

        entity_asyms_set[inp_idx].add(asym)
        if asym in asym_to_auth:
            _require(asym_to_auth[asym] == aasym, "AUTH_ASYM_CONFLICT")
        else:
            asym_to_auth[asym] = aasym

        seq_str = str(input_sequences[inp_idx]["sequence"]).upper()
        _require(1 <= res1 <= len(seq_str), "SEQ_ID_OOB")

        is_can_name = (comp in CANONICAL_PROT_3) if etype == "proteinChain" else (comp in CANONICAL_RNA_3)
        if grp != "ATOM":
            if not is_can_name:
                k_mod = f"{asym}:{res1}:{comp}"
                modified_hetatm_by_res[k_mod] = modified_hetatm_by_res.get(k_mod, 0) + 1
                continue
            k_can = f"{asym}:{res1}:{comp}"
            canonical_hetatm_normalized[k_can] = canonical_hetatm_normalized.get(k_can, 0) + 1

        if etype == "proteinChain":
            _require(comp in AA3_TO_1, "NONCANONICAL_ATOM")
            _require(AA3_TO_1[comp] == seq_str[res1 - 1], "SEQUENCE_MISMATCH")
        else:
            _require(comp in RNA3_TO_1, "NONCANONICAL_ATOM")
            _require(RNA3_TO_1[comp] == seq_str[res1 - 1], "SEQUENCE_MISMATCH")

        rkey = (inp_idx, asym, res1)
        if rkey in res_comp_seen:
            _require(res_comp_seen[rkey] == comp, "RES_COMP_CONFLICT")
        else:
            res_comp_seen[rkey] = comp

        try:
            xyz = [float(xs[idx]), float(ys[idx]), float(zs[idx])]
        except ValueError as exc:
            raise Stage1BError("NONFINITE_COORD") from exc
        _require(all(math.isfinite(v) for v in xyz), "NONFINITE_COORD")

        akey = (inp_idx, asym, res1, aname)
        rk = _altloc_rank(alt_raw)
        by_rk = atom_candidates.setdefault(akey, {})
        if rk in by_rk:
            n_dup_atom_conflicts += 1
        else:
            by_rk[rk] = {"rank": rk, "alt": alt_raw, "xyz": xyz, "order": idx}

    _require(n_dup_atom_conflicts == 0, "DUP_ATOM_CONFLICT")
    _require(len(atom_candidates) > 0, "EMPTY_MODEL1")

    selected_atom: Dict[Tuple[int, str, int, str], Dict[str, Any]] = {}
    n_altloc_dropped = 0
    for akey, by_rk in atom_candidates.items():
        best_rk = min(by_rk.keys())
        selected_atom[akey] = by_rk[best_rk]
        n_altloc_dropped += len(by_rk) - 1

    entity_asyms: Dict[int, List[str]] = {}
    for inp_idx, inp in enumerate(input_sequences):
        al = sorted(entity_asyms_set[inp_idx])
        _require(len(al) == int(inp["count"]), "COPY_COUNT_MISMATCH")
        entity_asyms[inp_idx] = al

    if scheme_asym_to_inp is not None:
        _require(set(asym_to_entity.keys()) == set(scheme_asym_to_inp.keys()), "POLY_SCHEME_CHAIN_MISMATCH")

    prot_ents = [i for i, s in enumerate(input_sequences) if s["entity_type"] == "proteinChain"]
    rna_ents = [i for i, s in enumerate(input_sequences) if s["entity_type"] == "rnaSequence"]
    _require(len(prot_ents) == 1 and len(rna_ents) == 1, "ENTITY_LAYOUT_UNSUPPORTED")
    prot_ent, rna_ent = prot_ents[0], rna_ents[0]

    heavy_by_chain_res: Dict[str, Dict[int, np.ndarray]] = {}
    centroid_by_chain_res: Dict[str, Dict[int, np.ndarray]] = {}
    tmp_atoms: Dict[Tuple[str, int], List[List[float]]] = {}
    for (_, asym, res1, aname), rec in sorted(selected_atom.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][3])):
        tmp_atoms.setdefault((asym, res1), []).append(rec["xyz"])
    for al in entity_asyms.values():
        for a in al:
            heavy_by_chain_res[a] = {}
            centroid_by_chain_res[a] = {}
    for (asym, res1), pts in tmp_atoms.items():
        arr = np.asarray(pts, dtype=np.float64)
        heavy_by_chain_res[asym][res1] = arr
        centroid_by_chain_res[asym][res1] = arr.mean(axis=0, dtype=np.float64)

    missing_residues: Dict[str, List[int]] = {}
    resolved_counts: Dict[str, int] = {}
    for inp_idx, inp in enumerate(input_sequences):
        L = len(str(inp["sequence"]))
        for a in entity_asyms[inp_idx]:
            res_set = set(heavy_by_chain_res[a].keys())
            resolved_counts[a] = len(res_set)
            missing_residues[a] = [r for r in range(1, L + 1) if r not in res_set]

    return {
        "source_name": source_name,
        "polymer_inventory_source": polymer_inventory_source,
        "prot_entity_idx": prot_ent,
        "rna_entity_idx": rna_ent,
        "prot_length": len(str(input_sequences[prot_ent]["sequence"])),
        "rna_length": len(str(input_sequences[rna_ent]["sequence"])),
        "entity_asyms": entity_asyms,
        "prot_asyms": entity_asyms[prot_ent],
        "rna_asyms": entity_asyms[rna_ent],
        "asym_to_auth": asym_to_auth,
        "heavy_by_chain_res": heavy_by_chain_res,
        "centroid_by_chain_res": centroid_by_chain_res,
        "resolved_counts": resolved_counts,
        "missing_residues": missing_residues,
        "parse_audit": {
            "n_atom_site_rows": n_rows,
            "n_kept_heavy_atoms": len(selected_atom),
            "n_model_skipped": n_model_skipped,
            "n_h_stripped": n_h_stripped,
            "n_nonpoly_stripped": n_nonpoly_stripped,
            "n_altloc_dropped": n_altloc_dropped,
            "n_dup_atom_conflicts": n_dup_atom_conflicts,
            "modified_hetatm_excluded_res_atom_counts": dict(sorted(modified_hetatm_by_res.items())),
            "canonical_hetatm_normalized_res_atom_counts": dict(sorted(canonical_hetatm_normalized.items())),
        },
    }


# ---------------------------------------------------------------------------
# Exact FP64 Pool Extraction (Shared Between Real Run & Synthetic P1!)
# ---------------------------------------------------------------------------

def _pair_min_heavy_dist_fp64(A: np.ndarray, B: np.ndarray) -> float:
    diff = A[:, None, :] - B[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff, dtype=np.float64)
    val = float(math.sqrt(float(d2.min())))
    _require(math.isfinite(val), "NONFINITE_DIST")
    return val


def _pair_centroid_dist_fp64(ca: np.ndarray, cb: np.ndarray) -> float:
    d = ca - cb
    val = float(math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])))
    _require(math.isfinite(val), "NONFINITE_DIST")
    return val


def _support_status(denom: int) -> str:
    if denom == 0:
        return "ZERO_DENOM_UNASSESSABLE"
    if denom < LOW_SUPPORT_IFACE_THRESH:
        return "LOW_SUPPORT_INTERFACE_DESCRIPTIVE_ONLY"
    return "ADEQUATE_INTERFACE_SUPPORT"


def describe_pair_across_copies(
    parsed: Mapping[str, Any],
    p_res: int,
    r_res: int,
) -> Dict[str, Any]:
    """Full per-copy audit for any (p_res, r_res) pair (strictly for sealed root audit)."""
    prot_asyms: List[str] = list(parsed["prot_asyms"])
    rna_asyms: List[str] = list(parsed["rna_asyms"])
    heavy = parsed["heavy_by_chain_res"]
    cent = parsed["centroid_by_chain_res"]

    per_copy: Dict[str, Dict[str, Any]] = {}
    n_heavy_le5 = 0
    n_cent_le12 = 0
    n_joint_5_12 = 0
    n_ge30_both = 0
    n_resolved_copies = 0
    n_total_copies = len(prot_asyms) * len(rna_asyms)

    for pa in prot_asyms:
        for ra in rna_asyms:
            ikey = f"{pa}:{ra}"
            pr = p_res in heavy[pa]
            rr = r_res in heavy[ra]
            if pr and rr:
                n_resolved_copies += 1
                dh = _pair_min_heavy_dist_fp64(heavy[pa][p_res], heavy[ra][r_res])
                dc = _pair_centroid_dist_fp64(cent[pa][p_res], cent[ra][r_res])
                le5 = bool(dh <= NATIVE_CONTACT_CUTOFF_A)
                le12 = bool(dc <= BUILD_CENTROID_CUTOFF_A)
                jnt = bool(le5 and le12)
                g30 = bool(dh >= DECOY_MIN_DIST_A and dc >= DECOY_MIN_DIST_A)
                if le5:
                    n_heavy_le5 += 1
                if le12:
                    n_cent_le12 += 1
                if jnt:
                    n_joint_5_12 += 1
                if g30:
                    n_ge30_both += 1
                per_copy[ikey] = {
                    "prot_resolved": True, "rna_resolved": True,
                    "min_heavy_A": dh, "centroid_A": dc,
                    "le_5A_heavy": le5, "le_12A_centroid": le12,
                    "joint_5A_and_12A": jnt, "ge_30A_both": g30,
                }
            else:
                per_copy[ikey] = {
                    "prot_resolved": pr, "rna_resolved": rr,
                    "min_heavy_A": None, "centroid_A": None,
                    "le_5A_heavy": False, "le_12A_centroid": False,
                    "joint_5A_and_12A": False, "ge_30A_both": False,
                }

    return {
        "prot_res_1based": int(p_res),
        "rna_res_1based": int(r_res),
        "n_copies_total": n_total_copies,
        "n_copies_both_resolved": n_resolved_copies,
        "n_copies_heavy_le5": n_heavy_le5,
        "n_copies_centroid_le12": n_cent_le12,
        "n_copies_joint_5A_and_12A": n_joint_5_12,
        "n_copies_ge30A_both": n_ge30_both,
        "per_copy": per_copy,
    }


def extract_contact_and_decoy_pools(parsed: Mapping[str, Any]) -> Dict[str, Any]:
    """Exact FP64 scoring pool S_native_5A, same-copy joint build pool C_build, and all-copies decoy pool D_decoy_30A."""
    prot_asyms: List[str] = list(parsed["prot_asyms"])
    rna_asyms: List[str] = list(parsed["rna_asyms"])
    heavy = parsed["heavy_by_chain_res"]
    cent = parsed["centroid_by_chain_res"]

    # Lossless triangle-inequality bounding-sphere radius per residue
    radius_by_chain_res: Dict[str, Dict[int, float]] = {}
    for ch_id in set(prot_asyms) | set(rna_asyms):
        r_map: Dict[int, float] = {}
        for r_idx, pts in heavy[ch_id].items():
            diff_r = pts - cent[ch_id][r_idx][None, :]
            r_map[r_idx] = float(math.sqrt(float(np.einsum("ij,ij->i", diff_r, diff_r, dtype=np.float64).max())))
        radius_by_chain_res[ch_id] = r_map

    s_native_5a: Dict[str, Set[Tuple[int, int]]] = {}
    native_union: Set[Tuple[int, int]] = set()
    same_copy_joint_set: Set[Tuple[int, int]] = set()

    for pa in prot_asyms:
        p_h, p_c, p_rad_map = heavy[pa], cent[pa], radius_by_chain_res[pa]
        for ra in rna_asyms:
            ikey = f"{pa}:{ra}"
            s_native_5a[ikey] = set()
            r_h, r_c, r_rad_map = heavy[ra], cent[ra], radius_by_chain_res[ra]
            for p_res, p_xyz in sorted(p_h.items()):
                pc, prad = p_c[p_res], p_rad_map[p_res]
                for r_res, r_xyz in sorted(r_h.items()):
                    rc = r_c[r_res]
                    d_cent = _pair_centroid_dist_fp64(pc, rc)
                    if d_cent - (prad + r_rad_map[r_res]) > NATIVE_CONTACT_CUTOFF_A + 1e-9:
                        continue
                    d_min = _pair_min_heavy_dist_fp64(p_xyz, r_xyz)
                    if d_min <= NATIVE_CONTACT_CUTOFF_A:
                        s_native_5a[ikey].add((p_res, r_res))
                        native_union.add((p_res, r_res))
                        if d_cent <= BUILD_CENTROID_CUTOFF_A:
                            same_copy_joint_set.add((p_res, r_res))

    # Identify cross-copy union-only pairs (<=5 A on one copy, <=12 A centroid ONLY on a different copy)
    cross_copy_union_only: List[Tuple[int, int]] = []
    for pr in sorted(native_union - same_copy_joint_set):
        desc = describe_pair_across_copies(parsed, pr[0], pr[1])
        if desc["n_copies_centroid_le12"] > 0:
            cross_copy_union_only.append(pr)

    c_build = sorted(same_copy_joint_set)
    c_build_audit = {f"{p}:{r}": describe_pair_across_copies(parsed, p, r) for (p, r) in c_build}

    # All-copies resolved non-contact decoy pool D_decoy_30A
    prot_resolved_all = sorted(set.intersection(*(set(heavy[pa].keys()) for pa in prot_asyms))) if prot_asyms else []
    rna_resolved_all = sorted(set.intersection(*(set(heavy[ra].keys()) for ra in rna_asyms))) if rna_asyms else []
    d_decoy_30a: List[Tuple[int, int]] = []
    for p_res in prot_resolved_all:
        for r_res in rna_resolved_all:
            if (p_res, r_res) in native_union:
                continue
            ok_all = True
            for pa in prot_asyms:
                p_xyz, pc = heavy[pa][p_res], cent[pa][p_res]
                for ra in rna_asyms:
                    dc = _pair_centroid_dist_fp64(pc, cent[ra][r_res])
                    if dc < DECOY_MIN_DIST_A:
                        ok_all = False
                        break
                    dh = _pair_min_heavy_dist_fp64(p_xyz, heavy[ra][r_res])
                    if dh < DECOY_MIN_DIST_A:
                        ok_all = False
                        break
                if not ok_all:
                    break
            if ok_all:
                d_decoy_30a.append((p_res, r_res))

    return {
        "s_native_5a": s_native_5a,
        "native_union": native_union,
        "c_build": c_build,
        "c_build_audit": c_build_audit,
        "cross_copy_union_only_excluded": cross_copy_union_only,
        "d_decoy_30a": d_decoy_30a,
    }


def _select_clean_farthest_point(
    c_rem: Sequence[Tuple[int, int]],
    l_prot: int,
    l_rna: int,
    k: int = K_RESTRAINTS,
) -> List[Tuple[int, int]]:
    _require(len(c_rem) >= k, "INELIGIBLE_CANDIDATE_EXHAUSTION")
    ordered = sorted(c_rem)
    chosen: List[Tuple[int, int]] = [ordered[0]]
    used_p: Set[int] = {ordered[0][0]}
    used_r: Set[int] = {ordered[0][1]}
    for _ in range(1, k):
        feasible = [u for u in ordered if u[0] not in used_p and u[1] not in used_r]
        _require(len(feasible) > 0, "INELIGIBLE_CANDIDATE_EXHAUSTION")
        scores: List[Tuple[float, Tuple[int, int]]] = []
        max_score = -1.0
        for u in feasible:
            d_min = min(math.hypot((u[0] - s[0]) / float(l_prot), (u[1] - s[1]) / float(l_rna)) for s in chosen)
            scores.append((d_min, u))
            if d_min > max_score:
                max_score = d_min
        tied = [u for sc, u in scores if abs(sc - max_score) <= TIE_EPS]
        best = min(tied)
        chosen.append(best)
        used_p.add(best[0])
        used_r.add(best[1])
    return chosen


def build_target_packets_and_audit(
    target_id: str,
    parsed: Dict[str, Any],
    *,
    opaque_order_seed_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Two-pass target-wide cross-packet exclusion + full sealed audit (Closing Codex #1 §176.3-4)."""
    prot_ent = int(parsed["prot_entity_idx"])
    rna_ent = int(parsed["rna_entity_idx"])
    l_prot = int(parsed["prot_length"])
    l_rna = int(parsed["rna_length"])
    prot_asyms: List[str] = list(parsed["prot_asyms"])
    rna_asyms: List[str] = list(parsed["rna_asyms"])

    pools = extract_contact_and_decoy_pools(parsed)
    s_native_5a: Dict[str, Set[Tuple[int, int]]] = pools["s_native_5a"]
    native_union: Set[Tuple[int, int]] = pools["native_union"]
    c_build: List[Tuple[int, int]] = pools["c_build"]
    d_decoy_30a: List[Tuple[int, int]] = pools["d_decoy_30a"]

    # === PASS 1: Clean(pkt_01, pkt_02) -> PermNull(pkt_01, pkt_02) -> Contam20(pkt_01, pkt_02) ===
    clean_by_pkt: Dict[str, List[Tuple[int, int]]] = {}
    all_clean_pairs: Set[Tuple[int, int]] = set()
    for pkt_num in range(1, N_PACKETS + 1):
        pkt_id = f"pkt_{pkt_num:02d}"
        c_rem = [u for u in c_build if u not in all_clean_pairs]
        sel = _select_clean_farthest_point(c_rem, l_prot, l_rna, k=K_RESTRAINTS)
        clean_by_pkt[pkt_id] = sel
        all_clean_pairs.update(sel)

    _require(len(set(clean_by_pkt["pkt_01"]) & set(clean_by_pkt["pkt_02"])) == 0, "CROSS_PKT_OVERLAP")
    shared_p_clean = sorted({p for p, _ in clean_by_pkt["pkt_01"]} & {p for p, _ in clean_by_pkt["pkt_02"]})
    shared_r_clean = sorted({r for _, r in clean_by_pkt["pkt_01"]} & {r for _, r in clean_by_pkt["pkt_02"]})

    permnull_by_pkt: Dict[str, List[Tuple[int, int]]] = {}
    perm_tuple_by_pkt: Dict[str, List[int]] = {}
    all_permnull_pairs: Set[Tuple[int, int]] = set()
    for pkt_num in range(1, N_PACKETS + 1):
        pkt_id = f"pkt_{pkt_num:02d}"
        cl = clean_by_pkt[pkt_id]
        seed_pn = _seed_u64(f"PHASE5_CARD4_STAGE1B_V1|{target_id}|{pkt_id}|PermNull")
        perm = DERANGEMENTS_5[seed_pn % len(DERANGEMENTS_5)]
        pn_pairs = [(cl[i][0], cl[perm[i]][1]) for i in range(K_RESTRAINTS)]
        _require(len(set(pn_pairs) & set(cl)) == 0, "PERMNULL_FIXED_POINT")
        permnull_by_pkt[pkt_id] = pn_pairs
        perm_tuple_by_pkt[pkt_id] = list(perm)
        all_permnull_pairs.update(pn_pairs)

    contam20_by_pkt: Dict[str, List[Tuple[int, int]]] = {}
    contam_decoy_by_pkt: Dict[str, Tuple[int, int]] = {}
    used_contam_decoys: Set[Tuple[int, int]] = set()
    for pkt_num in range(1, N_PACKETS + 1):
        pkt_id = f"pkt_{pkt_num:02d}"
        keep4 = clean_by_pkt[pkt_id][:4]
        keep4_p = {p for p, _ in keep4}
        keep4_r = {r for _, r in keep4}
        rng_c20 = np.random.Generator(np.random.PCG64(_seed_u64(f"PHASE5_CARD4_STAGE1B_V1|{target_id}|{pkt_id}|Contam20")))
        feas_c20 = [
            u for u in d_decoy_30a
            if u not in all_clean_pairs
            and u not in all_permnull_pairs
            and u not in used_contam_decoys
            and u[0] not in keep4_p
            and u[1] not in keep4_r
        ]
        _require(len(feas_c20) > 0, "INELIGIBLE_DECOY_EXHAUSTION")
        decoy_c20 = feas_c20[int(rng_c20.permutation(len(feas_c20))[0])]
        used_contam_decoys.add(decoy_c20)
        contam_decoy_by_pkt[pkt_id] = decoy_c20
        contam20_by_pkt[pkt_id] = keep4 + [decoy_c20]

    all_contam20_pairs: Set[Tuple[int, int]] = set()
    for plist in contam20_by_pkt.values():
        all_contam20_pairs.update(plist)

    # === PASS 2: Fixed Target-Wide Exclusion Set -> Mismatch_W(pkt_01) then Mismatch_W(pkt_02) ===
    forbid_mw_base: Set[Tuple[int, int]] = all_clean_pairs | all_permnull_pairs | all_contam20_pairs
    mismatch_by_pkt: Dict[str, List[Tuple[int, int]]] = {}
    used_mw_pairs: Set[Tuple[int, int]] = set()
    for pkt_num in range(1, N_PACKETS + 1):
        pkt_id = f"pkt_{pkt_num:02d}"
        rng_mw = np.random.Generator(np.random.PCG64(_seed_u64(f"PHASE5_CARD4_STAGE1B_V1|{target_id}|{pkt_id}|Mismatch_W")))
        pool_mw = [u for u in d_decoy_30a if u not in forbid_mw_base and u not in used_mw_pairs]
        order_mw = rng_mw.permutation(len(pool_mw))
        mw_pairs: List[Tuple[int, int]] = []
        mw_p: Set[int] = set()
        mw_r: Set[int] = set()
        for idx_p in order_mw:
            u = pool_mw[int(idx_p)]
            if u[0] in mw_p or u[1] in mw_r:
                continue
            mw_pairs.append(u)
            mw_p.add(u[0])
            mw_r.add(u[1])
            if len(mw_pairs) == K_RESTRAINTS:
                break
        _require(len(mw_pairs) == K_RESTRAINTS, "INELIGIBLE_DECOY_EXHAUSTION")
        mismatch_by_pkt[pkt_id] = mw_pairs
        used_mw_pairs.update(mw_pairs)

    # Hard Target-Wide Cross-Packet Disjointness Assertions (Closing §176.4)
    mw1, mw2 = set(mismatch_by_pkt["pkt_01"]), set(mismatch_by_pkt["pkt_02"])
    _require(len(mw1 & forbid_mw_base) == 0, "CROSS_PKT_EXCLUSION_VIOLATION")
    _require(len(mw2 & (forbid_mw_base | mw1)) == 0, "CROSS_PKT_EXCLUSION_VIOLATION")
    _require(contam_decoy_by_pkt["pkt_01"] != contam_decoy_by_pkt["pkt_02"], "CROSS_PKT_EXCLUSION_VIOLATION")
    _require(len(used_contam_decoys & (all_clean_pairs | all_permnull_pairs)) == 0, "CROSS_PKT_EXCLUSION_VIOLATION")

    # === Assemble Per-Packet Full Audits, Common Masks & Eligibility ===
    packets_sealed: Dict[str, Dict[str, Any]] = {}
    all_8_records: List[Dict[str, Any]] = []
    eligibility_failures: List[str] = []
    n_copy_cands = len(prot_asyms) * len(rna_asyms)

    for pkt_num in range(1, N_PACKETS + 1):
        pkt_id = f"pkt_{pkt_num:02d}"
        cond_map = {
            "Clean": clean_by_pkt[pkt_id],
            "Contam20": contam20_by_pkt[pkt_id],
            "PermNull": permnull_by_pkt[pkt_id],
            "Mismatch_W": mismatch_by_pkt[pkt_id],
        }

        cond_sealed_details: Dict[str, List[Dict[str, Any]]] = {}
        for cname, plist in cond_map.items():
            _require(len(plist) == K_RESTRAINTS, "BAD_K")
            _require(len(set(plist)) == K_RESTRAINTS, "DUP_PAIR")
            _require(len({p for p, _ in plist}) == K_RESTRAINTS, "DUP_PROT_ENDPOINT")
            _require(len({r for _, r in plist}) == K_RESTRAINTS, "DUP_RNA_ENDPOINT")
            _require(n_copy_cands >= 1, "EMPTY_COPY_CANDS")

            restraints_blind = []
            restraints_audit = []
            for gi, (p_r, r_r) in enumerate(plist):
                restraints_blind.append({
                    "group_id": gi,
                    "prot_entity_idx": prot_ent,
                    "prot_res_1based": int(p_r),
                    "rna_entity_idx": rna_ent,
                    "rna_res_1based": int(r_r),
                    "d_max_A": RESTRAINT_DMAX_A,
                })
                pair_desc = describe_pair_across_copies(parsed, p_r, r_r)
                pair_desc["group_id"] = gi
                pair_desc["prot_entity_idx"] = prot_ent
                pair_desc["rna_entity_idx"] = rna_ent
                restraints_audit.append(pair_desc)
            cond_sealed_details[cname] = restraints_audit

            all_8_records.append({
                "target": target_id,
                "packet_id": pkt_id,
                "condition": cname,
                "restraints_blind": restraints_blind,
                "restraints_audit": restraints_audit,
            })

        # Faithful accidental-hit accounting across ALL non-Clean conditions
        pn_acc_5a = sum(1 for d in cond_sealed_details["PermNull"] if d["n_copies_heavy_le5"] > 0)
        pn_acc_12a = sum(1 for d in cond_sealed_details["PermNull"] if d["n_copies_centroid_le12"] > 0)
        pn_acc_joint = sum(1 for d in cond_sealed_details["PermNull"] if d["n_copies_joint_5A_and_12A"] > 0)
        c20_dec_desc = cond_sealed_details["Contam20"][4]
        mw_acc_5a = sum(1 for d in cond_sealed_details["Mismatch_W"] if d["n_copies_heavy_le5"] > 0)
        mw_acc_12a = sum(1 for d in cond_sealed_details["Mismatch_W"] if d["n_copies_centroid_le12"] > 0)
        _require(c20_dec_desc["n_copies_heavy_le5"] == 0 and c20_dec_desc["n_copies_centroid_le12"] == 0 and mw_acc_5a == 0 and mw_acc_12a == 0,
                 "DECOY_ACCIDENTAL_NATIVE")

        # Case-2 Comparison-Scoped Masks (Codex #1 §184.3):
        #   - M3: union of {Clean, Contam20, PermNull} endpoints (Eligibility Gate & 48-cell series)
        #   - R_W: Mismatch_W own endpoints (16-cell W descriptive Fnat)
        #   - M4: union of all 4 conditions (descriptive 4-condition sensitivity table)
        m3_conds = (cond_map["Clean"], cond_map["Contam20"], cond_map["PermNull"])
        e3_prot = sorted({p for plist in m3_conds for p, _ in plist})
        e3_rna = sorted({r for plist in m3_conds for _, r in plist})
        ew_prot = sorted({p for p, _ in cond_map["Mismatch_W"]})
        ew_rna = sorted({r for _, r in cond_map["Mismatch_W"]})
        e4_prot = sorted(set(e3_prot) | set(ew_prot))
        e4_rna = sorted(set(e3_rna) | set(ew_rna))

        def _filter_with_ep(contacts: Set[Tuple[int, int]], ep_p: Sequence[int], ep_r: Sequence[int], margin: int) -> Set[Tuple[int, int]]:
            return {
                (p, r) for (p, r) in contacts
                if not (any(abs(p - ep) <= margin for ep in ep_p) or any(abs(r - er) <= margin for er in ep_r))
            }

        def _compute_mask_table(ep_p: Sequence[int], ep_r: Sequence[int]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any], Dict[str, Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]]]:
            per_if: Dict[str, Dict[str, Any]] = {}
            sets_by_if: Dict[str, Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]] = {}
            p_tot, p_2, p_4 = 0, 0, 0
            for ikey, cset in sorted(s_native_5a.items()):
                k2 = _filter_with_ep(cset, ep_p, ep_r, 2)
                k4 = _filter_with_ep(cset, ep_p, ep_r, 4)
                _require(k4.issubset(k2) and k2.issubset(cset), "MASK_NESTING_VIOLATION")
                sets_by_if[ikey] = (k2, k4)
                tn, n2, n4 = len(cset), len(k2), len(k4)
                p_tot += tn; p_2 += n2; p_4 += n4
                per_if[ikey] = {
                    "total_native_5A": tn,
                    "kept_pm2": n2, "excluded_pm2": tn - n2,
                    "kept_pm4": n4, "excluded_pm4": tn - n4,
                    "support_status_pm2": _support_status(n2),
                    "support_status_pm4": _support_status(n4),
                }
            pooled = {
                "total_native_5A": p_tot,
                "kept_pm2": p_2, "excluded_pm2": p_tot - p_2,
                "kept_pm4": p_4, "excluded_pm4": p_tot - p_4,
                "support_status_pm2": _support_status(p_2),
                "support_status_pm4": _support_status(p_4),
            }
            return per_if, pooled, sets_by_if

        m3_if, m3_pool, m3_sets = _compute_mask_table(e3_prot, e3_rna)
        rw_if, rw_pool, rw_sets = _compute_mask_table(ew_prot, ew_rna)
        m4_if, m4_pool, m4_sets = _compute_mask_table(e4_prot, e4_rna)

        # Mandatory mathematical inclusion invariants across ALL interfaces & both margins (Codex #1 §184.3):
        #   R4 <= R3 <= S_native_5A  AND  R4 <= R_W <= S_native_5A
        for ikey in sorted(s_native_5a.keys()):
            r3_2, r3_4 = m3_sets[ikey]
            rw_2, rw_4 = rw_sets[ikey]
            r4_2, r4_4 = m4_sets[ikey]
            _require(r4_2.issubset(r3_2) and r4_2.issubset(rw_2), "MASK_NESTING_VIOLATION")
            _require(r4_4.issubset(r3_4) and r4_4.issubset(rw_4), "MASK_NESTING_VIOLATION")
            _require(r4_2 == (r3_2 & rw_2) and r4_4 == (r3_4 & rw_4), "MASK_NESTING_VIOLATION")

        # Case-2 Eligibility Gate: strictly M3 pooled +-2 >= 15 AND M3 pooled +-4 >= 10!
        pkt_eligible = bool(m3_pool["kept_pm2"] >= MIN_KEPT_PM2 and m3_pool["kept_pm4"] >= MIN_KEPT_PM4)
        if not pkt_eligible:
            eligibility_failures.append(f"{target_id}/{pkt_id}")

        packets_sealed[pkt_id] = {
            "conditions": cond_sealed_details,
            "contam20_slot_idx": 4,
            "permnull_derangement": perm_tuple_by_pkt[pkt_id],
            "accidental_native_accounting": {
                "permnull_n_heavy_le5": pn_acc_5a,
                "permnull_n_centroid_le12": pn_acc_12a,
                "permnull_n_joint_5A_and_12A": pn_acc_joint,
                "contam20_decoy_slot4_heavy_le5": c20_dec_desc["n_copies_heavy_le5"],
                "mismatch_w_n_heavy_le5": mw_acc_5a,
                "mismatch_w_n_centroid_le12": mw_acc_12a,
            },
            "mask_M3_primary_3cond": {
                "scope": "Clean, Contam20, PermNull (48 cells) + Case-2 Eligibility Gate; NEVER apply to Mismatch_W as unrestrained",
                "endpoints": {"prot_res_1based": e3_prot, "rna_res_1based": e3_rna},
                "per_interface_denominators": m3_if,
                "pooled_denominators": m3_pool,
            },
            "mask_RW_mismatch_own": {
                "scope": "Mismatch_W own-mask descriptive Fnat vs identically R_W-masked Base (16 cells)",
                "endpoints": {"prot_res_1based": ew_prot, "rna_res_1based": ew_rna},
                "per_interface_denominators": rw_if,
                "pooled_denominators": rw_pool,
            },
            "mask_M4_4cond_sensitivity": {
                "scope": "4-condition union descriptive sensitivity table (includes cells below Case-1 15/10 gate)",
                "endpoints": {"prot_res_1based": e4_prot, "rna_res_1based": e4_rna},
                "per_interface_denominators": m4_if,
                "pooled_denominators": m4_pool,
                "would_pass_case1_m4_15_10": bool(m4_pool["kept_pm2"] >= MIN_KEPT_PM2 and m4_pool["kept_pm4"] >= MIN_KEPT_PM4),
            },
            "mask_inclusion_invariants_verified": True,
            "per_interface_denominators": m3_if,
            "pooled_denominators": m3_pool,
            "packet_eligible": pkt_eligible,
        }

    # Independent per-run OS entropy shuffle in real mode; explicit synthetic seed in self-test
    _require(len(all_8_records) == N_PACKETS * 4, "BAD_PACKET_COUNT")
    if opaque_order_seed_override is not None:
        order_seed_u64 = int(opaque_order_seed_override)
        order_entropy_mode = "explicit_synthetic_seed"
        order_entropy_sha = _sha256_bytes(str(order_seed_u64).encode("ascii"))
    else:
        ent_bytes = os.urandom(32)
        order_seed_u64 = int.from_bytes(ent_bytes[:8], "big")
        order_entropy_mode = "os_urandom_per_run"
        order_entropy_sha = _sha256_bytes(ent_bytes)

    rng_op = np.random.Generator(np.random.PCG64(order_seed_u64))
    perm_op = rng_op.permutation(len(all_8_records)).tolist()

    blind_packets_list: List[Dict[str, Any]] = []
    opaque_to_sealed: Dict[str, Dict[str, Any]] = {}
    for slot_idx, rec_idx in enumerate(perm_op, start=1):
        rec = all_8_records[rec_idx]
        op_id = f"{target_id}_OP_{slot_idx:02d}"
        blind_packets_list.append({
            "opaque_packet_id": op_id,
            "target": target_id,
            "d_max_A": RESTRAINT_DMAX_A,
            "restraints": rec["restraints_blind"],
        })
        opaque_to_sealed[op_id] = {
            "packet_id": rec["packet_id"],
            "condition": rec["condition"],
        }

    return {
        "target": target_id,
        "target_eligible": len(eligibility_failures) == 0,
        "eligibility_failures": eligibility_failures,
        "entity_layout": {
            "prot_entity_idx": prot_ent,
            "rna_entity_idx": rna_ent,
            "prot_length": l_prot,
            "rna_length": l_rna,
        },
        "parse_audit": parsed["parse_audit"],
        "polymer_inventory_source": parsed["polymer_inventory_source"],
        "entity_asyms": {str(k): v for k, v in parsed["entity_asyms"].items()},
        "asym_to_auth": parsed["asym_to_auth"],
        "resolved_counts": parsed["resolved_counts"],
        "missing_residues": parsed["missing_residues"],
        "missing_residues_counts": {k: len(v) for k, v in parsed["missing_residues"].items()},
        "pool_sizes": {
            "scoring_native_5A_per_interface": {k: len(v) for k, v in sorted(s_native_5a.items())},
            "scoring_native_5A_entity_union": len(native_union),
            "build_pool_same_copy_joint_5A_12A": len(c_build),
            "cross_copy_union_only_excluded_count": len(pools["cross_copy_union_only_excluded"]),
            "cross_copy_union_only_excluded_pairs": [[p, r] for (p, r) in pools["cross_copy_union_only_excluded"]],
            "decoy_pool_all_copies_ge30A": len(d_decoy_30a),
        },
        "c_build_full_per_copy_audit": pools["c_build_audit"],
        "cross_packet_clean_endpoint_reuse": {
            "shared_prot_res_1based": shared_p_clean,
            "shared_rna_res_1based": shared_r_clean,
            "n_shared_prot": len(shared_p_clean),
            "n_shared_rna": len(shared_r_clean),
        },
        "cross_packet_disjointness_verified": True,
        "opaque_order_audit": {
            "entropy_mode": order_entropy_mode,
            "entropy_sha256": order_entropy_sha,
            "structural_inferability_note": "Blind packets omit condition labels, chains, native distances, coordinates, and denominators; cross-packet endpoint overlap remains structurally observable and is disclosed per Addendum v1.1.",
        },
        "packets": packets_sealed,
        "opaque_id_mapping": opaque_to_sealed,
        "blind_packets": blind_packets_list,
    }


# ---------------------------------------------------------------------------
# Strict Blind Schema, Zero-Leakage Scan & Single Atomic Parent-Dir Commit
# ---------------------------------------------------------------------------

def validate_blind_payload_schema(
    blind_payload: Mapping[str, Any],
    expected_target_layouts: Mapping[str, Mapping[str, int]],
) -> None:
    _require(set(blind_payload.keys()) == ALLOWED_BLIND_TOP_KEYS, "BLIND_SCHEMA_VIOLATION")
    targets_obj = blind_payload["targets"]
    _require(isinstance(targets_obj, Mapping) and set(targets_obj.keys()) == set(expected_target_layouts.keys()), "BLIND_SCHEMA_VIOLATION")

    for tid, layout in sorted(expected_target_layouts.items()):
        pkts = targets_obj[tid]
        _require(isinstance(pkts, list) and len(pkts) == N_PACKETS * 4, "BLIND_SCHEMA_VIOLATION")
        expected_ids = {f"{tid}_OP_{i:02d}" for i in range(1, N_PACKETS * 4 + 1)}
        seen_op: Set[str] = set()
        id_pat = re.compile(rf"^{re.escape(tid)}_OP_0[1-8]$")
        for pkt in pkts:
            _require(isinstance(pkt, Mapping) and set(pkt.keys()) == ALLOWED_BLIND_PACKET_KEYS, "BLIND_SCHEMA_VIOLATION")
            op_id = pkt["opaque_packet_id"]
            _require(isinstance(op_id, str) and bool(id_pat.match(op_id)) and op_id not in seen_op, "BLIND_SCHEMA_VIOLATION")
            seen_op.add(op_id)
            _require(pkt["target"] == tid and isinstance(pkt["d_max_A"], (int, float)) and not isinstance(pkt["d_max_A"], bool) and float(pkt["d_max_A"]) == RESTRAINT_DMAX_A, "BLIND_SCHEMA_VIOLATION")
            rems = pkt["restraints"]
            _require(isinstance(rems, list) and len(rems) == K_RESTRAINTS, "BLIND_SCHEMA_VIOLATION")
            p_set: Set[int] = set()
            r_set: Set[int] = set()
            for gi, r in enumerate(rems):
                _require(isinstance(r, Mapping) and set(r.keys()) == ALLOWED_BLIND_RESTRAINT_KEYS, "BLIND_SCHEMA_VIOLATION")
                _require(_is_strict_int(r["group_id"]) and r["group_id"] == gi, "BLIND_SCHEMA_VIOLATION")
                _require(_is_strict_int(r["prot_entity_idx"]) and r["prot_entity_idx"] == layout["prot_entity_idx"], "BLIND_SCHEMA_VIOLATION")
                _require(_is_strict_int(r["rna_entity_idx"]) and r["rna_entity_idx"] == layout["rna_entity_idx"], "BLIND_SCHEMA_VIOLATION")
                pr, rr = r["prot_res_1based"], r["rna_res_1based"]
                _require(_is_strict_int(pr) and 1 <= pr <= layout["prot_length"], "BLIND_SCHEMA_VIOLATION")
                _require(_is_strict_int(rr) and 1 <= rr <= layout["rna_length"], "BLIND_SCHEMA_VIOLATION")
                _require(isinstance(r["d_max_A"], (int, float)) and not isinstance(r["d_max_A"], bool) and float(r["d_max_A"]) == RESTRAINT_DMAX_A, "BLIND_SCHEMA_VIOLATION")
                p_set.add(pr)
                r_set.add(rr)
            _require(len(p_set) == K_RESTRAINTS and len(r_set) == K_RESTRAINTS, "BLIND_SCHEMA_VIOLATION")
        _require(seen_op == expected_ids, "BLIND_SCHEMA_VIOLATION")


def scan_blind_text_for_leakage(text: str) -> None:
    low = text.lower()
    for tok in FORBIDDEN_BLIND_TOKENS:
        if tok in low:
            raise Stage1BError("BLIND_LEAKAGE_DETECTED")


def commit_sanitized_failure_dir(out_root: Path, internal_code: str, script_sha: str) -> Tuple[Dict[str, Any], str, str]:
    """Atomically commit single-file directory with ONLY sanitized 0444 RUN_FAILED.json.

    Outer temp dir stays 0700 throughout; JSON + stdout + stderr are ALL mapped to
    EXTERNAL_PUBLIC_FAILURE_CODES and scanned for zero leakage BEFORE single atomic rename!
    """
    pub_code = map_internal_to_public_failure_code(internal_code)
    payload = {
        "schema": "phase5_card4_stage1b_run_failed_v1",
        "STAGE1B_ELIGIBILITY_PASS": False,
        "blind_deliverables_published": False,
        "failure_code": pub_code,
        "script_sha256": script_sha,
    }
    _require(set(payload.keys()) == ALLOWED_RUN_FAILED_KEYS, "STAGING_VERIFY_FAILED")
    txt = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    summary_stdout = f"STAGE1B_DONE pass=False blind_published=False failure_code={pub_code}"
    summary_stderr = f"STAGE1B_ERROR:{pub_code}"
    # Scan ALL THREE outputs BEFORE creating/committing directory!
    scan_blind_text_for_leakage(txt)
    scan_blind_text_for_leakage(summary_stdout)
    scan_blind_text_for_leakage(summary_stderr)

    out_root.parent.mkdir(parents=True, exist_ok=True)
    outer_tmp = Path(tempfile.mkdtemp(prefix=".stage1b_fail_outer_", dir=str(out_root.parent)))
    os.chmod(outer_tmp, 0o700)
    try:
        payload_dir = outer_tmp / "payload"
        payload_dir.mkdir(mode=0o755)
        rf = payload_dir / "RUN_FAILED.json"
        rf.write_bytes(txt.encode("utf-8"))
        os.chmod(rf, 0o444)
        os.chmod(payload_dir, 0o755)
        cur_uid, cur_gid = os.getuid(), os.getgid()
        st_p = payload_dir.stat()
        st_rf = rf.stat()
        _require(sorted(p.name for p in payload_dir.iterdir()) == ["RUN_FAILED.json"], "STAGING_VERIFY_FAILED")
        _require(stat.S_IMODE(st_p.st_mode) == 0o755 and st_p.st_uid == cur_uid and st_p.st_gid == cur_gid, "STAGING_VERIFY_FAILED")
        _require(stat.S_IMODE(st_rf.st_mode) == 0o444 and st_rf.st_uid == cur_uid and st_rf.st_gid == cur_gid, "STAGING_VERIFY_FAILED")
        os.rename(payload_dir, out_root)
    except Exception:
        shutil.rmtree(outer_tmp, ignore_errors=True)
        raise
    # Irrevocable commit point reached: best-effort cleanup of empty 0700 outer dir NEVER alters committed result!
    try:
        outer_tmp.rmdir()
    except OSError:
        pass
    return payload, summary_stdout, summary_stderr


def publish_stage1b_bundle_atomic(
    out_root: Path,
    target_results: Mapping[str, Dict[str, Any]],
    source_meta: Mapping[str, Any],
    *,
    expected_target_layouts: Mapping[str, Mapping[str, int]],
    is_real_mode: bool,
    injected_blind_corruptor: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[Dict[str, Any], str, str]:
    """Single atomic parent-dir commit: returns (result_dict, summary_stdout, summary_stderr)."""
    _require(not out_root.exists(), "OUT_EXISTS")
    out_root.parent.mkdir(parents=True, exist_ok=True)
    script_sha = _sha256_bytes(Path(__file__).resolve().read_bytes())

    # Check exact expected targets and eligibility across ALL targets first (one-vote failure!)
    if set(target_results.keys()) != set(expected_target_layouts.keys()):
        return commit_sanitized_failure_dir(out_root, "BLIND_SCHEMA_VIOLATION", script_sha)
    if any(not target_results[tid]["target_eligible"] for tid in sorted(target_results.keys())):
        return commit_sanitized_failure_dir(out_root, "ELIGIBILITY_ONE_VOTE_FAILURE", script_sha)

    outer_tmp = Path(tempfile.mkdtemp(prefix=".stage1b_outer_", dir=str(out_root.parent)))
    os.chmod(outer_tmp, 0o700)
    try:
        payload_dir = outer_tmp / "payload"
        payload_dir.mkdir(mode=0o700)
        st_sealed = payload_dir / "stage1b_sealed_audit_v1"
        st_blind = payload_dir / "stage1b_blind_packets_v1"
        st_sealed.mkdir(mode=0o700)
        st_blind.mkdir(mode=0o755)

        blind_payload: Dict[str, Any] = {
            "schema": "phase5_card4_stage1b_opaque_packets_blind_v1",
            "governing_documents": dict(GOVERNING_SHAS),
            "script_sha256": script_sha,
            "targets": {tid: copy.deepcopy(target_results[tid]["blind_packets"]) for tid in sorted(target_results.keys())},
        }
        if injected_blind_corruptor is not None:
            injected_blind_corruptor(blind_payload)

        # Validate strictly against INDEPENDENT expected_target_layouts!
        validate_blind_payload_schema(blind_payload, expected_target_layouts)
        blind_txt = json.dumps(blind_payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        scan_blind_text_for_leakage(blind_txt)
        blind_bytes = blind_txt.encode("utf-8")
        blind_sha = _sha256_bytes(blind_bytes)

        blind_manifest_payload = {
            "schema": "phase5_card4_stage1b_blind_manifest_v1",
            "script_sha256": script_sha,
            "blind_packets_file": "stage1b_opaque_packets_blind.json",
            "blind_packets_size_bytes": len(blind_bytes),
            "blind_packets_sha256": blind_sha,
            "zero_leakage_scan_passed": True,
            "n_targets": len(target_results),
            "n_opaque_packets_per_target": {tid: len(target_results[tid]["blind_packets"]) for tid in sorted(target_results.keys())},
        }
        _require(set(blind_manifest_payload.keys()) == ALLOWED_BLIND_MANIFEST_KEYS, "BLIND_SCHEMA_VIOLATION")
        blind_man_txt = json.dumps(blind_manifest_payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        scan_blind_text_for_leakage(blind_man_txt)
        blind_man_bytes = blind_man_txt.encode("utf-8")
        blind_man_sha = _sha256_bytes(blind_man_bytes)

        f_bp = st_blind / "stage1b_opaque_packets_blind.json"
        f_bm = st_blind / "BLIND_MANIFEST.json"
        f_bp.write_bytes(blind_bytes)
        f_bm.write_bytes(blind_man_bytes)
        os.chmod(f_bp, 0o444)
        os.chmod(f_bm, 0o444)

        sealed_payload = {
            "schema": "phase5_card4_stage1b_case2_sealed_packet_manifest_v1",
            "STAGE1B_ELIGIBILITY_PASS": True,
            "is_real_mode": bool(is_real_mode),
            "governing_documents": GOVERNING_SHAS,
            "script_sha256": script_sha,
            "runtime_versions": {
                "python": sys.version.split()[0],
                "gemmi": gemmi.__version__,
                "numpy": np.__version__,
                "torch": torch.__version__,
            },
            "source_inputs": source_meta,
            "blind_deliverable_sha256": blind_sha,
            "blind_manifest_sha256": blind_man_sha,
            "targets": {
                tid: {k: v for k, v in rec.items() if k != "blind_packets"}
                for tid, rec in sorted(target_results.items())
            },
        }
        sealed_bytes = (json.dumps(sealed_payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        sealed_sha = _sha256_bytes(sealed_bytes)

        cur_uid, cur_gid = os.getuid(), os.getgid()
        pub_manifest = {
            "schema": "phase5_card4_stage1b_case2_publish_manifest_v1",
            "STAGE1B_ELIGIBILITY_PASS": True,
            "script_sha256": script_sha,
            "out_root": str(out_root),
            "owner_uid": cur_uid,
            "owner_gid": cur_gid,
            "sealed_dir": {
                "name": "stage1b_sealed_audit_v1",
                "mode": "0o700",
                "files": {
                    "stage1b_sealed_packet_manifest.json": {"size_bytes": len(sealed_bytes), "sha256": sealed_sha, "mode": "0o444"},
                },
            },
            "blind_dir": {
                "name": "stage1b_blind_packets_v1",
                "mode": "0o755",
                "files": {
                    "stage1b_opaque_packets_blind.json": {"size_bytes": len(blind_bytes), "sha256": blind_sha, "mode": "0o444"},
                    "BLIND_MANIFEST.json": {"size_bytes": len(blind_man_bytes), "sha256": blind_man_sha, "mode": "0o444"},
                },
            },
        }
        pub_bytes = (json.dumps(pub_manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        pub_sha = _sha256_bytes(pub_bytes)

        f_sm = st_sealed / "stage1b_sealed_packet_manifest.json"
        f_pm = st_sealed / "PUBLISH_MANIFEST.json"
        f_sm.write_bytes(sealed_bytes)
        f_pm.write_bytes(pub_bytes)
        os.chmod(f_sm, 0o444)
        os.chmod(f_pm, 0o444)
        os.chmod(st_sealed, 0o700)
        os.chmod(st_blind, 0o755)
        os.chmod(payload_dir, 0o755)

        # Verify ALL modes, owners, inventory, digests & stdout summary WHILE outer_tmp stays 0700!
        _require(stat.S_IMODE(outer_tmp.stat().st_mode) == 0o700, "STAGING_VERIFY_FAILED")
        _require(sorted(p.name for p in payload_dir.iterdir()) == ["stage1b_blind_packets_v1", "stage1b_sealed_audit_v1"], "STAGING_VERIFY_FAILED")
        _require(sorted(p.name for p in st_blind.iterdir()) == ["BLIND_MANIFEST.json", "stage1b_opaque_packets_blind.json"], "STAGING_VERIFY_FAILED")
        _require(sorted(p.name for p in st_sealed.iterdir()) == ["PUBLISH_MANIFEST.json", "stage1b_sealed_packet_manifest.json"], "STAGING_VERIFY_FAILED")
        for d_chk, exp_mode in ((payload_dir, 0o755), (st_sealed, 0o700), (st_blind, 0o755)):
            st_d = d_chk.stat()
            _require(stat.S_IMODE(st_d.st_mode) == exp_mode and st_d.st_uid == cur_uid and st_d.st_gid == cur_gid, "STAGING_VERIFY_FAILED")
        for f_chk, exp_sha in ((f_bp, blind_sha), (f_bm, blind_man_sha), (f_sm, sealed_sha), (f_pm, pub_sha)):
            st_f = f_chk.stat()
            _require(stat.S_IMODE(st_f.st_mode) == 0o444 and st_f.st_uid == cur_uid and st_f.st_gid == cur_gid, "STAGING_VERIFY_FAILED")
            _require(_sha256_bytes(f_chk.read_bytes()) == exp_sha, "STAGING_VERIFY_FAILED")

        # Prepare return dict & summary strings strictly BEFORE irrevocable commit point!
        result_ok = {
            "STAGE1B_ELIGIBILITY_PASS": True,
            "blind_deliverables_published": True,
            "sealed_manifest_sha256": sealed_sha,
            "blind_packets_sha256": blind_sha,
            "blind_manifest_sha256": blind_man_sha,
            "publish_manifest_sha256": pub_sha,
        }
        summary = f"STAGE1B_DONE pass=True blind_published=True blind_sha={blind_sha}"
        scan_blind_text_for_leakage(summary)

        # SINGLE ATOMIC COMMIT OF INNER PAYLOAD DIR (irrevocable commit point!)
        os.rename(payload_dir, out_root)
    except Stage1BError as exc:
        shutil.rmtree(outer_tmp, ignore_errors=True)
        return commit_sanitized_failure_dir(out_root, exc.code, script_sha)
    except Exception:
        shutil.rmtree(outer_tmp, ignore_errors=True)
        return commit_sanitized_failure_dir(out_root, "UNEXPECTED_INTERNAL_ERROR", script_sha)

    # Best-effort cleanup of empty 0700 outer dir NEVER triggers second commit or alters committed result!
    try:
        outer_tmp.rmdir()
    except OSError:
        pass
    return result_ok, summary, ""


def execute_stage1b_pipeline(
    out_root: Path,
    *,
    build_fn: Callable[[], Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]],
    post_read_check_fn: Callable[[], None],
    expected_target_layouts: Mapping[str, Mapping[str, int]],
    is_real_mode: bool,
) -> Tuple[Dict[str, Any], str, str]:
    """Isolated read+build+post_read_check BEFORE deciding which tree (success vs RUN_FAILED) to commit!"""
    _require(not out_root.exists(), "OUT_EXISTS")
    script_sha = _sha256_bytes(Path(__file__).resolve().read_bytes())
    built_ok = False
    target_results: Dict[str, Dict[str, Any]] = {}
    source_meta: Dict[str, Any] = {}
    fail_code: Optional[str] = None

    try:
        target_results, source_meta = build_fn()
        post_read_check_fn()
        built_ok = True
    except Stage1BError as exc:
        fail_code = exc.code
        try:
            post_read_check_fn()
        except Stage1BError as exc2:
            fail_code = exc2.code
        except Exception:
            fail_code = "UNEXPECTED_INTERNAL_ERROR"
    except Exception:
        fail_code = "UNEXPECTED_INTERNAL_ERROR"
        try:
            post_read_check_fn()
        except Exception:
            pass

    if not built_ok:
        return commit_sanitized_failure_dir(out_root, fail_code or "UNEXPECTED_INTERNAL_ERROR", script_sha)

    return publish_stage1b_bundle_atomic(
        out_root, target_results, source_meta,
        expected_target_layouts=expected_target_layouts,
        is_real_mode=is_real_mode,
    )


# ---------------------------------------------------------------------------
# Synthetic mmCIF Generator & Full Zero-Data Test Suite (P1-P5, N1-N13)
# ---------------------------------------------------------------------------

def _make_synthetic_cif_gz(
    entities: Sequence[Tuple[str, str, str]],
    atom_rows: Sequence[Tuple[str, str, str, str, str, str, str, str, str, str, float, float, float]],
    *,
    include_poly_scheme: bool = True,
    scheme_asyms: Sequence[Tuple[str, str, int]] = (),
    omit_model_col: bool = False,
    omit_scheme_entity_col: bool = False,
) -> bytes:
    lines = ["data_SYNTH", "#", "loop_", "_entity_poly.entity_id", "_entity_poly.type", "_entity_poly.pdbx_seq_one_letter_code_can"]
    for eid, seq, ptype in entities:
        lines.append(f"{eid} {ptype} {seq}")
    if include_poly_scheme and scheme_asyms:
        lines += ["#", "loop_", "_pdbx_poly_seq_scheme.asym_id"]
        if not omit_scheme_entity_col:
            lines.append("_pdbx_poly_seq_scheme.entity_id")
        lines += ["_pdbx_poly_seq_scheme.seq_id", "_pdbx_poly_seq_scheme.mon_id"]
        seq_map = {eid: seq for eid, seq, _ in entities}
        inv_aa = {v: k for k, v in AA3_TO_1.items()}
        for asym, eid, length in scheme_asyms:
            s = seq_map[eid]
            is_prot = any(e == eid and pt == "polypeptide(L)" for e, _, pt in entities)
            for idx1 in range(1, length + 1):
                mon = inv_aa[s[idx1 - 1]] if is_prot else s[idx1 - 1]
                if omit_scheme_entity_col:
                    lines.append(f"{asym} {idx1} {mon}")
                else:
                    lines.append(f"{asym} {eid} {idx1} {mon}")
    lines += ["#", "loop_", "_atom_site.group_PDB", "_atom_site.id"]
    if not omit_model_col:
        lines.append("_atom_site.pdbx_PDB_model_num")
    lines += [
        "_atom_site.label_entity_id", "_atom_site.label_asym_id", "_atom_site.auth_asym_id",
        "_atom_site.label_seq_id", "_atom_site.label_comp_id", "_atom_site.label_atom_id",
        "_atom_site.type_symbol", "_atom_site.label_alt_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
    ]
    for i, r in enumerate(atom_rows, start=1):
        grp, mod, eid, asym, aasym, sid, comp, aname, elem, alt, x, y, z = r
        aq = f'"{aname}"' if "'" in aname else aname
        if omit_model_col:
            lines.append(f"{grp} {i} {eid} {asym} {aasym} {sid} {comp} {aq} {elem} {alt} {x:.8f} {y:.8f} {z:.8f}")
        else:
            lines.append(f"{grp} {i} {mod} {eid} {asym} {aasym} {sid} {comp} {aq} {elem} {alt} {x:.8f} {y:.8f} {z:.8f}")
    return gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), mtime=0)


def _build_well_separated_synthetic_complex(
    n_prot: int = 160,
    n_rna: int = 160,
    *,
    homodimer: bool = False,
    rna_first: bool = False,
    swap_ab: bool = False,
    n_contacts_a: int = 100,
    n_contacts_b: int = 100,
    inject_all_close_for_accidental: bool = False,
    add_edge_cases: bool = False,
) -> Tuple[List[Dict[str, Any]], bytes]:
    seq_p, seq_r = "A" * n_prot, "G" * n_rna
    p_ent_rec = {"entity_type": "proteinChain", "count": 2 if homodimer else 1, "length": n_prot, "sequence": seq_p}
    r_ent_rec = {"entity_type": "rnaSequence", "count": 1, "length": n_rna, "sequence": seq_r}
    if rna_first:
        inp_seqs = [r_ent_rec, p_ent_rec]
        eid_r, eid_p = "1", "2"
        entities = [("1", seq_r, "polyribonucleotide"), ("2", seq_p, "polypeptide(L)")]
    else:
        inp_seqs = [p_ent_rec, r_ent_rec]
        eid_p, eid_r = "1", "2"
        entities = [("1", seq_p, "polypeptide(L)"), ("2", seq_r, "polyribonucleotide")]

    rows: List[Tuple[str, str, str, str, str, str, str, str, str, str, float, float, float]] = []

    def _add_res(eid: str, asym: str, res1: int, is_prot: bool, base_xyz: Tuple[float, float, float], grp: str = "ATOM", alt: str = ".") -> None:
        comp = "ALA" if is_prot else "G"
        x, y, z = base_xyz
        if is_prot:
            rows.append((grp, "1", eid, asym, asym, str(res1), comp, "CA", "C", alt, x, y, z))
            rows.append((grp, "1", eid, asym, asym, str(res1), comp, "CB", "C", alt, x + 0.5, y, z))
        else:
            rows.append((grp, "1", eid, asym, asym, str(res1), comp, "C1'", "C", alt, x, y, z))
            rows.append((grp, "1", eid, asym, asym, str(res1), comp, "P", "P", alt, x + 0.5, y, z))

    cz = max(n_contacts_a, n_contacts_b if homodimer else 0)
    for r in range(1, n_rna + 1):
        if r <= cz:
            pos = (0.01 * r, 0.0, 0.0) if inject_all_close_for_accidental else (10.0 * r, 0.0, 0.0)
        else:
            pos = (10.0 * (r - cz), 500.0, 0.0)
        _add_res(eid_r, "C", r, False, pos)

    asym_a = "B" if (homodimer and swap_ab) else "A"
    asym_b = "A" if (homodimer and swap_ab) else "B"

    for p in range(1, n_prot + 1):
        if add_edge_cases and p == n_prot:
            continue
        if p <= n_contacts_a:
            pos = (0.01 * p, 3.0, 0.0) if inject_all_close_for_accidental else (10.0 * p, 4.0, 0.0)
            _add_res(eid_p, asym_a, p, True, pos)
        else:
            _add_res(eid_p, asym_a, p, True, (10.0 * (p - cz), -500.0, 0.0))

    if homodimer:
        for p in range(1, n_prot + 1):
            if p <= n_contacts_b:
                _add_res(eid_p, asym_b, p, True, (10.0 * p, -4.0, 0.0))
            else:
                _add_res(eid_p, asym_b, p, True, (10.0 * (p - cz), -600.0, 0.0))

    if add_edge_cases:
        rows.append(("ATOM", "1", eid_p, asym_a, asym_a, "1", "ALA", "HA", "H", ".", 10.0, 4.0, 0.0))
        rows.append(("ATOM", "1", eid_p, asym_a, asym_a, "1", "ALA", "DA", "D", ".", 10.0, 4.0, 0.0))
        rows.append(("HETATM", "1", "99", "Z", "Z", ".", "MG", "MG", "MG", ".", 0.0, 0.0, 0.0))
        rows.append(("ATOM", "2", eid_p, asym_a, asym_a, "1", "ALA", "CA", "C", ".", 999.0, 999.0, 999.0))
        rows.append(("ATOM", "1", eid_p, asym_a, asym_a, "1", "ALA", "CA", "C", "B", 999.0, 999.0, 999.0))
        rows.append(("ATOM", "1", eid_p, asym_a, asym_a, "157", "ALA", "N", "N", "B", 999.0, -500.0, 0.0))
        rows.append(("ATOM", "1", eid_p, asym_a, asym_a, "157", "ALA", "N", "N", "A", 570.0, -500.0, 0.0))
        rows.append(("HETATM", "1", eid_p, asym_a, asym_a, "159", "MSE", "SE", "SE", ".", 590.0, -500.0, 1.0))
        rows.append(("HETATM", "1", eid_p, asym_a, asym_a, "158", "ALA", "N", "N", "?", 580.0, -500.0, 1.0))

    scheme = [(asym_a, eid_p, n_prot), ("C", eid_r, n_rna)]
    if homodimer:
        scheme = sorted([(asym_a, eid_p, n_prot), (asym_b, eid_p, n_prot), ("C", eid_r, n_rna)])
    return inp_seqs, _make_synthetic_cif_gz(entities, rows, include_poly_scheme=True, scheme_asyms=scheme)


def _cleanup_ro_tree(root_p: Path) -> None:
    if not root_p.exists():
        return
    for dirpath, _, filenames in os.walk(root_p):
        os.chmod(dirpath, 0o700)
        for fn in filenames:
            os.chmod(Path(dirpath) / fn, 0o600)
    shutil.rmtree(root_p)


def run_synthetic_self_test() -> Dict[str, Any]:
    """Complete zero-data nobody synthetic positive (P1-P5) & negative (N1-N13) suite."""
    _require(os.getuid() == 65534 and os.getgid() == 65534, "UID_MUST_BE_NOBODY")

    gov_verified: Dict[str, str] = {}
    for fname, exp_sha in GOVERNING_SHAS.items():
        actual = _sha256_bytes((C4_DIR / fname).read_bytes())
        _require(actual == exp_sha, "GOVERNING_SHA_MISMATCH")
        gov_verified[fname] = actual

    net_blocked = False
    try:
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)
    except RuntimeError as exc:
        net_blocked = "NETWORK_HARD_BLOCKED_IN_STAGE1B" in str(exc)
    _require(net_blocked, "NET_BLOCK_FAIL")

    results: Dict[str, Any] = {}

    # --- P1: Real extract_contact_and_decoy_pools path for FP64 boundaries + cross-copy union-only exclusion ---
    seq_p1, seq_r1 = "A" * 9, "G" * 9
    inp_p1 = [
        {"entity_type": "proteinChain", "count": 2, "length": 9, "sequence": seq_p1},
        {"entity_type": "rnaSequence", "count": 1, "length": 9, "sequence": seq_r1},
    ]
    rows_p1 = []
    # Diag pairs (i, i) well-separated along y = 100*(i-1) so off-diagonal pairs are >= 100 A:
    # 1: A=(heavy 4.999999, cent 4.999999), B far -> S5 & C_build
    # 2: A=(heavy 5.000000, cent 5.000000), B far -> S5 & C_build
    # 3: A=(heavy 5.000001, cent 5.000001), B far -> NOT S5
    # 4: A=(heavy 4.0, cent 12.000000), B far -> S5 & C_build
    # 5: A=(heavy 4.0, cent 12.000001), B far -> S5 ONLY, NOT C_build
    # 6: A=(heavy 29.999999, cent 29.999999), B=(40,40) -> NOT decoy
    # 7: A=(heavy 30.000000, cent 30.000000), B=(30.000000,30.000000) -> IN decoy
    # 8: A=(heavy 30.000001, cent 30.000001), B=(35,35) -> IN decoy
    # 9: CROSS-COPY WITNESS ONLY: A=(heavy 4.5 <= 5, cent 14.0 > 12), B=(heavy 6.0 > 5, cent 10.0 <= 12) -> IN S5, EXCLUDED from same-copy joint C_build!
    specs_p1 = [
        (1, [(0.0, 0.0, 0.0)], [(50.0, 0.0, 0.0)], [(4.999999, 0.0, 0.0)]),
        (2, [(0.0, 100.0, 0.0)], [(50.0, 100.0, 0.0)], [(5.000000, 100.0, 0.0)]),
        (3, [(0.0, 200.0, 0.0)], [(50.0, 200.0, 0.0)], [(5.000001, 200.0, 0.0)]),
        (4, [(0.0, 300.0, 0.0), (-16.0, 300.0, 0.0)], [(50.0, 300.0, 0.0)], [(4.0, 300.0, 0.0)]),
        (5, [(0.0, 400.0, 0.0), (-16.000002, 400.0, 0.0)], [(50.0, 400.0, 0.0)], [(4.0, 400.0, 0.0)]),
        (6, [(0.0, 500.0, 0.0)], [(-40.0, 500.0, 0.0)], [(29.999999, 500.0, 0.0)]),
        (7, [(0.0, 600.0, 0.0)], [(-30.000000, 600.0, 0.0)], [(30.000000, 600.0, 0.0)]),
        (8, [(0.0, 700.0, 0.0)], [(-35.0, 700.0, 0.0)], [(30.000001, 700.0, 0.0)]),
        (9, [(0.0, 800.0, 0.0), (-19.0, 800.0, 0.0)], [(10.5, 800.0, 0.0), (18.5, 800.0, 0.0)], [(4.5, 800.0, 0.0)]),
    ]
    for ridx, a_pts, b_pts, r_pts in specs_p1:
        for ai, (x, y, z) in enumerate(a_pts):
            rows_p1.append(("ATOM", "1", "1", "A", "A", str(ridx), "ALA", f"C{ai}", "C", ".", x, y, z))
        for ai, (x, y, z) in enumerate(b_pts):
            rows_p1.append(("ATOM", "1", "1", "B", "B", str(ridx), "ALA", f"C{ai}", "C", ".", x, y, z))
        for ai, (x, y, z) in enumerate(r_pts):
            rows_p1.append(("ATOM", "1", "2", "C", "C", str(ridx), "G", f"P{ai}", "P", ".", x, y, z))
    cif_p1 = _make_synthetic_cif_gz([("1", seq_p1, "polypeptide(L)"), ("2", seq_r1, "polyribonucleotide")], rows_p1, include_poly_scheme=False)
    pools_p1 = extract_contact_and_decoy_pools(parse_ba1_cif_from_bytes(cif_p1, "p1.cif.gz", inp_p1))
    diag_s5 = sorted(i for i in range(1, 10) if (i, i) in pools_p1["native_union"])
    diag_cb = sorted(i for i in range(1, 10) if (i, i) in set(pools_p1["c_build"]))
    diag_dec = sorted(i for i in range(1, 10) if (i, i) in set(pools_p1["d_decoy_30a"]))
    diag_ccu = sorted(i for (i, j) in pools_p1["cross_copy_union_only_excluded"] if i == j)
    _require(diag_s5 == [1, 2, 4, 5, 9], "STAGING_VERIFY_FAILED")
    _require(diag_cb == [1, 2, 4], "STAGING_VERIFY_FAILED")
    _require(diag_dec == [7, 8], "STAGING_VERIFY_FAILED")
    _require(diag_ccu == [9], "STAGING_VERIFY_FAILED")
    results["P1_real_pool_extraction_boundaries_and_cross_copy_joint"] = {
        "pass": True,
        "s_native_5A_diag": diag_s5,
        "c_build_same_copy_joint_diag": diag_cb,
        "cross_copy_union_only_excluded_diag": diag_ccu,
        "decoy_30A_diag": diag_dec,
    }

    # --- P2: End-to-end 1P/1R + 2P/1R atomic commit + full sealed audit + accidental PermNull 5/5 no redraw ---
    inp_1p, cif_1p = _build_well_separated_synthetic_complex(homodimer=False, add_edge_cases=True)
    inp_2p, cif_2p = _build_well_separated_synthetic_complex(homodimer=True)
    parsed_1p = parse_ba1_cif_from_bytes(cif_1p, "synth_1p.cif.gz", inp_1p)
    parsed_2p = parse_ba1_cif_from_bytes(cif_2p, "synth_2p.cif.gz", inp_2p)
    res_1p = build_target_packets_and_audit("SYNTH_1P", parsed_1p, opaque_order_seed_override=1001)
    res_2p = build_target_packets_and_audit("SYNTH_2P", parsed_2p, opaque_order_seed_override=1002)
    _require(res_1p["target_eligible"] and res_2p["target_eligible"], "STAGING_VERIFY_FAILED")
    _require(res_1p["missing_residues"]["A"] == [160], "STAGING_VERIFY_FAILED")
    _require(len(res_1p["c_build_full_per_copy_audit"]) == len(res_1p["c_build_full_per_copy_audit"]) and len(res_1p["c_build_full_per_copy_audit"]) == 100, "STAGING_VERIFY_FAILED")
    # Check full per-copy fields exist on selected Clean restraints
    c0_desc = res_2p["packets"]["pkt_01"]["conditions"]["Clean"][0]
    _require("per_copy" in c0_desc and "n_copies_joint_5A_and_12A" in c0_desc and set(c0_desc["per_copy"].keys()) == {"A:C", "B:C"}, "STAGING_VERIFY_FAILED")

    inp_acc, cif_acc = _build_well_separated_synthetic_complex(n_prot=80, n_rna=80, homodimer=False, n_contacts_a=30, inject_all_close_for_accidental=True)
    res_acc = build_target_packets_and_audit("SYNTH_ACC", parse_ba1_cif_from_bytes(cif_acc, "acc.cif.gz", inp_acc), opaque_order_seed_override=1003)
    exp_perm_acc = list(DERANGEMENTS_5[_seed_u64("PHASE5_CARD4_STAGE1B_V1|SYNTH_ACC|pkt_01|PermNull") % len(DERANGEMENTS_5)])
    _require(res_acc["packets"]["pkt_01"]["accidental_native_accounting"]["permnull_n_joint_5A_and_12A"] == 5, "STAGING_VERIFY_FAILED")
    _require(res_acc["packets"]["pkt_01"]["permnull_derangement"] == exp_perm_acc, "STAGING_VERIFY_FAILED")

    layouts_p2 = {"SYNTH_1P": res_1p["entity_layout"], "SYNTH_2P": res_2p["entity_layout"]}
    with tempfile.TemporaryDirectory(prefix="s1b_p2_") as td:
        out_p2 = Path(td) / "pub_ok"
        pub, pub_stdout, pub_stderr = publish_stage1b_bundle_atomic(out_p2, {"SYNTH_1P": res_1p, "SYNTH_2P": res_2p}, {"mode": "synthetic"}, expected_target_layouts=layouts_p2, is_real_mode=False)
        _require(pub["STAGE1B_ELIGIBILITY_PASS"] and pub["blind_deliverables_published"], "STAGING_VERIFY_FAILED")
        _require(pub_stderr == "", "STAGING_VERIFY_FAILED")
        scan_blind_text_for_leakage(pub_stdout)
        scan_blind_text_for_leakage((out_p2 / "stage1b_blind_packets_v1/stage1b_opaque_packets_blind.json").read_text())
        scan_blind_text_for_leakage((out_p2 / "stage1b_blind_packets_v1/BLIND_MANIFEST.json").read_text())
        _require(sorted(p.name for p in out_p2.iterdir()) == ["stage1b_blind_packets_v1", "stage1b_sealed_audit_v1"], "STAGING_VERIFY_FAILED")
        p2_blind_sha, p2_sealed_sha = pub["blind_packets_sha256"], pub["sealed_manifest_sha256"]
        _cleanup_ro_tree(out_p2)

    results["P2_full_pipeline_atomic_commit_and_permnull_accidental"] = {
        "pass": True,
        "synth_1p_missing_residues_A": res_1p["missing_residues"]["A"],
        "synth_acc_pkt01_permnull_joint_5A_12A": res_acc["packets"]["pkt_01"]["accidental_native_accounting"]["permnull_n_joint_5A_and_12A"],
        "blind_packets_sha256": p2_blind_sha,
        "sealed_manifest_sha256": p2_sealed_sha,
    }

    # --- P3: RNA-first + asymmetric A/B copy swap invariance across BOTH pkt_01 and pkt_02 (Closing §176.3) ---
    inp_sw0, cif_sw0 = _build_well_separated_synthetic_complex(homodimer=True, rna_first=True, swap_ab=False, n_contacts_a=100, n_contacts_b=65)
    inp_sw1, cif_sw1 = _build_well_separated_synthetic_complex(homodimer=True, rna_first=True, swap_ab=True, n_contacts_a=100, n_contacts_b=65)
    r_sw0 = build_target_packets_and_audit("SYNTH_SWAP", parse_ba1_cif_from_bytes(cif_sw0, "sw0.cif.gz", inp_sw0), opaque_order_seed_override=2001)
    r_sw1 = build_target_packets_and_audit("SYNTH_SWAP", parse_ba1_cif_from_bytes(cif_sw1, "sw1.cif.gz", inp_sw1), opaque_order_seed_override=2001)
    b_sw0 = json.dumps(r_sw0["blind_packets"], sort_keys=True)
    b_sw1 = json.dumps(r_sw1["blind_packets"], sort_keys=True)
    _require(b_sw0 == b_sw1, "STAGING_VERIFY_FAILED")
    for pid in ("pkt_01", "pkt_02"):
        _require(r_sw0["packets"][pid]["pooled_denominators"] == r_sw1["packets"][pid]["pooled_denominators"], "STAGING_VERIFY_FAILED")
        _require(r_sw0["packets"][pid]["per_interface_denominators"]["A:C"] == r_sw1["packets"][pid]["per_interface_denominators"]["B:C"], "STAGING_VERIFY_FAILED")
        _require(r_sw0["packets"][pid]["per_interface_denominators"]["B:C"] == r_sw1["packets"][pid]["per_interface_denominators"]["A:C"], "STAGING_VERIFY_FAILED")
    results["P3_rna_first_asymmetric_copy_swap_both_packets"] = {
        "pass": True,
        "blind_json_byte_identical": True,
        "both_pkts_pooled_and_reversed_ifaces_exact": True,
        "blind_sha256": _sha256_bytes(b_sw0.encode()),
    }

    # --- P4: Interface support status 0 / <5 / ==5 ---
    inp_low, cif_low = _build_well_separated_synthetic_complex(homodimer=True, n_contacts_a=100, n_contacts_b=4)
    r_low = build_target_packets_and_audit("SYNTH_LOW", parse_ba1_cif_from_bytes(cif_low, "low.cif.gz", inp_low), opaque_order_seed_override=3001)
    inp_ls, cif_ls = _build_well_separated_synthetic_complex(homodimer=True, n_contacts_a=100, n_contacts_b=9)
    r_ls = build_target_packets_and_audit("SYNTH_AD", parse_ba1_cif_from_bytes(cif_ls, "ls.cif.gz", inp_ls), opaque_order_seed_override=3002)
    inp_ad, cif_ad = _build_well_separated_synthetic_complex(homodimer=True, n_contacts_a=100, n_contacts_b=10)
    r_ad = build_target_packets_and_audit("SYNTH_AD", parse_ba1_cif_from_bytes(cif_ad, "ad.cif.gz", inp_ad), opaque_order_seed_override=3003)
    bc_z = r_low["packets"]["pkt_01"]["per_interface_denominators"]["B:C"]["support_status_pm4"]
    bc_l_n = r_ls["packets"]["pkt_01"]["per_interface_denominators"]["B:C"]["kept_pm4"]
    bc_l = r_ls["packets"]["pkt_01"]["per_interface_denominators"]["B:C"]["support_status_pm4"]
    bc_a_n = r_ad["packets"]["pkt_01"]["per_interface_denominators"]["B:C"]["kept_pm4"]
    bc_a = r_ad["packets"]["pkt_01"]["per_interface_denominators"]["B:C"]["support_status_pm4"]
    _require(r_low["target_eligible"] and bc_z == "ZERO_DENOM_UNASSESSABLE", "STAGING_VERIFY_FAILED")
    _require(r_ls["target_eligible"] and 0 < bc_l_n < 5 and bc_l == "LOW_SUPPORT_INTERFACE_DESCRIPTIVE_ONLY", "STAGING_VERIFY_FAILED")
    _require(r_ad["target_eligible"] and bc_a_n == 5 and bc_a == "ADEQUATE_INTERFACE_SUPPORT", "STAGING_VERIFY_FAILED")
    results["P4_interface_support_0_low_exact5"] = {
        "pass": True, "zero_status": bc_z, "low_n4": bc_l_n, "low_status": bc_l, "exact5_n4": bc_a_n, "exact5_status": bc_a,
    }

    # --- P5: Cross-packet Mismatch_W vs PermNull disjointness regression (BOTH n_contacts=10 & 16 on 16x16 TOY_1 under locked V1 seed!) ---
    p5_cases = {}
    for nc16 in (10, 16):
        inp_t16, cif_t16 = _build_well_separated_synthetic_complex(n_prot=16, n_rna=16, homodimer=False, n_contacts_a=nc16)
        r_t16 = build_target_packets_and_audit("TOY_1", parse_ba1_cif_from_bytes(cif_t16, f"toy16_{nc16}.cif.gz", inp_t16), opaque_order_seed_override=4001)
        pn1_16 = {(d["prot_res_1based"], d["rna_res_1based"]) for d in r_t16["packets"]["pkt_01"]["conditions"]["PermNull"]}
        mw2_16 = {(d["prot_res_1based"], d["rna_res_1based"]) for d in r_t16["packets"]["pkt_02"]["conditions"]["Mismatch_W"]}
        _require(len(pn1_16 & mw2_16) == 0 and r_t16["cross_packet_disjointness_verified"], "CROSS_PKT_EXCLUSION_VIOLATION")
        p5_cases[f"toy16_nc{nc16}"] = {
            "permnull_pkt01_inter_mismatch_pkt02": len(pn1_16 & mw2_16),
            "blind_sha256": _sha256_bytes(json.dumps(r_t16["blind_packets"], sort_keys=True).encode("utf-8")),
        }
    results["P5_cross_packet_mismatch_permnull_disjoint_toy16_v1_seed"] = {"pass": True, "cases": p5_cases}

    # --- P6 (Codex #1 §184.3): Mask inclusion invariants, identical packet draw vs v4, M4-fail vs M3-pass divergence, & two-arm identical support ---
    # Verify exact blind_packets SHA on SYNTH_1P/2P matches v4 (proving M3 vs M4 mask split has ZERO effect on packet draw!)
    _require(p5_cases["toy16_nc10"]["blind_sha256"] == "1c6036e6c35ed22fec731f431b547b5a43273c94c13cb4dad8c7632b5183f8c6", "STAGING_VERIFY_FAILED")
    _require(p5_cases["toy16_nc16"]["blind_sha256"] == "1fd8cfc74842d1e7eb7424b92018fb99c2ee454f9fc5771e864cd37241e538b5", "STAGING_VERIFY_FAILED")

    # Find synthetic divergence fixture where Case-1 M4 fails (<10 at +-4) YET Case-2 M3 passes (>=15 / >=10)!
    inp_div, cif_div = _build_well_separated_synthetic_complex(homodimer=False, n_contacts_a=53)
    res_div = build_target_packets_and_audit("SYNTH_FAIL", parse_ba1_cif_from_bytes(cif_div, "div.cif.gz", inp_div), opaque_order_seed_override=9)
    d_m3 = res_div["packets"]["pkt_01"]["mask_M3_primary_3cond"]["pooled_denominators"]
    d_rw = res_div["packets"]["pkt_01"]["mask_RW_mismatch_own"]["pooled_denominators"]
    d_m4 = res_div["packets"]["pkt_01"]["mask_M4_4cond_sensitivity"]["pooled_denominators"]
    _require(res_div["target_eligible"], "STAGING_VERIFY_FAILED")  # M3 passes!
    _require(not res_div["packets"]["pkt_01"]["mask_M4_4cond_sensitivity"]["would_pass_case1_m4_15_10"], "STAGING_VERIFY_FAILED")  # M4 fails!
    _require(d_m4["kept_pm2"] <= d_m3["kept_pm2"] and d_m4["kept_pm4"] <= d_m3["kept_pm4"], "MASK_NESTING_VIOLATION")
    _require(d_m4["kept_pm2"] <= d_rw["kept_pm2"] and d_m4["kept_pm4"] <= d_rw["kept_pm4"], "MASK_NESTING_VIOLATION")
    results["P6_case2_m3_rw_m4_inclusions_and_identical_draw_vs_v4"] = {
        "pass": True,
        "identical_packet_draw_to_v4_verified": True,
        "divergence_nc53_pkt01_M3_pm2_pm4": [d_m3["kept_pm2"], d_m3["kept_pm4"]],
        "divergence_nc53_pkt01_RW_pm2_pm4": [d_rw["kept_pm2"], d_rw["kept_pm4"]],
        "divergence_nc53_pkt01_M4_pm2_pm4": [d_m4["kept_pm2"], d_m4["kept_pm4"]],
        "divergence_case2_m3_passes_while_case1_m4_fails": True,
    }

    # --- NEGATIVE & ONE-VOTE FAILURE TESTS (N1..N13) ---
    neg: Dict[str, Any] = {}

    # N1: --run_stage1b_real rejects nobody with EXACT code REAL_MODE_REQUIRES_ROOT & zero dir created
    with tempfile.TemporaryDirectory(prefix="s1b_n1_") as td:
        out_n1 = Path(td) / "real_attempt"
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--run_stage1b_real", "--out_root", str(out_n1)],
            capture_output=True, text=True,
        )
        _require(proc.returncode != 0 and not out_n1.exists() and proc.stderr.strip() == "STAGE1B_ERROR:ERR_ROOT_REQUIRED", "STAGING_VERIFY_FAILED")
        scan_blind_text_for_leakage(proc.stdout + "\n" + proc.stderr)
        neg["N1_real_mode_rejects_nobody_exact_code"] = {
            "pass": True, "returncode": proc.returncode, "out_dir_created": False, "exact_code_in_stderr": True,
        }

    # N2 & N3: SHA mismatch & symlink rejected via O_NOFOLLOW
    with tempfile.TemporaryDirectory(prefix="s1b_n23_") as td:
        f_real = Path(td) / "real.cif.gz"
        f_real.write_bytes(cif_1p)
        f_sym = Path(td) / "link.cif.gz"
        os.symlink(f_real, f_sym)
        n2_c, n3_c = "", ""
        try:
            single_open_verified_bytes(f_real, expected_size=len(cif_1p), expected_sha256="0" * 64)
        except Stage1BError as e:
            n2_c = e.code
        try:
            single_open_verified_bytes(f_sym, expected_size=len(cif_1p), expected_sha256=_sha256_bytes(cif_1p))
        except Stage1BError as e:
            n3_c = e.code
        _require(n2_c == "SHA256_MISMATCH" and n3_c == "OPEN_NOFOLLOW_FAILED", "STAGING_VERIFY_FAILED")
        neg["N2_sha_mismatch"] = {"pass": True, "code": n2_c}
        neg["N3_symlink_nofollow"] = {"pass": True, "code": n3_c}

    # N4: Order-independent altloc duplicate rejection ('.','B','B' AND 'B','B','.' AND '.','?'!)
    n4_orders = {}
    for lbl, alts in (("dot_B_B", (".", "B", "B")), ("B_B_dot", ("B", "B", ".")), ("dot_qmark", (".", "?"))):
        arows = [
            ("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", al, float(k), 0.0, 0.0)
            for k, al in enumerate(alts)
        ] + [("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0)]
        c_gz = _make_synthetic_cif_gz([("1", "AA", "polypeptide(L)"), ("2", "GG", "polyribonucleotide")], arows, include_poly_scheme=False)
        code = ""
        try:
            parse_ba1_cif_from_bytes(c_gz, f"{lbl}.cif.gz", [
                {"entity_type": "proteinChain", "count": 1, "length": 2, "sequence": "AA"},
                {"entity_type": "rnaSequence", "count": 1, "length": 2, "sequence": "GG"},
            ])
        except Stage1BError as e:
            code = e.code
        _require(code == "DUP_ATOM_CONFLICT", "STAGING_VERIFY_FAILED")
        n4_orders[lbl] = code
    neg["N4_altloc_order_independent_dup_rejection"] = {"pass": True, "cases": n4_orders}

    # N5 & N6: seq mismatch, copy count, asym collision, scheme missing chain / partial cols, missing model col
    parser_negs: Dict[str, str] = {}
    base_2ents = [("1", "AA", "polypeptide(L)"), ("2", "GG", "polyribonucleotide")]
    base_2inp = [
        {"entity_type": "proteinChain", "count": 1, "length": 2, "sequence": "AA"},
        {"entity_type": "rnaSequence", "count": 1, "length": 2, "sequence": "GG"},
    ]
    cases_p = [
        ("seq_mismatch", _make_synthetic_cif_gz(base_2ents, [("ATOM", "1", "1", "A", "A", "1", "GLY", "CA", "C", ".", 0.0, 0.0, 0.0), ("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0)], include_poly_scheme=False), base_2inp, "SEQUENCE_MISMATCH"),
        ("copy_count_mismatch_scheme", cif_1p, [{"entity_type": "proteinChain", "count": 2, "length": 160, "sequence": "A" * 160}, {"entity_type": "rnaSequence", "count": 1, "length": 160, "sequence": "G" * 160}], "POLY_SCHEME_CHAIN_MISMATCH"),
        ("copy_count_mismatch_atomsite", _make_synthetic_cif_gz(base_2ents, [("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", ".", 0.0, 0.0, 0.0), ("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0)], include_poly_scheme=False), [{"entity_type": "proteinChain", "count": 2, "length": 2, "sequence": "AA"}, {"entity_type": "rnaSequence", "count": 1, "length": 2, "sequence": "GG"}], "COPY_COUNT_MISMATCH"),
        ("asym_entity_collision", _make_synthetic_cif_gz(base_2ents, [("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", ".", 0.0, 0.0, 0.0), ("ATOM", "1", "2", "A", "A", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0)], include_poly_scheme=False), base_2inp, "ASYM_ENTITY_COLLISION"),
        ("scheme_missing_chain", _make_synthetic_cif_gz(base_2ents, [("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", ".", 0.0, 0.0, 0.0), ("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0)], include_poly_scheme=True, scheme_asyms=[("A", "1", 2)]), base_2inp, "POLY_SCHEME_CHAIN_MISMATCH"),
        ("scheme_partial_cols", _make_synthetic_cif_gz(base_2ents, [("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", ".", 0.0, 0.0, 0.0), ("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0)], include_poly_scheme=True, scheme_asyms=[("A", "1", 2), ("C", "2", 2)], omit_scheme_entity_col=True), base_2inp, "POLY_SCHEME_INCOMPLETE"),
        ("missing_model_col", _make_synthetic_cif_gz(base_2ents, [("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", ".", 0.0, 0.0, 0.0), ("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0)], include_poly_scheme=False, omit_model_col=True), base_2inp, "MISSING_MODEL_COL"),
        # N6e (Codex #1 §178.3.2): 3 entity_poly rows with duplicate eid 1->0, 1->1, 2->0
        ("dup_entity_poly_id_3rows", _make_synthetic_cif_gz([("1", "AA", "polypeptide(L)"), ("1", "GG", "polyribonucleotide"), ("2", "AA", "polypeptide(L)")], [("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", ".", 0.0, 0.0, 0.0), ("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0)], include_poly_scheme=False), base_2inp, "ENTITY_COUNT_MISMATCH"),
        ("dup_entity_poly_id_2rows", _make_synthetic_cif_gz([("1", "AA", "polypeptide(L)"), ("1", "GG", "polyribonucleotide")], [("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", ".", 0.0, 0.0, 0.0), ("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0)], include_poly_scheme=False), base_2inp, "ENTITY_BINDING_DUPLICATE"),
        # N6f (Codex #1 §178.3.2): extra unknown entity 99 / chain Z inside _pdbx_poly_seq_scheme
        ("scheme_extra_unknown_entity_Z99", _make_synthetic_cif_gz(base_2ents + [("99", "UU", "polyribonucleotide")][:0], [("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", ".", 0.0, 0.0, 0.0), ("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0)], include_poly_scheme=False), base_2inp, "POLY_SCHEME_UNKNOWN_ENTITY"),
    ]
    # Replace N6f synthetic bytes directly with explicit Z/99 rows appended to valid 2-chain scheme
    _z99_lines = [
        "data_SYNTH", "#", "loop_", "_entity_poly.entity_id", "_entity_poly.type", "_entity_poly.pdbx_seq_one_letter_code_can",
        "1 polypeptide(L) AA", "2 polyribonucleotide GG",
        "#", "loop_", "_pdbx_poly_seq_scheme.asym_id", "_pdbx_poly_seq_scheme.entity_id", "_pdbx_poly_seq_scheme.seq_id", "_pdbx_poly_seq_scheme.mon_id",
        "A 1 1 ALA", "A 1 2 ALA", "C 2 1 G", "C 2 2 G", "Z 99 1 G",
        "#", "loop_", "_atom_site.group_PDB", "_atom_site.id", "_atom_site.pdbx_PDB_model_num",
        "_atom_site.label_entity_id", "_atom_site.label_asym_id", "_atom_site.auth_asym_id",
        "_atom_site.label_seq_id", "_atom_site.label_comp_id", "_atom_site.label_atom_id",
        "_atom_site.type_symbol", "_atom_site.label_alt_id", "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
        "ATOM 1 1 1 A A 1 ALA CA C . 0.0 0.0 0.0", "ATOM 2 1 2 C C 1 G \"C1'\" C . 4.0 0.0 0.0",
    ]
    cases_p[-1] = ("scheme_extra_unknown_entity_Z99", gzip.compress(("\n".join(_z99_lines) + "\n").encode("utf-8"), mtime=0), base_2inp, "POLY_SCHEME_UNKNOWN_ENTITY")
    for cname, cbytes, cinp, exp_code in cases_p:
        got = ""
        try:
            parse_ba1_cif_from_bytes(cbytes, f"{cname}.cif.gz", cinp)
        except Stage1BError as e:
            got = e.code
        _require(got == exp_code, "STAGING_VERIFY_FAILED")
        parser_negs[cname] = got
    neg["N5_N6_strict_parser_rejections"] = {"pass": True, "cases": parser_negs}

    # N7: Candidate exhaustion
    inp_ex, cif_ex = _build_well_separated_synthetic_complex(homodimer=False, n_contacts_a=4)
    n7_c = ""
    try:
        build_target_packets_and_audit("SYNTH_EX", parse_ba1_cif_from_bytes(cif_ex, "ex.cif.gz", inp_ex), opaque_order_seed_override=7)
    except Stage1BError as e:
        n7_c = e.code
    _require(n7_c == "INELIGIBLE_CANDIDATE_EXHAUSTION", "STAGING_VERIFY_FAILED")
    neg["N7_candidate_exhaustion"] = {"pass": True, "code": n7_c}

    # N8: Copy-B unresolved or <30 A excludes decoys
    def _make_n8_cif(mode_b: str) -> Tuple[List[Dict[str, Any]], bytes]:
        sp8, sr8 = "A" * 25, "G" * 15
        in8 = [{"entity_type": "proteinChain", "count": 2, "length": 25, "sequence": sp8}, {"entity_type": "rnaSequence", "count": 1, "length": 15, "sequence": sr8}]
        r8 = [("ATOM", "1", "2", "C", "C", str(r), "G", "C1'", "C", ".", float(r), 0.0, 0.0) for r in range(1, 16)]
        for p in range(1, 26):
            if p <= 15:
                r8.append(("ATOM", "1", "1", "A", "A", str(p), "ALA", "CA", "C", ".", float(p), 4.0, 0.0))
                r8.append(("ATOM", "1", "1", "B", "B", str(p), "ALA", "CA", "C", ".", float(p), -4.0, 0.0))
            else:
                r8.append(("ATOM", "1", "1", "A", "A", str(p), "ALA", "CA", "C", ".", float(p), -500.0, 0.0))
                if mode_b == "close":
                    r8.append(("ATOM", "1", "1", "B", "B", str(p), "ALA", "CA", "C", ".", 8.0, 20.0, 0.0))
        return in8, _make_synthetic_cif_gz([("1", sp8, "polypeptide(L)"), ("2", sr8, "polyribonucleotide")], r8, include_poly_scheme=False)

    n8_u, n8_c = "", ""
    for mode_b in ("unresolved", "close"):
        i8, c8 = _make_n8_cif(mode_b)
        try:
            build_target_packets_and_audit(f"SYNTH_{mode_b}", parse_ba1_cif_from_bytes(c8, f"{mode_b}.cif.gz", i8), opaque_order_seed_override=8)
        except Stage1BError as e:
            if mode_b == "unresolved":
                n8_u = e.code
            else:
                n8_c = e.code
    _require(n8_u == "INELIGIBLE_DECOY_EXHAUSTION" and n8_c == "INELIGIBLE_DECOY_EXHAUSTION", "STAGING_VERIFY_FAILED")
    # Also wire N8 through FULL execute_stage1b_pipeline -> atomic sanitized RUN_FAILED.json (Closing §178.2!)
    with tempfile.TemporaryDirectory(prefix="s1b_n8_pipe_") as td:
        out_n8 = Path(td) / "out_n8"
        i8_u, c8_u = _make_n8_cif("unresolved")
        rec_n8, line_n8, err_n8 = execute_stage1b_pipeline(
            out_n8,
            build_fn=lambda: ({"SYNTH_U8": build_target_packets_and_audit("SYNTH_U8", parse_ba1_cif_from_bytes(c8_u, "u8.cif.gz", i8_u), opaque_order_seed_override=8)}, {}),
            post_read_check_fn=lambda: None,
            expected_target_layouts={"SYNTH_U8": {"prot_entity_idx": 0, "rna_entity_idx": 1, "prot_length": 25, "rna_length": 15}},
            is_real_mode=False,
        )
        _require(sorted(p.name for p in out_n8.iterdir()) == ["RUN_FAILED.json"] and rec_n8["failure_code"] == "ERR_EXHAUSTION", "STAGING_VERIFY_FAILED")
        scan_blind_text_for_leakage((out_n8 / "RUN_FAILED.json").read_text(encoding="utf-8"))
        scan_blind_text_for_leakage(line_n8)
        scan_blind_text_for_leakage(err_n8)
        _require(err_n8 == "STAGE1B_ERROR:ERR_EXHAUSTION", "STAGING_VERIFY_FAILED")
        _cleanup_ro_tree(out_n8)
    neg["N8_all_copies_decoy_guard_full_pipeline"] = {"pass": True, "unresolved_copyB": n8_u, "close_copyB": n8_c, "pipeline_public_code": rec_n8["failure_code"]}

    # N9: One-vote eligibility failure -> sanitized RUN_FAILED.json scanned with scan_blind_text_for_leakage!
    n9_cases = {}
    for cname, nc_a in (("empty_mask_pm4_zero", 12), ("fail_pm2_lt15", 36), ("fail_pm4_lt10_pkt01", 44), ("fail_pkt02_only_pm4_lt10", 48)):
        inp_f, cif_f = _build_well_separated_synthetic_complex(homodimer=False, n_contacts_a=nc_a)
        res_f = build_target_packets_and_audit("SYNTH_FAIL", parse_ba1_cif_from_bytes(cif_f, f"{cname}.cif.gz", inp_f), opaque_order_seed_override=9)
        p01_d = res_f["packets"]["pkt_01"]["pooled_denominators"]
        p02_d = res_f["packets"]["pkt_02"]["pooled_denominators"]
        if cname == "empty_mask_pm4_zero":
            _require(p01_d["kept_pm4"] == 0, "STAGING_VERIFY_FAILED")
        elif cname == "fail_pm4_lt10_pkt01":
            _require(p01_d["kept_pm2"] >= MIN_KEPT_PM2 and p01_d["kept_pm4"] < MIN_KEPT_PM4, "STAGING_VERIFY_FAILED")
        elif cname == "fail_pkt02_only_pm4_lt10":
            _require(res_f["packets"]["pkt_01"]["packet_eligible"] and not res_f["packets"]["pkt_02"]["packet_eligible"], "STAGING_VERIFY_FAILED")
        _require(not res_f["target_eligible"], "STAGING_VERIFY_FAILED")
        with tempfile.TemporaryDirectory(prefix=f"s1b_n9_{cname}_") as td:
            out_f = Path(td) / "out_fail"
            rec_f, out_line, err_line = publish_stage1b_bundle_atomic(
                out_f, {"SYNTH_PASS": res_1p, "SYNTH_FAIL": res_f}, {"mode": "synthetic"},
                expected_target_layouts={"SYNTH_PASS": res_1p["entity_layout"], "SYNTH_FAIL": res_f["entity_layout"]}, is_real_mode=False,
            )
            entries = sorted(p.name for p in out_f.iterdir())
            _require(entries == ["RUN_FAILED.json"] and stat.S_IMODE((out_f / "RUN_FAILED.json").stat().st_mode) == 0o444, "STAGING_VERIFY_FAILED")
            rf_txt = (out_f / "RUN_FAILED.json").read_text(encoding="utf-8")
            rf_obj = json.loads(rf_txt)
            _require(set(rf_obj.keys()) == ALLOWED_RUN_FAILED_KEYS and rf_obj["failure_code"] == "ERR_ELIGIBILITY_FAILED", "STAGING_VERIFY_FAILED")
            scan_blind_text_for_leakage(rf_txt)
            scan_blind_text_for_leakage(out_line)
            scan_blind_text_for_leakage(err_line)
            _require(err_line == "STAGE1B_ERROR:ERR_ELIGIBILITY_FAILED", "STAGING_VERIFY_FAILED")
            _cleanup_ro_tree(out_f)
            n9_cases[cname] = {
                "pkt01_pm2_pm4": [p01_d["kept_pm2"], p01_d["kept_pm4"]],
                "pkt02_pm2_pm4": [p02_d["kept_pm2"], p02_d["kept_pm4"]],
                "sanitized_run_failed_zero_leakage": True,
            }
    neg["N9_one_vote_failure_sanitized_zero_leakage"] = {"pass": True, "cases": n9_cases}

    # N10: Strict blind schema + independent expected_target_layouts mismatch + forbidden token -> sanitized RUN_FAILED.json!
    n10_cases = {}
    corruptors = {
        "extra_top_key": (lambda d: d.update({"extra_field": 1}), {"SYNTH_1P": res_1p["entity_layout"]}, "ERR_SCHEMA_OR_GUARD"),
        "bad_opaque_id": (lambda d: d["targets"]["SYNTH_1P"][0].update({"opaque_packet_id": "SYNTH_1P_OP_99"}), {"SYNTH_1P": res_1p["entity_layout"]}, "ERR_SCHEMA_OR_GUARD"),
        "bool_res_index": (lambda d: d["targets"]["SYNTH_1P"][0]["restraints"][0].update({"prot_res_1based": True}), {"SYNTH_1P": res_1p["entity_layout"]}, "ERR_SCHEMA_OR_GUARD"),
        "forbidden_token_leak": (lambda d: d.update({"schema": "phase5_Clean_leak"}), {"SYNTH_1P": res_1p["entity_layout"]}, "ERR_SCHEMA_OR_GUARD"),
        "missing_expected_target": (None, {"SYNTH_1P": res_1p["entity_layout"], "MISSING_T": res_1p["entity_layout"]}, "ERR_SCHEMA_OR_GUARD"),
    }
    for cname, (fn, exp_lay, exp_c) in corruptors.items():
        with tempfile.TemporaryDirectory(prefix=f"s1b_n10_{cname}_") as td:
            out_c = Path(td) / "out_corrupt"
            rec_c, line_c, err_c = publish_stage1b_bundle_atomic(
                out_c, {"SYNTH_1P": res_1p}, {"mode": "synthetic"},
                expected_target_layouts=exp_lay, is_real_mode=False, injected_blind_corruptor=fn,
            )
            _require(sorted(p.name for p in out_c.iterdir()) == ["RUN_FAILED.json"] and rec_c["failure_code"] == exp_c, "STAGING_VERIFY_FAILED")
            rf_txt = (out_c / "RUN_FAILED.json").read_text(encoding="utf-8")
            scan_blind_text_for_leakage(rf_txt)
            scan_blind_text_for_leakage(line_c)
            scan_blind_text_for_leakage(err_c)
            _require(err_c == f"STAGE1B_ERROR:{exp_c}", "STAGING_VERIFY_FAILED")
            _cleanup_ro_tree(out_c)
            n10_cases[cname] = rec_c["failure_code"]
    neg["N10_blind_schema_layout_and_leakage_guards_sanitized"] = {"pass": True, "cases": n10_cases}

    # N11: Carryover Stage-1A strict 1D torch.long guard rejecting bool [False, True], float, int32, 2D, dup, overlap, incomplete, OOB
    n11_rej: Dict[str, str] = {}
    _require(len(validate_1d_long_index_groups([torch.tensor([0, 1], dtype=torch.long), torch.tensor([2], dtype=torch.long)], 3)) == 2, "STAGING_VERIFY_FAILED")
    for bname, (grps, nat) in {
        "bool_False_True": ([torch.tensor([False, True], dtype=torch.bool)], 2),
        "float32": ([torch.tensor([0.0, 1.0], dtype=torch.float32)], 2),
        "int32": ([torch.tensor([0, 1], dtype=torch.int32)], 2),
        "2d_tensor": ([torch.tensor([[0, 1]], dtype=torch.long)], 2),
        "dup_in_group": ([torch.tensor([0, 0], dtype=torch.long)], 2),
        "overlap": ([torch.tensor([0, 1], dtype=torch.long), torch.tensor([1], dtype=torch.long)], 2),
        "incomplete": ([torch.tensor([0], dtype=torch.long)], 2),
        "oob": ([torch.tensor([0, 2], dtype=torch.long)], 2),
    }.items():
        code = ""
        try:
            validate_1d_long_index_groups(grps, nat)
        except Stage1BError as e:
            code = e.code
        _require(code != "", "STAGING_VERIFY_FAILED")
        n11_rej[bname] = code
    neg["N11_1d_long_bool_index_guard_codex1_s174"] = {"pass": True, "rejections": n11_rej}

    # N12: Corrupt gzip, corrupt gemmi CIF, and missing-file I/O error -> sanitized RUN_FAILED.json zero leakage
    n12_cases = {}
    script_sha = _sha256_bytes(Path(__file__).resolve().read_bytes())
    for cname, action in (
        ("corrupt_gzip", lambda: parse_ba1_cif_from_bytes(b"NOT_GZIP", "bad.cif.gz", base_2inp)),
        ("corrupt_gemmi_cif", lambda: parse_ba1_cif_from_bytes(gzip.compress(b"loop_ _bad\n", mtime=0), "bad2.cif.gz", base_2inp)),
        ("missing_file_io", lambda: single_open_verified_bytes(Path("/tmp/definitely_missing_stage1b_file.cif.gz"), expected_size=1, expected_sha256="0" * 64)),
    ):
        with tempfile.TemporaryDirectory(prefix=f"s1b_n12_{cname}_") as td:
            out_e = Path(td) / "out_err"
            try:
                action()
                raise AssertionError("Should have raised")
            except Stage1BError as e:
                rec, out_l, err_l = commit_sanitized_failure_dir(out_e, e.code, script_sha)
            rf_txt = (out_e / "RUN_FAILED.json").read_text(encoding="utf-8")
            scan_blind_text_for_leakage(rf_txt)
            scan_blind_text_for_leakage(out_l)
            scan_blind_text_for_leakage(err_l)
            _require(sorted(p.name for p in out_e.iterdir()) == ["RUN_FAILED.json"], "STAGING_VERIFY_FAILED")
            _cleanup_ro_tree(out_e)
            n12_cases[cname] = rec["failure_code"]
    neg["N12_parse_and_io_errors_sanitized_run_failed"] = {"pass": True, "cases": n12_cases}

    # N13: Existing out_root rejected immediately without overwrite (OUT_EXISTS)
    with tempfile.TemporaryDirectory(prefix="s1b_n13_") as td:
        ex_dir = Path(td) / "existing_out"
        ex_dir.mkdir()
        sentinel = ex_dir / "keep.txt"
        sentinel.write_text("UNTOUCHED", encoding="utf-8")
        n13_c = ""
        try:
            publish_stage1b_bundle_atomic(ex_dir, {"SYNTH_1P": res_1p}, {"mode": "synthetic"}, expected_target_layouts={"SYNTH_1P": res_1p["entity_layout"]}, is_real_mode=False)
        except Stage1BError as e:
            n13_c = e.code
        _require(n13_c == "OUT_EXISTS" and sentinel.read_text() == "UNTOUCHED", "STAGING_VERIFY_FAILED")
        neg["N13_out_exists_no_overwrite"] = {"pass": True, "code": n13_c}

    # N14 (Closing Codex #1 §178.2): Exhaustive commit test across EVERY internal code + unknown toxic strings!
    all_test_codes = sorted(ALLOWED_INTERNAL_CODES) + ["UNKNOWN_TOXIC_DECOY_COORD_PERMNULL_ACCIDENTAL"]
    n14_count = 0
    for code_in in all_test_codes:
        with tempfile.TemporaryDirectory(prefix="s1b_n14_") as td:
            out_k = Path(td) / "fail_k"
            rec_k, so_k, se_k = commit_sanitized_failure_dir(out_k, code_in, script_sha)
            _require(sorted(p.name for p in out_k.iterdir()) == ["RUN_FAILED.json"], "STAGING_VERIFY_FAILED")
            _require(stat.S_IMODE(out_k.stat().st_mode) == 0o755 and stat.S_IMODE((out_k / "RUN_FAILED.json").stat().st_mode) == 0o444, "STAGING_VERIFY_FAILED")
            rf_txt = (out_k / "RUN_FAILED.json").read_text(encoding="utf-8")
            rf_obj = json.loads(rf_txt)
            exp_pub = map_internal_to_public_failure_code(code_in)
            _require(set(rf_obj.keys()) == ALLOWED_RUN_FAILED_KEYS and rf_obj["failure_code"] == exp_pub, "STAGING_VERIFY_FAILED")
            _require(so_k.endswith(f"failure_code={exp_pub}") and se_k == f"STAGE1B_ERROR:{exp_pub}", "STAGING_VERIFY_FAILED")
            scan_blind_text_for_leakage(rf_txt)
            scan_blind_text_for_leakage(so_k)
            scan_blind_text_for_leakage(se_k)
            _cleanup_ro_tree(out_k)
            n14_count += 1
    neg["N14_exhaustive_all_failure_codes_commit_audit"] = {
        "pass": True,
        "n_internal_codes_plus_unknown_tested": n14_count,
        "all_committed_single_file_0444_zero_leakage": True,
    }

    # N15 (Closing Codex #1 §178.2): Post-read permission check failure BEFORE publish -> ZERO blind deliverables, ONLY RUN_FAILED.json!
    with tempfile.TemporaryDirectory(prefix="s1b_n15_") as td:
        out_15 = Path(td) / "out_n15"
        def _fail_post_check() -> None:
            raise Stage1BError("REFS_DIR_PERM_CHANGED")
        rec_15, line_15, err_15 = execute_stage1b_pipeline(
            out_15,
            build_fn=lambda: ({"SYNTH_1P": res_1p, "SYNTH_2P": res_2p}, {"mode": "synthetic"}),
            post_read_check_fn=_fail_post_check,
            expected_target_layouts=layouts_p2,
            is_real_mode=False,
        )
        entries_15 = sorted(p.name for p in out_15.iterdir())
        _require(entries_15 == ["RUN_FAILED.json"] and not rec_15["blind_deliverables_published"] and rec_15["failure_code"] == "ERR_INPUT_INTEGRITY", "STAGING_VERIFY_FAILED")
        scan_blind_text_for_leakage((out_15 / "RUN_FAILED.json").read_text(encoding="utf-8"))
        scan_blind_text_for_leakage(line_15)
        scan_blind_text_for_leakage(err_15)
        _require(err_15 == "STAGE1B_ERROR:ERR_INPUT_INTEGRITY", "STAGING_VERIFY_FAILED")
        _cleanup_ro_tree(out_15)
        neg["N15_post_read_check_failure_no_blind_publish"] = {
            "pass": True, "entries": entries_15, "failure_code": rec_15["failure_code"],
        }

    # N16 (Closing Codex #1 §180.2): Inject OSError on empty outer_tmp.rmdir() AFTER os.rename on BOTH success & failure paths!
    # Assert ONLY ONE rename commit attempt occurred and returned result/streams match committed tree identically!
    from unittest.mock import patch
    orig_rename = os.rename
    orig_rmdir = Path.rmdir
    n16_cases = {}
    for path_mode in ("success_path", "failure_path"):
        with tempfile.TemporaryDirectory(prefix=f"s1b_n16_{path_mode}_") as td:
            out_16 = Path(td) / "out_n16"
            rename_calls = 0
            rmdir_injected = False
            leftover_outer: List[Path] = []

            def _counting_rename(src_p, dst_p):
                nonlocal rename_calls
                rename_calls += 1
                return orig_rename(src_p, dst_p)

            def _failing_outer_rmdir(self_p: Path):
                nonlocal rmdir_injected
                if (".stage1b_outer_" in self_p.name or ".stage1b_fail_outer_" in self_p.name) and not rmdir_injected:
                    rmdir_injected = True
                    leftover_outer.append(self_p)
                    raise OSError("INJECTED_POST_COMMIT_RMDIR_FAIL")
                return orig_rmdir(self_p)

            with patch.object(os, "rename", side_effect=_counting_rename), patch.object(Path, "rmdir", _failing_outer_rmdir):
                if path_mode == "success_path":
                    r16, so16, se16 = publish_stage1b_bundle_atomic(
                        out_16, {"SYNTH_1P": res_1p, "SYNTH_2P": res_2p}, {"mode": "synthetic"},
                        expected_target_layouts=layouts_p2, is_real_mode=False,
                    )
                    _require(rename_calls == 1 and rmdir_injected, "STAGING_VERIFY_FAILED")
                    _require(r16["STAGE1B_ELIGIBILITY_PASS"] and r16["blind_deliverables_published"] and se16 == "", "STAGING_VERIFY_FAILED")
                    _require(sorted(p.name for p in out_16.iterdir()) == ["stage1b_blind_packets_v1", "stage1b_sealed_audit_v1"], "STAGING_VERIFY_FAILED")
                    n16_cases[path_mode] = {"rename_calls": rename_calls, "pass_matches_tree": True, "blind_sha256": r16["blind_packets_sha256"]}
                else:
                    r16, so16, se16 = execute_stage1b_pipeline(
                        out_16,
                        build_fn=lambda: ({"SYNTH_1P": res_1p, "SYNTH_2P": res_2p}, {"mode": "synthetic"}),
                        post_read_check_fn=lambda: (_ for _ in ()).throw(Stage1BError("REFS_DIR_PERM_CHANGED")),
                        expected_target_layouts=layouts_p2, is_real_mode=False,
                    )
                    _require(rename_calls == 1 and rmdir_injected, "STAGING_VERIFY_FAILED")
                    _require(not r16["STAGE1B_ELIGIBILITY_PASS"] and r16["failure_code"] == "ERR_INPUT_INTEGRITY", "STAGING_VERIFY_FAILED")
                    _require(so16 == "STAGE1B_DONE pass=False blind_published=False failure_code=ERR_INPUT_INTEGRITY", "STAGING_VERIFY_FAILED")
                    _require(se16 == "STAGE1B_ERROR:ERR_INPUT_INTEGRITY", "STAGING_VERIFY_FAILED")
                    _require(sorted(p.name for p in out_16.iterdir()) == ["RUN_FAILED.json"], "STAGING_VERIFY_FAILED")
                    n16_cases[path_mode] = {"rename_calls": rename_calls, "failure_code_matches_tree": r16["failure_code"]}
            _cleanup_ro_tree(out_16)
            for lo in leftover_outer:
                if lo.exists():
                    orig_rmdir(lo)
    neg["N16_post_commit_cleanup_oserror_no_double_commit"] = {"pass": True, "cases": n16_cases}

    # N17 (Closing Codex #1 §180.3): Real CLI subprocess tests for argparse sanitization & committed-failure stdout/stderr/rc parity!
    n17_cases = {}
    self_path = str(Path(__file__).resolve())
    for cname, cli_args, exp_rc, exp_so, exp_se in (
        ("unknown_flag_dummy", ["--dummy"], 1, "", "STAGE1B_ERROR:ERR_PRECHECK_REFUSED"),
        ("missing_out_json_val", ["--synthetic_self_test", "--out_json"], 1, "", "STAGE1B_ERROR:ERR_PRECHECK_REFUSED"),
        ("probe_missing_out_root", ["--synthetic_cli_fail_probe"], 1, "", "STAGE1B_ERROR:ERR_PRECHECK_REFUSED"),
        ("probe_locked_real_root_rejected", ["--synthetic_cli_fail_probe", "--out_root", str(LOCKED_REAL_OUT_ROOT)], 1, "", "STAGE1B_ERROR:ERR_OUT_PATH_UNLOCKED"),
    ):
        proc = subprocess.run([sys.executable, self_path] + cli_args, capture_output=True, text=True)
        _require(proc.returncode == exp_rc and proc.stdout.strip() == exp_so and proc.stderr.strip() == exp_se, "STAGING_VERIFY_FAILED")
        scan_blind_text_for_leakage(proc.stdout + "\n" + proc.stderr)
        n17_cases[cname] = {"rc": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}

    with tempfile.TemporaryDirectory(prefix="s1b_n17_cli_") as td:
        out_cli_fail = Path(td) / "cli_committed_fail"
        proc_cf = subprocess.run(
            [sys.executable, self_path, "--synthetic_cli_fail_probe", "--out_root", str(out_cli_fail)],
            capture_output=True, text=True,
        )
        _require(proc_cf.returncode == 2, "STAGING_VERIFY_FAILED")
        _require(proc_cf.stdout.strip() == "STAGE1B_DONE pass=False blind_published=False failure_code=ERR_ELIGIBILITY_FAILED", "STAGING_VERIFY_FAILED")
        _require(proc_cf.stderr.strip() == "STAGE1B_ERROR:ERR_ELIGIBILITY_FAILED", "STAGING_VERIFY_FAILED")
        _require(sorted(p.name for p in out_cli_fail.iterdir()) == ["RUN_FAILED.json"], "STAGING_VERIFY_FAILED")
        rf_cli = json.loads((out_cli_fail / "RUN_FAILED.json").read_text(encoding="utf-8"))
        _require(rf_cli["failure_code"] == "ERR_ELIGIBILITY_FAILED", "STAGING_VERIFY_FAILED")
        scan_blind_text_for_leakage(proc_cf.stdout + "\n" + proc_cf.stderr + "\n" + (out_cli_fail / "RUN_FAILED.json").read_text(encoding="utf-8"))
        _cleanup_ro_tree(out_cli_fail)
        n17_cases["committed_failure_dual_stream_parity"] = {
            "rc": proc_cf.returncode, "stdout": proc_cf.stdout.strip(), "stderr": proc_cf.stderr.strip(), "json_code": rf_cli["failure_code"],
        }
    neg["N17_cli_argparse_and_committed_failure_stream_parity"] = {"pass": True, "cases": n17_cases}

    results["negative_and_one_vote_failure_tests"] = neg

    return {
        "schema": "phase5_card4_stage1b_case2_synth_audit_v1",
        "STAGE1B_CASE2_SYNTH_V1_PASS": True,
        "governing_documents": gov_verified,
        "execution_context": {
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": script_sha,
            "uid": os.getuid(),
            "gid": os.getgid(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
            "network_hard_blocked_before_import": net_blocked,
            "gpu_used": False,
            "real_refs_or_manifest_opened": False,
            "runtime_versions": {
                "python": sys.version.split()[0],
                "gemmi": gemmi.__version__,
                "numpy": np.__version__,
                "torch": torch.__version__,
            },
            "external_wallclock_note": "External whole-process wallclock is recorded separately in stage1b_case2_synth_v1_external_timing.json.",
        },
        "authorized_real_input_whitelist_metadata_only": {
            "locked_out_root": str(LOCKED_REAL_OUT_ROOT),
            "blind_manifest": {"path": str(BLIND_MANIFEST_PATH), "size_bytes": BLIND_MANIFEST_SIZE, "sha256": BLIND_MANIFEST_SHA256},
            "refs": {k: {"path": str(v["cif_path"]), "size_bytes": v["size_bytes"], "sha256": v["sha256"]} for k, v in AUTHORIZED_REAL_REFS.items()},
        },
        "tests": results,
    }


# ---------------------------------------------------------------------------
# Authorized Single-Shot Root Real Execution Entry Point (NOT CALLED IN 1B SYNTH!)
# ---------------------------------------------------------------------------

def _assert_refs_dir_0700_root() -> None:
    st_d = os.stat(REFS_ASM1_DIR)
    _require(stat.S_IMODE(st_d.st_mode) == 0o700 and st_d.st_uid == 0 and st_d.st_gid == 0, "REFS_DIR_PERM_VIOLATION")


def run_stage1b_real(out_root: Path) -> Tuple[Dict[str, Any], str, str]:
    """Authorized single-shot root execution reading ONLY 9ZIF & 9N9C BA1 refs."""
    _require(os.getuid() == 0 and os.getgid() == 0, "REAL_MODE_REQUIRES_ROOT")
    _require(out_root.resolve() == LOCKED_REAL_OUT_ROOT.resolve(), "OUT_ROOT_NOT_LOCKED")
    _require(not out_root.exists(), "OUT_EXISTS")

    def _build_real() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
        for fname, exp_sha in GOVERNING_SHAS.items():
            actual = _sha256_bytes((C4_DIR / fname).read_bytes())
            _require(actual == exp_sha, "GOVERNING_SHA_MISMATCH")

        _assert_refs_dir_0700_root()
        man_bytes, man_meta = single_open_verified_bytes(
            BLIND_MANIFEST_PATH, expected_size=BLIND_MANIFEST_SIZE, expected_sha256=BLIND_MANIFEST_SHA256,
            require_nlink_one=True, require_root_owner=True,
        )
        manifest = json.loads(man_bytes.decode("utf-8"))

        source_meta: Dict[str, Any] = {"blind_manifest": man_meta, "refs": {}}
        target_results: Dict[str, Dict[str, Any]] = {}

        for tid in ("9ZIF", "9N9C"):
            spec = AUTHORIZED_REAL_REFS[tid]
            seqs = manifest["targets"][tid]["sequences"]
            exp_ents = spec["expected_entities"]
            _require(len(seqs) == len(exp_ents), "MANIFEST_ENTITY_MISMATCH")
            for s_got, s_exp in zip(seqs, exp_ents):
                _require(
                    s_got["entity_type"] == s_exp["entity_type"]
                    and int(s_got["count"]) == int(s_exp["count"])
                    and len(s_got["sequence"]) == int(s_exp["length"])
                    and _sha256_bytes(s_got["sequence"].encode("utf-8")) == s_exp["seq_sha256"],
                    "MANIFEST_SEQ_BINDING_MISMATCH",
                )
            cif_bytes, cif_meta = single_open_verified_bytes(
                spec["cif_path"], expected_size=spec["size_bytes"], expected_sha256=spec["sha256"],
                require_nlink_one=True, require_root_owner=True,
            )
            source_meta["refs"][tid] = cif_meta
            parsed = parse_ba1_cif_from_bytes(cif_bytes, spec["cif_path"].name, seqs)
            target_results[tid] = build_target_packets_and_audit(tid, parsed, opaque_order_seed_override=None)

        return target_results, source_meta

    return execute_stage1b_pipeline(
        out_root,
        build_fn=_build_real,
        post_read_check_fn=_assert_refs_dir_0700_root,
        expected_target_layouts=AUTHORIZED_REAL_EXPECTED_LAYOUTS,
        is_real_mode=True,
    )


class _SafeArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that never echoes raw flags/paths and always routes CLI errors to Stage1BError('BAD_ARGS')."""

    def error(self, message: str) -> None:  # type: ignore[override]
        raise Stage1BError("BAD_ARGS")


def _run_synthetic_cli_fail_probe(out_root: Path) -> Tuple[Dict[str, Any], str, str]:
    """Zero-data nobody probe exercising the real CLI committed-failure dual-stream exit path (N17)."""
    _require(os.getuid() == 65534 and os.getgid() == 65534, "UID_MUST_BE_NOBODY")
    _require(out_root.resolve() != LOCKED_REAL_OUT_ROOT.resolve(), "OUT_ROOT_NOT_LOCKED")
    _require(not out_root.exists(), "OUT_EXISTS")
    inp_f, cif_f = _build_well_separated_synthetic_complex(homodimer=False, n_contacts_a=12)
    res_f = build_target_packets_and_audit("SYNTH_CLI_FAIL", parse_ba1_cif_from_bytes(cif_f, "cli_f.cif.gz", inp_f), opaque_order_seed_override=17)
    return publish_stage1b_bundle_atomic(
        out_root, {"SYNTH_CLI_FAIL": res_f}, {"mode": "synthetic_cli_probe"},
        expected_target_layouts={"SYNTH_CLI_FAIL": res_f["entity_layout"]}, is_real_mode=False,
    )


def main() -> None:
    try:
        ap = _SafeArgumentParser(description="Phase 5 Card #4 Sub-Stage 1B Case-2 v1 Packet Constructor & Eligibility Auditor", exit_on_error=False)
        ap.add_argument("--synthetic_self_test", action="store_true", help="Run zero-data nobody synthetic & negative test suite")
        ap.add_argument("--out_json", type=str, default="", help="Output deterministic JSON path for --synthetic_self_test")
        ap.add_argument("--synthetic_cli_fail_probe", action="store_true", help="Zero-data nobody CLI committed-failure dual-stream probe")
        ap.add_argument("--run_stage1b_real", action="store_true", help="Authorized single-shot root run on 9ZIF & 9N9C")
        ap.add_argument("--out_root", type=str, default="", help="Explicit output root (required for --run_stage1b_real and --synthetic_cli_fail_probe)")
        args = ap.parse_args()

        n_modes = int(bool(args.synthetic_self_test)) + int(bool(args.synthetic_cli_fail_probe)) + int(bool(args.run_stage1b_real))
        _require(n_modes == 1, "BAD_ARGS")
        if args.synthetic_self_test:
            _require(bool(args.out_json), "BAD_ARGS")
            rep = run_synthetic_self_test()
            payload = json.dumps(rep, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(payload, encoding="utf-8")
            print(f"STAGE1B_CASE2_SYNTH_V1_PASS=TRUE uid={os.getuid()} out_sha={_sha256_bytes(payload.encode('utf-8'))}")
        elif args.synthetic_cli_fail_probe:
            _require(bool(args.out_root), "BAD_ARGS")
            res, summary_out, summary_err = _run_synthetic_cli_fail_probe(Path(args.out_root))
            print(summary_out)
            if not res.get("STAGE1B_ELIGIBILITY_PASS"):
                if summary_err:
                    sys.stderr.write(summary_err + "\n")
                sys.exit(2)
        else:
            _require(bool(args.out_root), "BAD_ARGS")
            res, summary_out, summary_err = run_stage1b_real(Path(args.out_root))
            print(summary_out)
            if not res.get("STAGE1B_ELIGIBILITY_PASS"):
                if summary_err:
                    sys.stderr.write(summary_err + "\n")
                sys.exit(2)
    except Stage1BError as exc:
        sys.stderr.write(f"STAGE1B_ERROR:{exc.public_code}\n")
        sys.exit(1)
    except argparse.ArgumentError:
        sys.stderr.write("STAGE1B_ERROR:ERR_PRECHECK_REFUSED\n")
        sys.exit(1)
    except Exception:
        sys.stderr.write("STAGE1B_ERROR:ERR_INTERNAL\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
