#!/usr/bin/env python3
"""Phase 5 Card #4 Stage-1 Sub-Stage 1B:
Deterministic Opaque Restraint Packet Constructor & Reference Eligibility Auditor
(ZERO GPU, ZERO weights, ZERO network, ZERO predicted-hit reporting).

Governing Documents (Precedence: 1B Pre-Lock v1 > 1A Closure Note v1 > Errata v1.2 > Addendum v1.1 > Pre-Lock v1):
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md      (a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md (185a50462eb88109404765caebd653c6e15fee06e054610e0bf6de6af41cd7b7)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ERRATA_v1.2.md   (2d07f51734bb636323814c0e7a4723b3fd2c359f84fa9bd58921443501546473)
- PHASE5_CARD4_STAGE1A_CLOSURE_NOTE_v1.md          (92c86688607643fc61bc8a310ac1aebc83576b8c1c1951a27c0f3c0cd6a8761d)
- PHASE5_CARD4_STAGE1B_PACKET_PRELOCK_v1.md        (5ac7a4e646183bb3cfebfa1001b8478b9a41a77eb5320ca52b5c7de34240913a)

Execution Modes (Strict OS UID Separation — NEVER Relaxed):
- `--synthetic_self_test --out_json <path>`: MUST run as `nobody` (65534:65534), `CUDA_VISIBLE_DEVICES=''`,
  hard-blocked network BEFORE imports; ZERO real files/refs read. Tests full positive & negative gates (P1-P4, N1-N11).
- `--run_stage1b_real --out_root <dir>`: MUST run as `root` (0:0) ONLY after explicit Codex #1 authorization.
  Preserves `refs_asm1` at `0700 root:root`, single-opens ONLY `9ZIF-assembly1.cif.gz` (6340cb0c...) &
  `9N9C-assembly1.cif.gz` (d9f51416...) with O_RDONLY | O_NOFOLLOW + SHA verification before decompressing.
  Publishes strictly isolated `stage1b_sealed_audit_v1/` (0700 root:root) and `stage1b_blind_packets_v1/`
  (0755 root:root, files 0444) atomically, or ONLY `RUN_FAILED.json` (0444) with ZERO blind deliverables on failure.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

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
REFS_ASM1_DIR = ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "track_0a_msa" / "refs_asm1"
BLIND_MANIFEST_PATH = ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "blind_workspace" / "blind_inputs_manifest_v2.json"

GOVERNING_SHAS: Dict[str, str] = {
    "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md": "a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2",
    "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md": "185a50462eb88109404765caebd653c6e15fee06e054610e0bf6de6af41cd7b7",
    "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ERRATA_v1.2.md": "2d07f51734bb636323814c0e7a4723b3fd2c359f84fa9bd58921443501546473",
    "PHASE5_CARD4_STAGE1A_CLOSURE_NOTE_v1.md": "92c86688607643fc61bc8a310ac1aebc83576b8c1c1951a27c0f3c0cd6a8761d",
    "PHASE5_CARD4_STAGE1B_PACKET_PRELOCK_v1.md": "5ac7a4e646183bb3cfebfa1001b8478b9a41a77eb5320ca52b5c7de34240913a",
}

BLIND_MANIFEST_SIZE = 18636
BLIND_MANIFEST_SHA256 = "1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac"

# Closed authorized reference file whitelist (from already-approved track_0a_msa_report.json f58ad0e4...)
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

# All 44 canonical derangements of (0, 1, 2, 3, 4) in exact lexicographic order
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

ALLOWED_BLIND_PACKET_KEYS = {"opaque_packet_id", "target", "d_max_A", "restraints"}
ALLOWED_BLIND_RESTRAINT_KEYS = {"group_id", "prot_entity_idx", "prot_res_1based", "rna_entity_idx", "rna_res_1based", "d_max_A"}


class Stage1BError(RuntimeError):
    """Structured Stage-1B fail-closed error carrying a machine-readable code."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details or {}


def _require(cond: bool, code: str, msg: str, details: Optional[Dict[str, Any]] = None) -> None:
    if not cond:
        raise Stage1BError(code, msg, details)


def _seed_u64(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("ascii")).digest()[:8], "big")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Carryover Stage-1A Caller Hard Guard (Codex #1 §174.2: Strict 1D torch.long)
# ---------------------------------------------------------------------------

def validate_1d_long_index_groups(
    groups: Sequence[torch.Tensor],
    n_atoms: int,
) -> List[torch.Tensor]:
    """Strict caller-side index guard closing Codex #1 §174.2 bool-indexing bug.

    Enforces BEFORE any conversion/indexing:
      - non-empty list of groups
      - each group is a torch.Tensor with dtype == torch.long (REJECTS bool, float, int32, etc.!)
      - 1D non-empty tensor
      - all indices within [0, n_atoms - 1], unique within group, disjoint across groups, covering 0..n_atoms-1.
    """
    _require(isinstance(n_atoms, int) and n_atoms > 0, "INVALID_N_ATOMS", f"n_atoms must be >0 int, got {n_atoms}")
    _require(len(groups) > 0, "EMPTY_GROUPS", "groups must be non-empty")
    seen: Set[int] = set()
    out: List[torch.Tensor] = []
    for gi, g in enumerate(groups):
        _require(isinstance(g, torch.Tensor), "INDEX_NOT_TENSOR", f"group {gi} is not a torch.Tensor")
        _require(g.dtype == torch.long, "INDEX_DTYPE_NOT_LONG", f"group {gi} dtype must be torch.long, got {g.dtype}")
        _require(g.ndim == 1 and g.numel() > 0, "INDEX_SHAPE_INVALID", f"group {gi} must be non-empty 1D, got {tuple(g.shape)}")
        vals = g.detach().cpu().tolist()
        _require(len(set(vals)) == len(vals), "DUP_ATOM_IN_GROUP", f"group {gi} has duplicate atom indices")
        for v in vals:
            _require(isinstance(v, int) and 0 <= v < n_atoms, "ATOM_INDEX_OOB", f"group {gi} index {v} out of [0,{n_atoms})")
            _require(v not in seen, "OVERLAPPING_GROUPS", f"atom index {v} appears in multiple groups")
            seen.add(v)
        out.append(g)
    _require(len(seen) == n_atoms, "INCOMPLETE_GROUP_COVERAGE", f"groups cover {len(seen)}/{n_atoms} atoms")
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
    """Open regular file ONCE with O_RDONLY | O_NOFOLLOW, verify fstat + SHA before returning bytes."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise Stage1BError("OPEN_NOFOLLOW_FAILED", f"Cannot safely open {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        _require(stat.S_ISREG(st.st_mode), "NOT_REGULAR_FILE", f"{path} is not a regular file")
        if require_nlink_one:
            _require(st.st_nlink == 1, "HARDLINK_REJECTED", f"{path} has nlink={st.st_nlink} != 1")
        if require_root_owner:
            _require(st.st_uid == 0 and st.st_gid == 0, "OWNER_NOT_ROOT", f"{path} owner {st.st_uid}:{st.st_gid} != 0:0")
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
        _require(len(raw) == expected_size, "SIZE_MISMATCH", f"{path.name}: size {len(raw)} != {expected_size}")
    actual_sha = _sha256_bytes(raw)
    _require(actual_sha == expected_sha256, "SHA256_MISMATCH", f"{path.name}: sha {actual_sha} != {expected_sha256}")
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
# Deterministic gemmi mmCIF Parser (Preserving Raw '.' / '?' Tokens)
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
        raise Stage1BError("GZIP_DECODE_FAILED", f"{source_name}: {exc}") from exc

    doc = gemmi.cif.read_string(cif_text)
    _require(len(doc) == 1, "CIF_BLOCK_COUNT", f"{source_name}: expected 1 CIF block, got {len(doc)}")
    block = doc.sole_block()

    # 1. Exact _entity_poly 1-to-1 binding against blind_inputs_manifest_v2
    ep_eids = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_entity_poly.entity_id")]
    ep_seqs = [
        _cif_unquote_nonmissing(v).replace("\n", "").replace(" ", "").upper()
        for v in _cif_raw_col(block, "_entity_poly.pdbx_seq_one_letter_code_can")
    ]
    _require(len(ep_eids) == len(ep_seqs) and len(ep_eids) > 0, "MISSING_ENTITY_POLY", f"{source_name}: missing _entity_poly")

    cif_eid_to_inp: Dict[str, int] = {}
    for eid, cseq in zip(ep_eids, ep_seqs):
        matched = [i for i, inp in enumerate(input_sequences) if str(inp["sequence"]).upper() == cseq]
        _require(len(matched) == 1, "ENTITY_BINDING_AMBIGUOUS", f"{source_name}: CIF entity {eid} (len={len(cseq)}) matched {matched}")
        _require(matched[0] not in cif_eid_to_inp.values(), "ENTITY_BINDING_DUPLICATE", f"{source_name}: duplicate mapping to input entity {matched[0]}")
        cif_eid_to_inp[eid] = matched[0]
    _require(len(cif_eid_to_inp) == len(input_sequences), "ENTITY_COUNT_MISMATCH", f"{source_name}: mapped {len(cif_eid_to_inp)} != {len(input_sequences)}")

    # 2. Optional _pdbx_poly_seq_scheme contiguous 1..L validation
    scheme_asym = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_pdbx_poly_seq_scheme.asym_id")]
    scheme_eid = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_pdbx_poly_seq_scheme.entity_id")]
    scheme_seq = _cif_raw_col(block, "_pdbx_poly_seq_scheme.seq_id")
    scheme_mon = [_cif_unquote_nonmissing(v).upper() for v in _cif_raw_col(block, "_pdbx_poly_seq_scheme.mon_id")]
    polymer_inventory_source = "entity_poly_default_1_to_L"
    if scheme_asym and len(scheme_asym) == len(scheme_seq) == len(scheme_mon):
        polymer_inventory_source = "pdbx_poly_seq_scheme"
        per_a: Dict[str, List[Tuple[int, str, Optional[str]]]] = {}
        for i in range(len(scheme_asym)):
            e = scheme_eid[i] if len(scheme_eid) == len(scheme_asym) else None
            if e is not None and e not in cif_eid_to_inp:
                continue
            per_a.setdefault(scheme_asym[i], []).append((int(scheme_seq[i]), scheme_mon[i], e))
        for a, rows in sorted(per_a.items()):
            rows.sort(key=lambda x: x[0])
            eid_a = rows[0][2]
            exp_len = len(str(input_sequences[cif_eid_to_inp[eid_a]]["sequence"])) if (eid_a in cif_eid_to_inp) else len(rows)
            _require([r[0] for r in rows] == list(range(1, exp_len + 1)), "POLY_SCHEME_GAP", f"{source_name}: scheme gap on {a}")

    # 3. Parse _atom_site preserving raw '.' and '?'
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
    _require(n_rows > 0, "EMPTY_ATOM_SITE", f"{source_name}: empty _atom_site")
    if not models:
        models = ["1"] * n_rows
    if not auth_asyms:
        auth_asyms = list(asyms)
    if not alt_ids_raw:
        alt_ids_raw = ["."] * n_rows

    entity_asyms_set: Dict[int, Set[str]] = {i: set() for i in range(len(input_sequences))}
    asym_to_auth: Dict[str, str] = {}
    selected_atom: Dict[Tuple[int, str, int, str], Dict[str, Any]] = {}
    modified_hetatm_by_res: Dict[str, int] = {}
    canonical_hetatm_normalized: Dict[str, int] = {}
    res_comp_seen: Dict[Tuple[int, str, int], str] = {}
    n_model_skipped = 0
    n_h_stripped = 0
    n_nonpoly_stripped = 0
    n_altloc_dropped = 0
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
        res1 = int(sid_raw)
        comp = comp_ids[idx]
        aname = atom_ids[idx]
        alt_raw = _cif_unquote_nonmissing(alt_ids_raw[idx])
        grp = groups[idx]

        entity_asyms_set[inp_idx].add(asym)
        if asym in asym_to_auth:
            _require(asym_to_auth[asym] == aasym, "AUTH_ASYM_CONFLICT", f"{source_name}: {asym} auth mismatch")
        else:
            asym_to_auth[asym] = aasym

        seq_str = str(input_sequences[inp_idx]["sequence"]).upper()
        _require(1 <= res1 <= len(seq_str), "SEQ_ID_OOB", f"{source_name}: {asym}:{res1} out of 1..{len(seq_str)}")

        is_can_name = (comp in CANONICAL_PROT_3) if etype == "proteinChain" else (comp in CANONICAL_RNA_3)
        if grp != "ATOM":
            if not is_can_name:
                k_mod = f"{asym}:{res1}:{comp}"
                modified_hetatm_by_res[k_mod] = modified_hetatm_by_res.get(k_mod, 0) + 1
                continue
            k_can = f"{asym}:{res1}:{comp}"
            canonical_hetatm_normalized[k_can] = canonical_hetatm_normalized.get(k_can, 0) + 1

        if etype == "proteinChain":
            _require(comp in AA3_TO_1, "NONCANONICAL_ATOM", f"{source_name}: protein comp {comp} at {asym}:{res1}")
            _require(AA3_TO_1[comp] == seq_str[res1 - 1], "SEQUENCE_MISMATCH", f"{source_name}: {asym}:{res1} {comp}!={seq_str[res1 - 1]}")
        else:
            _require(comp in RNA3_TO_1, "NONCANONICAL_ATOM", f"{source_name}: RNA comp {comp} at {asym}:{res1}")
            _require(RNA3_TO_1[comp] == seq_str[res1 - 1], "SEQUENCE_MISMATCH", f"{source_name}: {asym}:{res1} {comp}!={seq_str[res1 - 1]}")

        rkey = (inp_idx, asym, res1)
        if rkey in res_comp_seen:
            _require(res_comp_seen[rkey] == comp, "RES_COMP_CONFLICT", f"{source_name}: conflicting comp at {rkey}")
        else:
            res_comp_seen[rkey] = comp

        xyz = [float(xs[idx]), float(ys[idx]), float(zs[idx])]
        _require(all(math.isfinite(v) for v in xyz), "NONFINITE_COORD", f"{source_name}: non-finite coord at {asym}:{res1}:{aname}")

        akey = (inp_idx, asym, res1, aname)
        rk = _altloc_rank(alt_raw)
        if akey not in selected_atom:
            selected_atom[akey] = {"rank": rk, "alt": alt_raw, "xyz": xyz, "order": idx}
        else:
            prev = selected_atom[akey]
            if rk < prev["rank"]:
                n_altloc_dropped += 1
                selected_atom[akey] = {"rank": rk, "alt": alt_raw, "xyz": xyz, "order": idx}
            elif rk == prev["rank"]:
                n_dup_atom_conflicts += 1
            else:
                n_altloc_dropped += 1

    _require(n_dup_atom_conflicts == 0, "DUP_ATOM_CONFLICT", f"{source_name}: {n_dup_atom_conflicts} duplicate atom conflicts at equal altloc rank")

    entity_asyms: Dict[int, List[str]] = {}
    for inp_idx, inp in enumerate(input_sequences):
        al = sorted(entity_asyms_set[inp_idx])
        _require(len(al) == int(inp["count"]), "COPY_COUNT_MISMATCH", f"{source_name}: entity {inp_idx} copies {al} != count {inp['count']}")
        entity_asyms[inp_idx] = al

    prot_ents = [i for i, s in enumerate(input_sequences) if s["entity_type"] == "proteinChain"]
    rna_ents = [i for i, s in enumerate(input_sequences) if s["entity_type"] == "rnaSequence"]
    _require(len(prot_ents) == 1 and len(rna_ents) == 1, "ENTITY_LAYOUT_UNSUPPORTED", f"{source_name}: expected 1 protein entity + 1 RNA entity")
    prot_ent, rna_ent = prot_ents[0], rna_ents[0]

    heavy_by_chain_res: Dict[str, Dict[int, np.ndarray]] = {}
    centroid_by_chain_res: Dict[str, Dict[int, np.ndarray]] = {}
    tmp_atoms: Dict[Tuple[str, int], List[List[float]]] = {}
    for (_, asym, res1, _), rec in sorted(selected_atom.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[1]["order"])):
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
# Exact FP64 Contact Pools, Deterministic Packet Construction & Eligibility
# ---------------------------------------------------------------------------

def _pair_min_heavy_dist_fp64(A: np.ndarray, B: np.ndarray) -> float:
    diff = A[:, None, :] - B[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff, dtype=np.float64)
    val = float(math.sqrt(float(d2.min())))
    _require(math.isfinite(val), "NONFINITE_DIST", "Non-finite heavy-atom distance")
    return val


def _pair_centroid_dist_fp64(ca: np.ndarray, cb: np.ndarray) -> float:
    d = ca - cb
    val = float(math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])))
    _require(math.isfinite(val), "NONFINITE_DIST", "Non-finite centroid distance")
    return val


def _support_status(denom: int) -> str:
    if denom == 0:
        return "ZERO_DENOM_UNASSESSABLE"
    if denom < LOW_SUPPORT_IFACE_THRESH:
        return "LOW_SUPPORT_INTERFACE_DESCRIPTIVE_ONLY"
    return "ADEQUATE_INTERFACE_SUPPORT"


def _select_clean_farthest_point(
    c_rem: Sequence[Tuple[int, int]],
    l_prot: int,
    l_rna: int,
    k: int = K_RESTRAINTS,
) -> List[Tuple[int, int]]:
    """Exact deterministic farthest-point selection in normalized 2D sequence space."""
    _require(len(c_rem) >= k, "INELIGIBLE_CANDIDATE_EXHAUSTION", f"Only {len(c_rem)} candidates < {k}")
    ordered = sorted(c_rem)
    chosen: List[Tuple[int, int]] = [ordered[0]]
    used_p: Set[int] = {ordered[0][0]}
    used_r: Set[int] = {ordered[0][1]}

    for _ in range(1, k):
        feasible = [u for u in ordered if u[0] not in used_p and u[1] not in used_r]
        _require(len(feasible) > 0, "INELIGIBLE_CANDIDATE_EXHAUSTION", f"Exhausted distinct-(p,r) candidates at slot {len(chosen)}")
        scores: List[Tuple[float, Tuple[int, int]]] = []
        max_score = -1.0
        for u in feasible:
            d_min = min(
                math.hypot((u[0] - s[0]) / float(l_prot), (u[1] - s[1]) / float(l_rna))
                for s in chosen
            )
            scores.append((d_min, u))
            if d_min > max_score:
                max_score = d_min
        tied = [u for sc, u in scores if abs(sc - max_score) <= TIE_EPS]
        best = min(tied)  # deterministic lexicographic smallest (p, r)
        chosen.append(best)
        used_p.add(best[0])
        used_r.add(best[1])
    return chosen


def build_target_packets_and_audit(
    target_id: str,
    parsed: Dict[str, Any],
) -> Dict[str, Any]:
    """Build P=2 x 4-cond packets, common masks, and reference-only eligibility audit for one target."""
    prot_ent = int(parsed["prot_entity_idx"])
    rna_ent = int(parsed["rna_entity_idx"])
    l_prot = int(parsed["prot_length"])
    l_rna = int(parsed["rna_length"])
    prot_asyms: List[str] = list(parsed["prot_asyms"])
    rna_asyms: List[str] = list(parsed["rna_asyms"])
    heavy = parsed["heavy_by_chain_res"]
    cent = parsed["centroid_by_chain_res"]

    # Precompute exact FP64 bounding-sphere radii per residue for lossless triangle-inequality prefilter
    radius_by_chain_res: Dict[str, Dict[int, float]] = {}
    for ch_id in set(prot_asyms) | set(rna_asyms):
        r_map: Dict[int, float] = {}
        for r_idx, pts in heavy[ch_id].items():
            diff_r = pts - cent[ch_id][r_idx][None, :]
            r_map[r_idx] = float(math.sqrt(float(np.einsum("ij,ij->i", diff_r, diff_r, dtype=np.float64).max())))
        radius_by_chain_res[ch_id] = r_map

    # 1. Exact native scoring contact pool S_native_5A (per interface) + build pool C_build (<= 5 A & cent <= 12 A)
    s_native_5a: Dict[str, Set[Tuple[int, int]]] = {}
    pair_copy_dists: Dict[Tuple[int, int], Dict[str, Dict[str, float]]] = {}
    native_union: Set[Tuple[int, int]] = set()

    for pa in prot_asyms:
        p_h = heavy[pa]
        p_c = cent[pa]
        p_rad_map = radius_by_chain_res[pa]
        for ra in rna_asyms:
            ikey = f"{pa}:{ra}"
            s_native_5a[ikey] = set()
            r_h = heavy[ra]
            r_c = cent[ra]
            r_rad_map = radius_by_chain_res[ra]
            for p_res, p_xyz in sorted(p_h.items()):
                pc = p_c[p_res]
                prad = p_rad_map[p_res]
                for r_res, r_xyz in sorted(r_h.items()):
                    rc = r_c[r_res]
                    d_cent = _pair_centroid_dist_fp64(pc, rc)
                    # Lossless triangle-inequality lower bound: min_heavy >= d_cent - prad - rrad
                    if d_cent - (prad + r_rad_map[r_res]) > NATIVE_CONTACT_CUTOFF_A + 1e-9:
                        continue
                    d_min = _pair_min_heavy_dist_fp64(p_xyz, r_xyz)
                    if d_min <= NATIVE_CONTACT_CUTOFF_A:
                        s_native_5a[ikey].add((p_res, r_res))
                        native_union.add((p_res, r_res))
                        pair_copy_dists.setdefault((p_res, r_res), {})[ikey] = {
                            "min_heavy_A": d_min,
                            "centroid_A": d_cent,
                        }

    # Build pool C_build: in native_union AND min centroid distance across ALL resolved equivalent copy pairs <= 12.0 A
    c_build_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for p_res, r_res in sorted(native_union):
        resolved_cents: List[float] = []
        n_sat_12 = 0
        for pa in prot_asyms:
            for ra in rna_asyms:
                if p_res in cent[pa] and r_res in cent[ra]:
                    dc = _pair_centroid_dist_fp64(cent[pa][p_res], cent[ra][r_res])
                    resolved_cents.append(dc)
                    if dc <= BUILD_CENTROID_CUTOFF_A:
                        n_sat_12 += 1
        if resolved_cents:
            min_cent = min(resolved_cents)
            if min_cent <= BUILD_CENTROID_CUTOFF_A:
                c_build_meta[(p_res, r_res)] = {
                    "min_centroid_A": min_cent,
                    "n_copies_centroid_le12": n_sat_12,
                    "per_interface_native": pair_copy_dists.get((p_res, r_res), {}),
                }
    c_build = sorted(c_build_meta.keys())

    # 2. All-copies resolved non-contact decoy pool D_decoy_30A (>= 30.0 A heavy AND centroid on EVERY equivalent copy!)
    prot_resolved_all = sorted(set.intersection(*(set(heavy[pa].keys()) for pa in prot_asyms))) if prot_asyms else []
    rna_resolved_all = sorted(set.intersection(*(set(heavy[ra].keys()) for ra in rna_asyms))) if rna_asyms else []
    d_decoy_30a: List[Tuple[int, int]] = []
    decoy_min_dists: Dict[Tuple[int, int], Dict[str, float]] = {}

    for p_res in prot_resolved_all:
        for r_res in rna_resolved_all:
            if (p_res, r_res) in native_union:
                continue
            ok_all = True
            worst_h = math.inf
            worst_c = math.inf
            for pa in prot_asyms:
                p_xyz = heavy[pa][p_res]
                pc = cent[pa][p_res]
                for ra in rna_asyms:
                    dc = _pair_centroid_dist_fp64(pc, cent[ra][r_res])
                    if dc < DECOY_MIN_DIST_A:
                        ok_all = False
                        break
                    dh = _pair_min_heavy_dist_fp64(p_xyz, heavy[ra][r_res])
                    if dh < DECOY_MIN_DIST_A:
                        ok_all = False
                        break
                    if dh < worst_h:
                        worst_h = dh
                    if dc < worst_c:
                        worst_c = dc
                if not ok_all:
                    break
            if ok_all:
                d_decoy_30a.append((p_res, r_res))
                decoy_min_dists[(p_res, r_res)] = {"min_heavy_all_copies_A": worst_h, "min_centroid_all_copies_A": worst_c}

    # 3. Deterministic Clean selection for pkt_01 and pkt_02 (strict pair disjointness across packets)
    clean_by_pkt: Dict[str, List[Tuple[int, int]]] = {}
    used_clean_pairs: Set[Tuple[int, int]] = set()
    for pkt_num in range(1, N_PACKETS + 1):
        pkt_id = f"pkt_{pkt_num:02d}"
        c_rem = [u for u in c_build if u not in used_clean_pairs]
        sel = _select_clean_farthest_point(c_rem, l_prot, l_rna, k=K_RESTRAINTS)
        clean_by_pkt[pkt_id] = sel
        used_clean_pairs.update(sel)

    _require(len(set(clean_by_pkt["pkt_01"]) & set(clean_by_pkt["pkt_02"])) == 0, "CROSS_PKT_OVERLAP", "Clean pkt_01 & pkt_02 share a pair")
    shared_p_clean = sorted({p for p, _ in clean_by_pkt["pkt_01"]} & {p for p, _ in clean_by_pkt["pkt_02"]})
    shared_r_clean = sorted({r for _, r in clean_by_pkt["pkt_01"]} & {r for _, r in clean_by_pkt["pkt_02"]})

    # Helper to compute copy-anonymous min centroid distance for any (p, r)
    def _copy_anon_centroid_dist(p_res: int, r_res: int) -> Optional[float]:
        ds = [
            _pair_centroid_dist_fp64(cent[pa][p_res], cent[ra][r_res])
            for pa in prot_asyms
            for ra in rna_asyms
            if p_res in cent[pa] and r_res in cent[ra]
        ]
        return min(ds) if ds else None

    # 4. Build all 4 conditions per packet
    used_decoys_global: Set[Tuple[int, int]] = set()
    packets_sealed: Dict[str, Dict[str, Any]] = {}
    all_8_records: List[Dict[str, Any]] = []
    eligibility_failures: List[str] = []

    for pkt_num in range(1, N_PACKETS + 1):
        pkt_id = f"pkt_{pkt_num:02d}"
        clean_pairs = list(clean_by_pkt[pkt_id])

        # Contam20: fixed slot 4 replaced with 1 decoy from D_decoy_30A
        rng_c20 = np.random.Generator(np.random.PCG64(_seed_u64(f"PHASE5_CARD4_STAGE1B_V1|{target_id}|{pkt_id}|Contam20")))
        keep4 = clean_pairs[:4]
        keep4_p = {p for p, _ in keep4}
        keep4_r = {r for _, r in keep4}
        feas_c20 = [
            u for u in d_decoy_30a
            if u not in used_clean_pairs and u not in used_decoys_global and u[0] not in keep4_p and u[1] not in keep4_r
        ]
        _require(len(feas_c20) > 0, "INELIGIBLE_DECOY_EXHAUSTION", f"{target_id}/{pkt_id}: no feasible Contam20 decoy")
        decoy_c20 = feas_c20[int(rng_c20.permutation(len(feas_c20))[0])]
        used_decoys_global.add(decoy_c20)
        contam20_pairs = keep4 + [decoy_c20]

        # PermNull: exact derangement without inspecting native distances
        seed_pn = _seed_u64(f"PHASE5_CARD4_STAGE1B_V1|{target_id}|{pkt_id}|PermNull")
        perm = DERANGEMENTS_5[seed_pn % len(DERANGEMENTS_5)]
        permnull_pairs = [(clean_pairs[i][0], clean_pairs[perm[i]][1]) for i in range(K_RESTRAINTS)]
        _require(len(set(permnull_pairs) & set(clean_pairs)) == 0, "PERMNULL_FIXED_POINT", "PermNull shares pair with Clean")

        acc_5a = 0
        acc_12a = 0
        for pr in permnull_pairs:
            if pr in native_union:
                acc_5a += 1
            dc = _copy_anon_centroid_dist(pr[0], pr[1])
            if dc is not None and dc <= BUILD_CENTROID_CUTOFF_A:
                acc_12a += 1

        # Mismatch_W: 5 distinct-(p, r) decoys from D_decoy_30A
        rng_mw = np.random.Generator(np.random.PCG64(_seed_u64(f"PHASE5_CARD4_STAGE1B_V1|{target_id}|{pkt_id}|Mismatch_W")))
        forbid_mw = used_clean_pairs | used_decoys_global | set(permnull_pairs)
        pool_mw = [u for u in d_decoy_30a if u not in forbid_mw]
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
        _require(len(mw_pairs) == K_RESTRAINTS, "INELIGIBLE_DECOY_EXHAUSTION", f"{target_id}/{pkt_id}: only {len(mw_pairs)} Mismatch_W decoys < 5")
        used_decoys_global.update(mw_pairs)

        cond_map = {
            "Clean": clean_pairs,
            "Contam20": contam20_pairs,
            "PermNull": permnull_pairs,
            "Mismatch_W": mw_pairs,
        }

        # Strict uniqueness & copy-anonymous candidate expansion check across all 4 conditions
        n_copy_cands = len(prot_asyms) * len(rna_asyms)
        for cname, plist in cond_map.items():
            _require(len(plist) == K_RESTRAINTS, "BAD_K", f"{target_id}/{pkt_id}/{cname}: len != 5")
            _require(len(set(plist)) == K_RESTRAINTS, "DUP_PAIR", f"{target_id}/{pkt_id}/{cname}: duplicate pairs")
            _require(len({p for p, _ in plist}) == K_RESTRAINTS, "DUP_PROT_ENDPOINT", f"{target_id}/{pkt_id}/{cname}: duplicate prot res")
            _require(len({r for _, r in plist}) == K_RESTRAINTS, "DUP_RNA_ENDPOINT", f"{target_id}/{pkt_id}/{cname}: duplicate rna res")
            _require(n_copy_cands >= 1, "EMPTY_COPY_CANDS", "No copy candidates")

            restraints_blind = [
                {
                    "group_id": g_idx,
                    "prot_entity_idx": prot_ent,
                    "prot_res_1based": int(p_r),
                    "rna_entity_idx": rna_ent,
                    "rna_res_1based": int(r_r),
                    "d_max_A": RESTRAINT_DMAX_A,
                }
                for g_idx, (p_r, r_r) in enumerate(plist)
            ]
            all_8_records.append({
                "target": target_id,
                "packet_id": pkt_id,
                "condition": cname,
                "restraints_blind": restraints_blind,
                "native_centroid_min_A_per_group": [_copy_anon_centroid_dist(p_r, r_r) for p_r, r_r in plist],
            })

        # 5. Packet-level common unrestrained evaluation mask (±2 and ±4): union across ALL 4 conditions, both ends OR, all copies
        e_prot = sorted({p for plist in cond_map.values() for p, _ in plist})
        e_rna = sorted({r for plist in cond_map.values() for _, r in plist})

        def _filter_contacts(contacts: Set[Tuple[int, int]], margin: int) -> Set[Tuple[int, int]]:
            return {
                (p, r) for (p, r) in contacts
                if not (any(abs(p - ep) <= margin for ep in e_prot) or any(abs(r - er) <= margin for er in e_rna))
            }

        per_iface_denom: Dict[str, Dict[str, Any]] = {}
        pooled_total = 0
        pooled_pm2 = 0
        pooled_pm4 = 0
        for ikey, cset in sorted(s_native_5a.items()):
            k2 = _filter_contacts(cset, 2)
            k4 = _filter_contacts(cset, 4)
            _require(k4.issubset(k2) and k2.issubset(cset), "MASK_NESTING_VIOLATION", f"{target_id}/{pkt_id}/{ikey}: ±4 not subset of ±2")
            tot_n = len(cset)
            n2 = len(k2)
            n4 = len(k4)
            pooled_total += tot_n
            pooled_pm2 += n2
            pooled_pm4 += n4
            per_iface_denom[ikey] = {
                "total_native_5A": tot_n,
                "kept_pm2": n2,
                "excluded_pm2": tot_n - n2,
                "kept_pm4": n4,
                "excluded_pm4": tot_n - n4,
                "support_status_pm2": _support_status(n2),
                "support_status_pm4": _support_status(n4),
            }

        pkt_pass_pm2 = pooled_pm2 >= MIN_KEPT_PM2
        pkt_pass_pm4 = pooled_pm4 >= MIN_KEPT_PM4
        pkt_eligible = bool(pkt_pass_pm2 and pkt_pass_pm4)
        if not pkt_eligible:
            eligibility_failures.append(
                f"{target_id}/{pkt_id}: pooled kept_pm2={pooled_pm2} (min {MIN_KEPT_PM2}), kept_pm4={pooled_pm4} (min {MIN_KEPT_PM4})"
            )

        packets_sealed[pkt_id] = {
            "conditions": {
                cname: [
                    {"group_id": gi, "prot_entity_idx": prot_ent, "prot_res_1based": int(p), "rna_entity_idx": rna_ent, "rna_res_1based": int(r)}
                    for gi, (p, r) in enumerate(plist)
                ]
                for cname, plist in cond_map.items()
            },
            "contam20_slot_idx": 4,
            "contam20_decoy_min_dists": decoy_min_dists[decoy_c20],
            "permnull_derangement": list(perm),
            "n_permnull_accidental_native_5A": acc_5a,
            "n_permnull_accidental_centroid_12A": acc_12a,
            "common_mask_union_endpoints": {"prot_res_1based": e_prot, "rna_res_1based": e_rna},
            "per_interface_denominators": per_iface_denom,
            "pooled_denominators": {
                "total_native_5A": pooled_total,
                "kept_pm2": pooled_pm2,
                "excluded_pm2": pooled_total - pooled_pm2,
                "kept_pm4": pooled_pm4,
                "excluded_pm4": pooled_total - pooled_pm4,
                "support_status_pm2": _support_status(pooled_pm2),
                "support_status_pm4": _support_status(pooled_pm4),
            },
            "packet_eligible": pkt_eligible,
        }

    # 6. Deterministically assign shuffled opaque IDs so array order reveals nothing
    _require(len(all_8_records) == N_PACKETS * 4, "BAD_PACKET_COUNT", f"Expected 8 packets, got {len(all_8_records)}")
    rng_op = np.random.Generator(np.random.PCG64(_seed_u64(f"PHASE5_CARD4_STAGE1B_V1|{target_id}|OPAQUE_ORDER")))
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
            "native_centroid_min_A_per_group": rec["native_centroid_min_A_per_group"],
        }

    target_eligible = len(eligibility_failures) == 0
    return {
        "target": target_id,
        "target_eligible": target_eligible,
        "eligibility_failures": eligibility_failures,
        "parse_audit": parsed["parse_audit"],
        "polymer_inventory_source": parsed["polymer_inventory_source"],
        "entity_asyms": {str(k): v for k, v in parsed["entity_asyms"].items()},
        "asym_to_auth": parsed["asym_to_auth"],
        "resolved_counts": parsed["resolved_counts"],
        "missing_residues_counts": {k: len(v) for k, v in parsed["missing_residues"].items()},
        "pool_sizes": {
            "scoring_native_5A_per_interface": {k: len(v) for k, v in sorted(s_native_5a.items())},
            "scoring_native_5A_entity_union": len(native_union),
            "build_pool_5A_and_cent12A_unique_pairs": len(c_build),
            "decoy_pool_all_copies_ge30A_unique_pairs": len(d_decoy_30a),
        },
        "cross_packet_clean_endpoint_reuse": {
            "shared_prot_res_1based": shared_p_clean,
            "shared_rna_res_1based": shared_r_clean,
            "n_shared_prot": len(shared_p_clean),
            "n_shared_rna": len(shared_r_clean),
        },
        "packets": packets_sealed,
        "opaque_id_mapping": opaque_to_sealed,
        "blind_packets": blind_packets_list,
    }


def validate_blind_payload_schema(blind_payload: Mapping[str, Any]) -> None:
    """Strict allowlist schema validation on blind deliverable JSON BEFORE serialization."""
    _require(set(blind_payload.keys()) == {"schema", "governing_documents", "script_sha256", "targets"},
             "BLIND_SCHEMA_VIOLATION", f"Unexpected top keys: {sorted(blind_payload.keys())}")
    for tid, pkts in blind_payload["targets"].items():
        _require(isinstance(pkts, list) and len(pkts) == N_PACKETS * 4, "BLIND_SCHEMA_VIOLATION", f"{tid}: expected 8 packets")
        seen_op: Set[str] = set()
        for pkt in pkts:
            _require(set(pkt.keys()) == ALLOWED_BLIND_PACKET_KEYS, "BLIND_SCHEMA_VIOLATION", f"Unexpected packet keys: {sorted(pkt.keys())}")
            op_id = str(pkt["opaque_packet_id"])
            _require(op_id not in seen_op, "BLIND_SCHEMA_VIOLATION", f"Duplicate opaque_packet_id: {op_id}")
            seen_op.add(op_id)
            _require(pkt["target"] == tid and float(pkt["d_max_A"]) == RESTRAINT_DMAX_A, "BLIND_SCHEMA_VIOLATION", "Bad target/d_max")
            rems = pkt["restraints"]
            _require(isinstance(rems, list) and len(rems) == K_RESTRAINTS, "BLIND_SCHEMA_VIOLATION", "Bad restraints count")
            for gi, r in enumerate(rems):
                _require(set(r.keys()) == ALLOWED_BLIND_RESTRAINT_KEYS, "BLIND_SCHEMA_VIOLATION", f"Unexpected restraint keys: {sorted(r.keys())}")
                _require(r["group_id"] == gi and float(r["d_max_A"]) == RESTRAINT_DMAX_A, "BLIND_SCHEMA_VIOLATION", "Bad group_id/d_max")


def scan_blind_text_for_leakage(text: str, label: str) -> None:
    low = text.lower()
    hits = [tok for tok in FORBIDDEN_BLIND_TOKENS if tok in low]
    _require(len(hits) == 0, "BLIND_LEAKAGE_DETECTED", f"{label} contains forbidden tokens: {hits}")


def publish_stage1b_bundle(
    out_root: Path,
    target_results: Mapping[str, Dict[str, Any]],
    source_meta: Mapping[str, Any],
    *,
    is_real_mode: bool,
    injected_blind_corruptor: Optional[Any] = None,
) -> Dict[str, Any]:
    """Atomically publish isolated sealed (0700) + blind (0755/0444) dirs, or ONLY RUN_FAILED.json on any failure."""
    sealed_dir = out_root / "stage1b_sealed_audit_v1"
    blind_dir = out_root / "stage1b_blind_packets_v1"
    failed_json = out_root / "RUN_FAILED.json"
    _require(not sealed_dir.exists() and not blind_dir.exists() and not failed_json.exists(), "OUT_EXISTS", f"Output already exists under {out_root}")

    out_root.mkdir(parents=True, exist_ok=True)
    script_sha = _sha256_bytes(Path(__file__).resolve().read_bytes())

    def _write_failed(code: str, msg: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = {
            "schema": "phase5_card4_stage1b_run_failed_v1",
            "STAGE1B_ELIGIBILITY_PASS": False,
            "failure_code": code,
            "failure_message": msg,
            "blind_deliverables_published": False,
            "script_sha256": script_sha,
            "details": extra or {},
        }
        raw = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        failed_json.write_bytes(raw)
        os.chmod(failed_json, 0o444)
        return payload

    all_failures: List[str] = []
    for tid in sorted(target_results.keys()):
        if not target_results[tid]["target_eligible"]:
            all_failures.extend(target_results[tid]["eligibility_failures"])

    if all_failures:
        return _write_failed(
            "ELIGIBILITY_ONE_VOTE_FAILURE",
            "; ".join(all_failures),
            {"failed_targets": [t for t, r in sorted(target_results.items()) if not r["target_eligible"]]},
        )

    stage_tmp = Path(tempfile.mkdtemp(prefix=".stage1b_staging_", dir=str(out_root)))
    os.chmod(stage_tmp, 0o700)
    try:
        st_sealed = stage_tmp / "sealed"
        st_blind = stage_tmp / "blind"
        st_sealed.mkdir(mode=0o700)
        st_blind.mkdir(mode=0o755)

        blind_payload: Dict[str, Any] = {
            "schema": "phase5_card4_stage1b_opaque_packets_blind_v1",
            "governing_documents": GOVERNING_SHAS,
            "script_sha256": script_sha,
            "targets": {tid: target_results[tid]["blind_packets"] for tid in sorted(target_results.keys())},
        }
        if injected_blind_corruptor is not None:
            injected_blind_corruptor(blind_payload)

        validate_blind_payload_schema(blind_payload)
        blind_txt = json.dumps(blind_payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        scan_blind_text_for_leakage(blind_txt, "stage1b_opaque_packets_blind.json")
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
        blind_man_txt = json.dumps(blind_manifest_payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        scan_blind_text_for_leakage(blind_man_txt, "BLIND_MANIFEST.json")
        blind_man_bytes = blind_man_txt.encode("utf-8")
        blind_man_sha = _sha256_bytes(blind_man_bytes)

        (st_blind / "stage1b_opaque_packets_blind.json").write_bytes(blind_bytes)
        (st_blind / "BLIND_MANIFEST.json").write_bytes(blind_man_bytes)
        os.chmod(st_blind / "stage1b_opaque_packets_blind.json", 0o444)
        os.chmod(st_blind / "BLIND_MANIFEST.json", 0o444)

        sealed_payload = {
            "schema": "phase5_card4_stage1b_sealed_packet_manifest_v1",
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

        pub_manifest = {
            "schema": "phase5_card4_stage1b_publish_manifest_v1",
            "STAGE1B_ELIGIBILITY_PASS": True,
            "script_sha256": script_sha,
            "sealed_dir": {
                "path": str(sealed_dir),
                "mode": "0o700",
                "files": {
                    "stage1b_sealed_packet_manifest.json": {"size_bytes": len(sealed_bytes), "sha256": sealed_sha, "mode": "0o444"},
                },
            },
            "blind_dir": {
                "path": str(blind_dir),
                "mode": "0o755",
                "files": {
                    "stage1b_opaque_packets_blind.json": {"size_bytes": len(blind_bytes), "sha256": blind_sha, "mode": "0o444"},
                    "BLIND_MANIFEST.json": {"size_bytes": len(blind_man_bytes), "sha256": blind_man_sha, "mode": "0o444"},
                },
            },
        }
        pub_bytes = (json.dumps(pub_manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")

        (st_sealed / "stage1b_sealed_packet_manifest.json").write_bytes(sealed_bytes)
        (st_sealed / "PUBLISH_MANIFEST.json").write_bytes(pub_bytes)
        os.chmod(st_sealed / "stage1b_sealed_packet_manifest.json", 0o444)
        os.chmod(st_sealed / "PUBLISH_MANIFEST.json", 0o444)

        # Atomic directory publish
        os.rename(st_sealed, sealed_dir)
        os.rename(st_blind, blind_dir)
        os.chmod(sealed_dir, 0o700)
        os.chmod(blind_dir, 0o755)
        stage_tmp.rmdir()

        return {
            "STAGE1B_ELIGIBILITY_PASS": True,
            "blind_deliverables_published": True,
            "sealed_manifest_sha256": sealed_sha,
            "blind_packets_sha256": blind_sha,
            "blind_manifest_sha256": blind_man_sha,
            "publish_manifest_sha256": _sha256_bytes(pub_bytes),
        }
    except Stage1BError as exc:
        shutil.rmtree(stage_tmp, ignore_errors=True)
        shutil.rmtree(blind_dir, ignore_errors=True)
        shutil.rmtree(sealed_dir, ignore_errors=True)
        return _write_failed(exc.code, exc.message, exc.details)
    except Exception as exc:
        shutil.rmtree(stage_tmp, ignore_errors=True)
        shutil.rmtree(blind_dir, ignore_errors=True)
        shutil.rmtree(sealed_dir, ignore_errors=True)
        return _write_failed("UNEXPECTED_PUBLISH_ERROR", str(exc))


# ---------------------------------------------------------------------------
# Synthetic mmCIF Generator & Full Zero-Data Positive/Negative Test Suite
# ---------------------------------------------------------------------------

def _make_synthetic_cif_gz(
    entities: Sequence[Tuple[str, str, str]],  # (entity_id, seq_1letter, poly_type)
    atom_rows: Sequence[Tuple[str, str, str, str, str, str, str, str, str, str, float, float, float]],
    *,
    include_poly_scheme: bool = True,
    scheme_asyms: Sequence[Tuple[str, str, int]] = (),  # (asym_id, entity_id, length)
) -> bytes:
    lines = ["data_SYNTH", "#", "loop_", "_entity_poly.entity_id", "_entity_poly.type", "_entity_poly.pdbx_seq_one_letter_code_can"]
    for eid, seq, ptype in entities:
        lines.append(f"{eid} {ptype} {seq}")
    if include_poly_scheme and scheme_asyms:
        lines += ["#", "loop_", "_pdbx_poly_seq_scheme.asym_id", "_pdbx_poly_seq_scheme.entity_id", "_pdbx_poly_seq_scheme.seq_id", "_pdbx_poly_seq_scheme.mon_id"]
        seq_map = {eid: seq for eid, seq, _ in entities}
        inv_aa = {v: k for k, v in AA3_TO_1.items()}
        for asym, eid, length in scheme_asyms:
            s = seq_map[eid]
            is_prot = any(e == eid and pt == "polypeptide(L)" for e, _, pt in entities)
            for idx1 in range(1, length + 1):
                mon = inv_aa[s[idx1 - 1]] if is_prot else s[idx1 - 1]
                lines.append(f"{asym} {eid} {idx1} {mon}")
    lines += [
        "#", "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.pdbx_PDB_model_num",
        "_atom_site.label_entity_id", "_atom_site.label_asym_id", "_atom_site.auth_asym_id",
        "_atom_site.label_seq_id", "_atom_site.label_comp_id", "_atom_site.label_atom_id",
        "_atom_site.type_symbol", "_atom_site.label_alt_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
    ]
    for i, r in enumerate(atom_rows, start=1):
        grp, mod, eid, asym, aasym, sid, comp, aname, elem, alt, x, y, z = r
        aq = f'"{aname}"' if "'" in aname else aname
        lines.append(f"{grp} {i} {mod} {eid} {asym} {aasym} {sid} {comp} {aq} {elem} {alt} {x:.8f} {y:.8f} {z:.8f}")
    return gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), mtime=0)


def _build_well_separated_synthetic_complex(
    n_prot: int = 160,
    n_rna: int = 160,
    *,
    homodimer: bool = False,
    swap_ab: bool = False,
    n_contacts_a: int = 100,
    n_contacts_b: int = 100,
    inject_all_close_for_accidental: bool = False,
    leave_copy_b_decoy_unresolved: bool = False,
    make_copy_b_decoy_close: bool = False,
    add_edge_cases: bool = False,
) -> Tuple[List[Dict[str, Any]], bytes]:
    """Construct clean synthetic 1P/1R or 2P/1R mmCIF with exact controllable contacts & decoys."""
    seq_p = "A" * n_prot
    seq_r = "G" * n_rna
    inp_seqs = [
        {"entity_type": "proteinChain", "count": 2 if homodimer else 1, "length": n_prot, "sequence": seq_p},
        {"entity_type": "rnaSequence", "count": 1, "length": n_rna, "sequence": seq_r},
    ]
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

    contact_zone_max = max(n_contacts_a, n_contacts_b if homodimer else 0)
    # Place RNA residues:
    # - 1..100: along x = 10 * i, y = 0, z = 0 (contact-zone RNA)
    # - 101..n_rna: far away at x = 10 * i, y = 500, z = 0 (decoy-zone RNA, >= 500 A from contact zone)
    rna_pos: Dict[int, Tuple[float, float, float]] = {}
    for r in range(1, n_rna + 1):
        if r <= contact_zone_max:
            if inject_all_close_for_accidental:
                # Place all contact-zone RNA in a tight 1.5 A cluster near origin so ANY derangement hits native!
                rna_pos[r] = (0.01 * r, 0.0, 0.0)
            else:
                rna_pos[r] = (10.0 * r, 0.0, 0.0)
        else:
            rna_pos[r] = (10.0 * (r - contact_zone_max), 500.0, 0.0)
        _add_res("2", "C", r, False, rna_pos[r])

    # Place Protein Copy A (asym 'A' or swapped 'B')
    asym_a = "B" if (homodimer and swap_ab) else "A"
    asym_b = "A" if (homodimer and swap_ab) else "B"

    for p in range(1, n_prot + 1):
        if add_edge_cases and p == n_prot:
            continue  # Leave last residue intentionally unresolved to test missing_residues handling!
        if p <= n_contacts_a:
            if inject_all_close_for_accidental:
                px, py, pz = 0.01 * p, 3.0, 0.0
            else:
                px, py, pz = 10.0 * p, 4.0, 0.0
            _add_res("1", asym_a, p, True, (px, py, pz))
        else:
            _add_res("1", asym_a, p, True, (10.0 * (p - contact_zone_max), -500.0, 0.0))

    if homodimer:
        for p in range(1, n_prot + 1):
            if p <= n_contacts_b:
                px, py, pz = 10.0 * p, -4.0, 0.0
                _add_res("1", asym_b, p, True, (px, py, pz))
            else:
                if leave_copy_b_decoy_unresolved:
                    continue
                if make_copy_b_decoy_close:
                    _add_res("1", asym_b, p, True, (10.0 * (p - contact_zone_max), 480.0, 0.0))
                else:
                    _add_res("1", asym_b, p, True, (10.0 * (p - contact_zone_max), -600.0, 0.0))

    if add_edge_cases:
        rows.append(("ATOM", "1", "1", asym_a, asym_a, "1", "ALA", "HA", "H", ".", 10.0, 4.0, 0.0))
        rows.append(("ATOM", "1", "1", asym_a, asym_a, "1", "ALA", "DA", "D", ".", 10.0, 4.0, 0.0))
        rows.append(("HETATM", "1", "99", "Z", "Z", ".", "MG", "MG", "MG", ".", 0.0, 0.0, 0.0))
        rows.append(("ATOM", "2", "1", asym_a, asym_a, "1", "ALA", "CA", "C", ".", 999.0, 999.0, 999.0))
        rows.append(("ATOM", "1", "1", asym_a, asym_a, "1", "ALA", "CA", "C", "B", 999.0, 999.0, 999.0))
        rows.append(("ATOM", "1", "1", asym_a, asym_a, "157", "ALA", "N", "N", "B", 999.0, -500.0, 0.0))
        rows.append(("ATOM", "1", "1", asym_a, asym_a, "157", "ALA", "N", "N", "A", 570.0, -500.0, 0.0))
        rows.append(("HETATM", "1", "1", asym_a, asym_a, "159", "MSE", "SE", "SE", ".", 590.0, -500.0, 1.0))
        rows.append(("HETATM", "1", "1", asym_a, asym_a, "158", "ALA", "N", "N", "?", 580.0, -500.0, 1.0))

    entities = [("1", seq_p, "polypeptide(L)"), ("2", seq_r, "polyribonucleotide")]
    scheme = [(asym_a, "1", n_prot), ("C", "2", n_rna)]
    if homodimer:
        scheme = sorted([(asym_a, "1", n_prot), (asym_b, "1", n_prot), ("C", "2", n_rna)])
    return inp_seqs, _make_synthetic_cif_gz(entities, rows, include_poly_scheme=True, scheme_asyms=scheme)


def run_synthetic_self_test() -> Dict[str, Any]:
    """Run complete zero-data nobody synthetic positive (P1-P4) & negative (N1-N11) verification."""
    _require(os.getuid() == 65534 and os.getgid() == 65534, "UID_MUST_BE_NOBODY", f"Expected 65534:65534, got {os.getuid()}:{os.getgid()}")

    # Verify governing pre-lock documents exist & match exact SHA-256
    gov_verified: Dict[str, str] = {}
    for fname, exp_sha in GOVERNING_SHAS.items():
        p = C4_DIR / fname
        actual = _sha256_bytes(p.read_bytes())
        _require(actual == exp_sha, "GOVERNING_SHA_MISMATCH", f"{fname}: {actual} != {exp_sha}")
        gov_verified[fname] = actual

    # Verify network block works before anything else
    net_blocked = False
    try:
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)
    except RuntimeError as exc:
        net_blocked = "NETWORK_HARD_BLOCKED_IN_STAGE1B" in str(exc)
    _require(net_blocked, "NET_BLOCK_FAIL", "Network block check failed")

    results: Dict[str, Any] = {}

    # --- P1: Exact FP64 threshold boundaries (5.0 A scoring, 12.0 A centroid build, 30.0 A decoy) ---
    seq_p = "A" * 10
    seq_r = "G" * 10
    inp_p1 = [
        {"entity_type": "proteinChain", "count": 1, "length": 10, "sequence": seq_p},
        {"entity_type": "rnaSequence", "count": 1, "length": 10, "sequence": seq_r},
    ]
    rows_p1 = []
    # Pair (1,1): heavy=4.999999, cent=4.999999 -> IN S_native_5A & IN C_build
    # Pair (2,2): heavy=5.000000, cent=5.000000 -> IN S_native_5A & IN C_build
    # Pair (3,3): heavy=5.000001, cent=5.000001 -> NOT in S_native_5A
    # Pair (4,4): heavy=4.0, cent=12.000000 (prot atom1 at 0, atom2 at -16 => cent=-8; rna at +4 => heavy=4, cent=12.0!) -> IN S_native_5A & IN C_build
    # Pair (5,5): heavy=4.0, cent=12.000001 -> IN S_native_5A ONLY, NOT in C_build!
    # Pair (6,6): heavy=29.999999, cent=29.999999 -> NOT decoy
    # Pair (7,7): heavy=30.000000, cent=30.000000 -> IN decoy
    # Pair (8,8): heavy=30.000001, cent=30.000001 -> IN decoy
    specs_p1 = [
        (1, 0.0, [(0.0, 0.0, 0.0)], [(4.999999, 0.0, 0.0)]),
        (2, 100.0, [(0.0, 100.0, 0.0)], [(5.000000, 100.0, 0.0)]),
        (3, 200.0, [(0.0, 200.0, 0.0)], [(5.000001, 200.0, 0.0)]),
        (4, 300.0, [(0.0, 300.0, 0.0), (-16.0, 300.0, 0.0)], [(4.0, 300.0, 0.0)]),
        (5, 400.0, [(0.0, 400.0, 0.0), (-16.000002, 400.0, 0.0)], [(4.0, 400.0, 0.0)]),
        (6, 500.0, [(0.0, 500.0, 0.0)], [(29.999999, 500.0, 0.0)]),
        (7, 600.0, [(0.0, 600.0, 0.0)], [(30.000000, 600.0, 0.0)]),
        (8, 700.0, [(0.0, 700.0, 0.0)], [(30.000001, 700.0, 0.0)]),
    ]
    for ridx, _, p_pts, r_pts in specs_p1:
        for ai, (x, y, z) in enumerate(p_pts):
            rows_p1.append(("ATOM", "1", "1", "A", "A", str(ridx), "ALA", f"C{ai}", "C", ".", x, y, z))
        for ai, (x, y, z) in enumerate(r_pts):
            rows_p1.append(("ATOM", "1", "2", "C", "C", str(ridx), "G", f"P{ai}", "P", ".", x, y, z))
    cif_p1 = _make_synthetic_cif_gz([("1", seq_p, "polypeptide(L)"), ("2", seq_r, "polyribonucleotide")], rows_p1, include_poly_scheme=False)
    parsed_p1 = parse_ba1_cif_from_bytes(cif_p1, "synth_p1.cif.gz", inp_p1)
    # Inspect raw contact/build/decoy classification directly
    hA, hC = parsed_p1["heavy_by_chain_res"]["A"], parsed_p1["heavy_by_chain_res"]["C"]
    cA, cC = parsed_p1["centroid_by_chain_res"]["A"], parsed_p1["centroid_by_chain_res"]["C"]
    s5 = {(i, i) for i in range(1, 9) if _pair_min_heavy_dist_fp64(hA[i], hC[i]) <= NATIVE_CONTACT_CUTOFF_A}
    cb = {(i, i) for (i, _) in s5 if _pair_centroid_dist_fp64(cA[i], cC[i]) <= BUILD_CENTROID_CUTOFF_A}
    dec_diag = {(i, i) for i in range(1, 9) if (i, i) not in s5 and _pair_min_heavy_dist_fp64(hA[i], hC[i]) >= DECOY_MIN_DIST_A and _pair_centroid_dist_fp64(cA[i], cC[i]) >= DECOY_MIN_DIST_A}
    _require(s5 == {(1, 1), (2, 2), (4, 4), (5, 5)}, "P1_FAIL", f"Unexpected s5={s5}")
    _require(cb == {(1, 1), (2, 2), (4, 4)}, "P1_FAIL", f"Unexpected cb={cb}")
    _require(dec_diag == {(7, 7), (8, 8)}, "P1_FAIL", f"Unexpected dec={dec_diag}")
    results["P1_threshold_boundaries_fp64"] = {
        "pass": True,
        "s_native_5A_diag_ids": sorted(i for i, _ in s5),
        "c_build_12A_diag_ids": sorted(i for i, _ in cb),
        "decoy_30A_diag_ids": sorted(i for i, _ in dec_diag),
    }

    # --- P2: Full end-to-end 1P/1R + 2P/1R homodimer pass + atomic publish + zero-leakage + PermNull accidental count ---
    inp_1p, cif_1p = _build_well_separated_synthetic_complex(homodimer=False, add_edge_cases=True)
    inp_2p, cif_2p = _build_well_separated_synthetic_complex(homodimer=True)
    parsed_1p = parse_ba1_cif_from_bytes(cif_1p, "synth_1p.cif.gz", inp_1p)
    parsed_2p = parse_ba1_cif_from_bytes(cif_2p, "synth_2p.cif.gz", inp_2p)
    res_1p = build_target_packets_and_audit("SYNTH_1P", parsed_1p)
    res_2p = build_target_packets_and_audit("SYNTH_2P", parsed_2p)
    _require(res_1p["target_eligible"] and res_2p["target_eligible"], "P2_FAIL", "Synthetic 1P/2P should be eligible")
    _require(res_1p["parse_audit"]["n_h_stripped"] == 2 and res_1p["parse_audit"]["n_altloc_dropped"] == 2, "P2_PARSE_FAIL", f"Edge-case parse counts wrong: {res_1p['parse_audit']}")
    _require(res_1p["missing_residues_counts"]["A"] == 1 and 160 in parsed_1p["missing_residues"]["A"], "P2_MISSING_FAIL", "Missing res 160 not tracked")
    _require(all(r["prot_res_1based"] != 160 for pkt in res_1p["blind_packets"] for r in pkt["restraints"]), "P2_MISSING_USED", "Unresolved res 160 used in restraint")
    _require(len(res_1p["parse_audit"]["modified_hetatm_excluded_res_atom_counts"]) == 1, "P2_MOD_HET_FAIL", "Modified HETATM not logged")
    _require(len(res_1p["parse_audit"]["canonical_hetatm_normalized_res_atom_counts"]) == 1, "P2_CAN_HET_FAIL", "Canonical HETATM not logged")

    # Dedicated accidental PermNull test: all contact-zone pairs mutually <= 4 A -> ALL 5 PermNull pairs accidentally native, faithfully counted with ZERO redraw!
    inp_acc, cif_acc = _build_well_separated_synthetic_complex(n_prot=80, n_rna=80, homodimer=False, n_contacts_a=30, inject_all_close_for_accidental=True)
    res_acc = build_target_packets_and_audit("SYNTH_ACC", parse_ba1_cif_from_bytes(cif_acc, "acc.cif.gz", inp_acc))
    exp_perm_acc = list(DERANGEMENTS_5[_seed_u64("PHASE5_CARD4_STAGE1B_V1|SYNTH_ACC|pkt_01|PermNull") % len(DERANGEMENTS_5)])
    _require(res_acc["packets"]["pkt_01"]["n_permnull_accidental_native_5A"] == 5 and res_acc["packets"]["pkt_01"]["n_permnull_accidental_centroid_12A"] == 5,
             "P2_PERMNULL_ACC_FAIL", f"Expected 5 accidental PermNull hits, got {res_acc['packets']['pkt_01']}")
    _require(res_acc["packets"]["pkt_01"]["permnull_derangement"] == exp_perm_acc, "P2_PERMNULL_REDRAW", "PermNull derangement was altered!")

    with tempfile.TemporaryDirectory(prefix="s1b_p2_") as td:
        td_p = Path(td)
        pub = publish_stage1b_bundle(td_p, {"SYNTH_1P": res_1p, "SYNTH_2P": res_2p}, {"mode": "synthetic"}, is_real_mode=False)
        _require(pub["STAGE1B_ELIGIBILITY_PASS"] and pub["blind_deliverables_published"], "P2_PUB_FAIL", f"Publish failed: {pub}")
        s_dir = td_p / "stage1b_sealed_audit_v1"
        b_dir = td_p / "stage1b_blind_packets_v1"
        _require(stat.S_IMODE(s_dir.stat().st_mode) == 0o700 and stat.S_IMODE(b_dir.stat().st_mode) == 0o755, "P2_MODE_FAIL", "Dir modes mismatch")
        _require(sorted(p.name for p in b_dir.iterdir()) == ["BLIND_MANIFEST.json", "stage1b_opaque_packets_blind.json"], "P2_BLIND_FILES", "Unexpected blind dir entries")
        _require(sorted(p.name for p in s_dir.iterdir()) == ["PUBLISH_MANIFEST.json", "stage1b_sealed_packet_manifest.json"], "P2_SEALED_FILES", "Unexpected sealed dir entries")
        for f in list(b_dir.iterdir()) + list(s_dir.iterdir()):
            _require(stat.S_IMODE(f.stat().st_mode) == 0o444, "P2_FILE_MODE_FAIL", f"{f.name} not 0444")
        blind_txt = (b_dir / "stage1b_opaque_packets_blind.json").read_text(encoding="utf-8")
        scan_blind_text_for_leakage(blind_txt, "P2_readback")
        p2_blind_sha = pub["blind_packets_sha256"]
        p2_sealed_sha = pub["sealed_manifest_sha256"]
        # Make temp files writable before TemporaryDirectory cleanup
        for d in (s_dir, b_dir):
            os.chmod(d, 0o700)
            for f in d.iterdir():
                os.chmod(f, 0o600)

    results["P2_full_pipeline_1P1R_and_2P1R_pass"] = {
        "pass": True,
        "synth_1p_pkt01_pm2_pm4": [res_1p["packets"]["pkt_01"]["pooled_denominators"]["kept_pm2"], res_1p["packets"]["pkt_01"]["pooled_denominators"]["kept_pm4"]],
        "synth_acc_pkt01_permnull_accidental_5A_and_12A_no_redraw": [
            res_acc["packets"]["pkt_01"]["n_permnull_accidental_native_5A"],
            res_acc["packets"]["pkt_01"]["n_permnull_accidental_centroid_12A"],
        ],
        "blind_packets_sha256": p2_blind_sha,
        "sealed_manifest_sha256": p2_sealed_sha,
    }

    # --- P3: Homodimer A<->B copy-swap invariance (byte-identical blind packets & pooled denominators) ---
    inp_sw0, cif_sw0 = _build_well_separated_synthetic_complex(homodimer=True, swap_ab=False)
    inp_sw1, cif_sw1 = _build_well_separated_synthetic_complex(homodimer=True, swap_ab=True)
    r_sw0 = build_target_packets_and_audit("SYNTH_SWAP", parse_ba1_cif_from_bytes(cif_sw0, "sw0.cif.gz", inp_sw0))
    r_sw1 = build_target_packets_and_audit("SYNTH_SWAP", parse_ba1_cif_from_bytes(cif_sw1, "sw1.cif.gz", inp_sw1))
    b_sw0 = json.dumps(r_sw0["blind_packets"], sort_keys=True)
    b_sw1 = json.dumps(r_sw1["blind_packets"], sort_keys=True)
    _require(b_sw0 == b_sw1, "P3_SWAP_FAIL", "Homodimer A<->B swap changed blind packets")
    _require(r_sw0["packets"]["pkt_01"]["pooled_denominators"] == r_sw1["packets"]["pkt_01"]["pooled_denominators"], "P3_SWAP_DENOM_FAIL", "Swap changed pooled denoms")
    results["P3_homodimer_copy_swap_invariance"] = {"pass": True, "blind_json_byte_identical": True, "sha256": _sha256_bytes(b_sw0.encode())}

    # --- P4: Zero-denom (==0), low-support (<5), and exact adequate boundary (==5) per-interface classification ---
    inp_low, cif_low = _build_well_separated_synthetic_complex(homodimer=True, n_contacts_a=100, n_contacts_b=4)
    r_low = build_target_packets_and_audit("SYNTH_LOW", parse_ba1_cif_from_bytes(cif_low, "low.cif.gz", inp_low))
    inp_ls, cif_ls = _build_well_separated_synthetic_complex(homodimer=True, n_contacts_a=100, n_contacts_b=8)
    r_ls = build_target_packets_and_audit("SYNTH_LS", parse_ba1_cif_from_bytes(cif_ls, "ls.cif.gz", inp_ls))
    inp_ad, cif_ad = _build_well_separated_synthetic_complex(homodimer=True, n_contacts_a=100, n_contacts_b=10)
    r_ad = build_target_packets_and_audit("SYNTH_AD", parse_ba1_cif_from_bytes(cif_ad, "ad.cif.gz", inp_ad))
    bc_zero_stat = r_low["packets"]["pkt_01"]["per_interface_denominators"]["B:C"]["support_status_pm4"]
    bc_low_n4 = r_ls["packets"]["pkt_01"]["per_interface_denominators"]["B:C"]["kept_pm4"]
    bc_low_stat = r_ls["packets"]["pkt_01"]["per_interface_denominators"]["B:C"]["support_status_pm4"]
    bc_ad_n4 = r_ad["packets"]["pkt_01"]["per_interface_denominators"]["B:C"]["kept_pm4"]
    bc_ad_stat = r_ad["packets"]["pkt_01"]["per_interface_denominators"]["B:C"]["support_status_pm4"]
    _require(r_low["target_eligible"] and bc_zero_stat == "ZERO_DENOM_UNASSESSABLE", "P4_ZERO_FAIL", f"Got {bc_zero_stat}")
    _require(r_ls["target_eligible"] and 0 < bc_low_n4 < 5 and bc_low_stat == "LOW_SUPPORT_INTERFACE_DESCRIPTIVE_ONLY", "P4_LOW_FAIL", f"Got n4={bc_low_n4}, stat={bc_low_stat}")
    _require(r_ad["target_eligible"] and bc_ad_n4 == 5 and bc_ad_stat == "ADEQUATE_INTERFACE_SUPPORT", "P4_AD_FAIL", f"Got n4={bc_ad_n4}, stat={bc_ad_stat}")
    results["P4_low_support_and_zero_denom_classification"] = {
        "pass": True,
        "zero_iface_status": bc_zero_stat,
        "low_iface_kept_pm4": bc_low_n4,
        "low_iface_status": bc_low_stat,
        "exact5_iface_kept_pm4": bc_ad_n4,
        "exact5_iface_status": bc_ad_stat,
    }

    # --- NEGATIVE / ONE-VOTE FAILURE TESTS (N1..N11) ---
    neg: Dict[str, Any] = {}

    # N1: --run_stage1b_real rejects nobody (subproc, zero dir created)
    with tempfile.TemporaryDirectory(prefix="s1b_n1_") as td:
        out_n1 = Path(td) / "real_attempt"
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--run_stage1b_real", "--out_root", str(out_n1)],
            capture_output=True, text=True,
        )
        _require(proc.returncode != 0 and not out_n1.exists(), "N1_FAIL", f"Real mode did not reject nobody: rc={proc.returncode}")
        neg["N1_real_mode_rejects_nobody"] = {"pass": True, "returncode": proc.returncode, "out_dir_created": out_n1.exists()}

    # N2 & N3: SHA mismatch & symlink rejected via O_NOFOLLOW
    with tempfile.TemporaryDirectory(prefix="s1b_n23_") as td:
        f_real = Path(td) / "real.cif.gz"
        f_real.write_bytes(cif_1p)
        f_sym = Path(td) / "link.cif.gz"
        os.symlink(f_real, f_sym)
        n2_code = ""
        try:
            single_open_verified_bytes(f_real, expected_size=len(cif_1p), expected_sha256="0" * 64)
        except Stage1BError as e:
            n2_code = e.code
        n3_code = ""
        try:
            single_open_verified_bytes(f_sym, expected_size=len(cif_1p), expected_sha256=_sha256_bytes(cif_1p))
        except Stage1BError as e:
            n3_code = e.code
        _require(n2_code == "SHA256_MISMATCH" and n3_code == "OPEN_NOFOLLOW_FAILED", "N23_FAIL", f"n2={n2_code}, n3={n3_code}")
        neg["N2_sha_mismatch_rejected"] = {"pass": True, "error_code": n2_code}
        neg["N3_symlink_nofollow_rejected"] = {"pass": True, "error_code": n3_code}

    # N4: Duplicate atom conflict at identical altloc rank
    dup_cif = _make_synthetic_cif_gz(
        [("1", "AA", "polypeptide(L)"), ("2", "GG", "polyribonucleotide")],
        [
            ("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", ".", 0.0, 0.0, 0.0),
            ("ATOM", "1", "1", "A", "A", "1", "ALA", "CA", "C", "?", 1.0, 0.0, 0.0),
            ("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0),
        ],
        include_poly_scheme=False,
    )
    n4_code = ""
    try:
        parse_ba1_cif_from_bytes(dup_cif, "dup.cif.gz", [
            {"entity_type": "proteinChain", "count": 1, "length": 2, "sequence": "AA"},
            {"entity_type": "rnaSequence", "count": 1, "length": 2, "sequence": "GG"},
        ])
    except Stage1BError as e:
        n4_code = e.code
    _require(n4_code == "DUP_ATOM_CONFLICT", "N4_FAIL", f"Got {n4_code}")
    neg["N4_dup_atom_conflict_rejected"] = {"pass": True, "error_code": n4_code}

    # N5: Sequence mismatch
    mm_cif = _make_synthetic_cif_gz(
        [("1", "AA", "polypeptide(L)"), ("2", "GG", "polyribonucleotide")],
        [
            ("ATOM", "1", "1", "A", "A", "1", "GLY", "CA", "C", ".", 0.0, 0.0, 0.0),
            ("ATOM", "1", "2", "C", "C", "1", "G", "C1'", "C", ".", 4.0, 0.0, 0.0),
        ],
        include_poly_scheme=False,
    )
    n5_code = ""
    try:
        parse_ba1_cif_from_bytes(mm_cif, "mm.cif.gz", [
            {"entity_type": "proteinChain", "count": 1, "length": 2, "sequence": "AA"},
            {"entity_type": "rnaSequence", "count": 1, "length": 2, "sequence": "GG"},
        ])
    except Stage1BError as e:
        n5_code = e.code
    _require(n5_code == "SEQUENCE_MISMATCH", "N5_FAIL", f"Got {n5_code}")
    neg["N5_seq_mismatch_rejected"] = {"pass": True, "error_code": n5_code}

    # N6: Copy count mismatch
    n6_code = ""
    try:
        parse_ba1_cif_from_bytes(cif_1p, "copy_mm.cif.gz", [
            {"entity_type": "proteinChain", "count": 2, "length": 160, "sequence": "A" * 160},
            {"entity_type": "rnaSequence", "count": 1, "length": 160, "sequence": "G" * 160},
        ])
    except Stage1BError as e:
        n6_code = e.code
    _require(n6_code == "COPY_COUNT_MISMATCH", "N6_FAIL", f"Got {n6_code}")
    neg["N6_copy_count_mismatch_rejected"] = {"pass": True, "error_code": n6_code}

    # N7: Candidate exhaustion (< 5 distinct pairs)
    inp_ex, cif_ex = _build_well_separated_synthetic_complex(homodimer=False, n_contacts_a=4)
    n7_code = ""
    try:
        build_target_packets_and_audit("SYNTH_EX", parse_ba1_cif_from_bytes(cif_ex, "ex.cif.gz", inp_ex))
    except Stage1BError as e:
        n7_code = e.code
    _require(n7_code == "INELIGIBLE_CANDIDATE_EXHAUSTION", "N7_FAIL", f"Got {n7_code}")
    neg["N7_candidate_exhaustion_rejected"] = {"pass": True, "error_code": n7_code}

    # N8: Copy-B unresolved or <30 A excludes decoys -> INELIGIBLE_DECOY_EXHAUSTION
    # Dedicated compact homodimer (n_prot=25, n_rna=15): all contact pairs p=1..15 x r=1..15 within <25 A,
    # while p=16..25 sit at y=-500 on copy A (far!) yet are unresolved (u8) or y=20 <30 A (c8) on copy B!
    def _make_n8_cif(mode_b: str) -> Tuple[List[Dict[str, Any]], bytes]:
        sp8, sr8 = "A" * 25, "G" * 15
        in8 = [
            {"entity_type": "proteinChain", "count": 2, "length": 25, "sequence": sp8},
            {"entity_type": "rnaSequence", "count": 1, "length": 15, "sequence": sr8},
        ]
        r8 = []
        for r in range(1, 16):
            r8.append(("ATOM", "1", "2", "C", "C", str(r), "G", "C1'", "C", ".", 1.0 * r, 0.0, 0.0))
        for p in range(1, 26):
            if p <= 15:
                r8.append(("ATOM", "1", "1", "A", "A", str(p), "ALA", "CA", "C", ".", 1.0 * p, 4.0, 0.0))
                r8.append(("ATOM", "1", "1", "B", "B", str(p), "ALA", "CA", "C", ".", 1.0 * p, -4.0, 0.0))
            else:
                r8.append(("ATOM", "1", "1", "A", "A", str(p), "ALA", "CA", "C", ".", 1.0 * p, -500.0, 0.0))
                if mode_b == "close":
                    r8.append(("ATOM", "1", "1", "B", "B", str(p), "ALA", "CA", "C", ".", 8.0, 20.0, 0.0))
                # if mode_b == "unresolved": omit p=16..25 on copy B!
        return in8, _make_synthetic_cif_gz([("1", sp8, "polypeptide(L)"), ("2", sr8, "polyribonucleotide")], r8, include_poly_scheme=False)

    inp_u8, cif_u8 = _make_n8_cif("unresolved")
    inp_c8, cif_c8 = _make_n8_cif("close")
    n8_u, n8_c = "", ""
    try:
        build_target_packets_and_audit("SYNTH_U8", parse_ba1_cif_from_bytes(cif_u8, "u8.cif.gz", inp_u8))
    except Stage1BError as e:
        n8_u = e.code
    try:
        build_target_packets_and_audit("SYNTH_C8", parse_ba1_cif_from_bytes(cif_c8, "c8.cif.gz", inp_c8))
    except Stage1BError as e:
        n8_c = e.code
    _require(n8_u == "INELIGIBLE_DECOY_EXHAUSTION" and n8_c == "INELIGIBLE_DECOY_EXHAUSTION", "N8_FAIL", f"u={n8_u}, c={n8_c}")
    neg["N8_all_copies_decoy_guard"] = {"pass": True, "unresolved_copyB_code": n8_u, "close_copyB_code": n8_c}

    # N9: Eligibility one-vote failure (pm2 < 15 / pm4 < 10 / empty mask == 0) -> ONLY RUN_FAILED.json, ZERO blind dir!
    n9_cases = {}
    for cname, nc_a in (("empty_mask_pm4_zero", 12), ("fail_pm2_lt15_and_pm4_lt10", 35), ("fail_pm4_lt10_only", 60)):
        inp_f, cif_f = _build_well_separated_synthetic_complex(homodimer=False, n_contacts_a=nc_a)
        res_f = build_target_packets_and_audit("SYNTH_FAIL", parse_ba1_cif_from_bytes(cif_f, f"{cname}.cif.gz", inp_f))
        if cname == "fail_pm4_lt10_only":
            # Verify specifically pm2 >= 15 YET pm4 < 10 still triggers one-vote failure!
            p01_d = res_f["packets"]["pkt_01"]["pooled_denominators"]
            _require(p01_d["kept_pm2"] >= MIN_KEPT_PM2 and p01_d["kept_pm4"] < MIN_KEPT_PM4, "N9_PM4_ONLY_SETUP", f"Got {p01_d}")
        _require(not res_f["target_eligible"], "N9_SETUP_FAIL", f"{cname} unexpectedly eligible: {res_f['packets']['pkt_01']['pooled_denominators']}")
        with tempfile.TemporaryDirectory(prefix=f"s1b_n9_{cname}_") as td:
            td_p = Path(td)
            # Combine one PASS target + one FAIL target -> one-vote failure MUST abort ALL blind publishing!
            out_fail = publish_stage1b_bundle(td_p, {"SYNTH_PASS": res_1p, "SYNTH_FAIL": res_f}, {"mode": "synthetic"}, is_real_mode=False)
            entries = sorted(p.name for p in td_p.iterdir())
            _require(not out_fail["STAGE1B_ELIGIBILITY_PASS"] and not out_fail["blind_deliverables_published"], "N9_PUB_FAIL", "Fail target published!")
            _require(entries == ["RUN_FAILED.json"], "N9_PARTIAL_LEAK", f"Unexpected entries: {entries}")
            _require(stat.S_IMODE((td_p / "RUN_FAILED.json").stat().st_mode) == 0o444, "N9_MODE", "RUN_FAILED not 0444")
            os.chmod(td_p / "RUN_FAILED.json", 0o600)
            n9_cases[cname] = {
                "pkt01_kept_pm2": res_f["packets"]["pkt_01"]["pooled_denominators"]["kept_pm2"],
                "pkt01_kept_pm4": res_f["packets"]["pkt_01"]["pooled_denominators"]["kept_pm4"],
                "only_run_failed_written": True,
                "zero_blind_deliverables": True,
            }
    _require(n9_cases["empty_mask_pm4_zero"]["pkt01_kept_pm4"] == 0, "N9_EMPTY_MASK_FAIL", f"Got {n9_cases['empty_mask_pm4_zero']}")
    neg["N9_one_vote_eligibility_failure_zero_partial_publish"] = {"pass": True, "cases": n9_cases}

    # N10: Blind schema guard & leakage guard block publish if forbidden field or token enters blind JSON
    with tempfile.TemporaryDirectory(prefix="s1b_n10_") as td:
        td_p = Path(td)
        out_schema = publish_stage1b_bundle(
            td_p, {"SYNTH_1P": res_1p}, {"mode": "synthetic"}, is_real_mode=False,
            injected_blind_corruptor=lambda d: d.update({"extra_field": "bad"}),
        )
        entries_s = sorted(p.name for p in td_p.iterdir())
        _require(out_schema["failure_code"] == "BLIND_SCHEMA_VIOLATION" and entries_s == ["RUN_FAILED.json"], "N10_SCHEMA_FAIL", f"out={out_schema}")
        os.chmod(td_p / "RUN_FAILED.json", 0o600)

    with tempfile.TemporaryDirectory(prefix="s1b_n10b_") as td:
        td_p = Path(td)
        out_leak = publish_stage1b_bundle(
            td_p, {"SYNTH_1P": res_1p}, {"mode": "synthetic"}, is_real_mode=False,
            injected_blind_corruptor=lambda d: d["targets"]["SYNTH_1P"][0].update({"opaque_packet_id": "SYNTH_Clean_01"}),
        )
        entries_l = sorted(p.name for p in td_p.iterdir())
        _require(out_leak["failure_code"] == "BLIND_LEAKAGE_DETECTED" and entries_l == ["RUN_FAILED.json"], "N10_LEAK_FAIL", f"out={out_leak}")
        os.chmod(td_p / "RUN_FAILED.json", 0o600)
        neg["N10_blind_schema_and_leakage_guards"] = {
            "pass": True,
            "schema_guard_code": out_schema["failure_code"],
            "leakage_guard_code": out_leak["failure_code"],
            "only_run_failed_written": True,
        }

    # N11: Carryover Stage-1A Codex #1 §174.2 strict 1D torch.long guard rejecting bool [False, True], float, 2D, dup, overlap, incomplete
    n11_rejections: Dict[str, str] = {}
    valid_g = validate_1d_long_index_groups([torch.tensor([0, 1], dtype=torch.long), torch.tensor([2], dtype=torch.long)], n_atoms=3)
    _require(len(valid_g) == 2, "N11_VALID_FAIL", "Valid long groups failed")
    bad_cases = {
        "bool_False_True": ([torch.tensor([False, True], dtype=torch.bool)], 2),
        "float32_indices": ([torch.tensor([0.0, 1.0], dtype=torch.float32)], 2),
        "int32_not_long": ([torch.tensor([0, 1], dtype=torch.int32)], 2),
        "2d_tensor": ([torch.tensor([[0, 1]], dtype=torch.long)], 2),
        "dup_in_group": ([torch.tensor([0, 0], dtype=torch.long)], 2),
        "overlapping_groups": ([torch.tensor([0, 1], dtype=torch.long), torch.tensor([1], dtype=torch.long)], 2),
        "incomplete_coverage": ([torch.tensor([0], dtype=torch.long)], 2),
        "oob_index": ([torch.tensor([0, 2], dtype=torch.long)], 2),
    }
    for bname, (grps, nat) in bad_cases.items():
        code = ""
        try:
            validate_1d_long_index_groups(grps, n_atoms=nat)
        except Stage1BError as e:
            code = e.code
        _require(code != "", "N11_FAIL", f"Bad case {bname} was NOT rejected!")
        n11_rejections[bname] = code
    neg["N11_1d_long_bool_index_guard_codex1_s174"] = {"pass": True, "rejections": n11_rejections}

    results["negative_and_one_vote_failure_tests"] = neg

    return {
        "schema": "phase5_card4_stage1b_synth_audit_v1",
        "STAGE1B_SYNTH_V1_PASS": True,
        "governing_documents": gov_verified,
        "execution_context": {
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": _sha256_bytes(Path(__file__).resolve().read_bytes()),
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
            "external_wallclock_note": "External whole-process wallclock is recorded separately in stage1b_synth_v1_external_timing.json.",
        },
        "authorized_real_input_whitelist_metadata_only": {
            "blind_manifest": {"path": str(BLIND_MANIFEST_PATH), "size_bytes": BLIND_MANIFEST_SIZE, "sha256": BLIND_MANIFEST_SHA256},
            "refs": {k: {"path": str(v["cif_path"]), "size_bytes": v["size_bytes"], "sha256": v["sha256"]} for k, v in AUTHORIZED_REAL_REFS.items()},
        },
        "tests": results,
    }


# ---------------------------------------------------------------------------
# Authorized Single-Shot Root Real Execution Entry Point (NOT CALLED IN 1B SYNTH!)
# ---------------------------------------------------------------------------

def run_stage1b_real(out_root: Path) -> Dict[str, Any]:
    """Authorized single-shot root execution reading ONLY 9ZIF & 9N9C BA1 refs."""
    _require(os.getuid() == 0 and os.getgid() == 0, "REAL_MODE_REQUIRES_ROOT", f"Must run as 0:0, got {os.getuid()}:{os.getgid()}")

    # Verify governing docs
    for fname, exp_sha in GOVERNING_SHAS.items():
        actual = _sha256_bytes((C4_DIR / fname).read_bytes())
        _require(actual == exp_sha, "GOVERNING_SHA_MISMATCH", f"{fname}: {actual} != {exp_sha}")

    # Verify refs_asm1 dir stays 0700 root:root BEFORE reading
    st_dir_before = os.stat(REFS_ASM1_DIR)
    _require(stat.S_IMODE(st_dir_before.st_mode) == 0o700 and st_dir_before.st_uid == 0 and st_dir_before.st_gid == 0,
             "REFS_DIR_PERM_VIOLATION", f"refs_asm1 mode/owner altered: {oct(stat.S_IMODE(st_dir_before.st_mode))} {st_dir_before.st_uid}:{st_dir_before.st_gid}")

    sealed_dir = out_root / "stage1b_sealed_audit_v1"
    blind_dir = out_root / "stage1b_blind_packets_v1"
    failed_json = out_root / "RUN_FAILED.json"
    _require(not sealed_dir.exists() and not blind_dir.exists() and not failed_json.exists(), "OUT_EXISTS", f"Output already exists under {out_root}")

    try:
        # 1. Verify blind_inputs_manifest_v2.json
        man_bytes, man_meta = single_open_verified_bytes(
            BLIND_MANIFEST_PATH, expected_size=BLIND_MANIFEST_SIZE, expected_sha256=BLIND_MANIFEST_SHA256,
            require_nlink_one=True, require_root_owner=True,
        )
        manifest = json.loads(man_bytes.decode("utf-8"))

        source_meta: Dict[str, Any] = {"blind_manifest": man_meta, "refs": {}}
        target_results: Dict[str, Dict[str, Any]] = {}

        for tid in ("9ZIF", "9N9C"):
            spec = AUTHORIZED_REAL_REFS[tid]
            t_rec = manifest["targets"][tid]
            seqs = t_rec["sequences"]
            exp_ents = spec["expected_entities"]
            _require(len(seqs) == len(exp_ents), "MANIFEST_ENTITY_MISMATCH", f"{tid}: entity count mismatch")
            for s_got, s_exp in zip(seqs, exp_ents):
                _require(
                    s_got["entity_type"] == s_exp["entity_type"]
                    and int(s_got["count"]) == int(s_exp["count"])
                    and len(s_got["sequence"]) == int(s_exp["length"])
                    and _sha256_bytes(s_got["sequence"].encode("utf-8")) == s_exp["seq_sha256"],
                    "MANIFEST_SEQ_BINDING_MISMATCH",
                    f"{tid}: sequence binding mismatch",
                )

            cif_bytes, cif_meta = single_open_verified_bytes(
                spec["cif_path"], expected_size=spec["size_bytes"], expected_sha256=spec["sha256"],
                require_nlink_one=True, require_root_owner=True,
            )
            source_meta["refs"][tid] = cif_meta
            parsed = parse_ba1_cif_from_bytes(cif_bytes, spec["cif_path"].name, seqs)
            target_results[tid] = build_target_packets_and_audit(tid, parsed)

        # Verify refs_asm1 dir STILL 0700 root:root AFTER reading
        st_dir_after = os.stat(REFS_ASM1_DIR)
        _require(stat.S_IMODE(st_dir_after.st_mode) == 0o700 and st_dir_after.st_uid == 0 and st_dir_after.st_gid == 0,
                 "REFS_DIR_PERM_CHANGED", "refs_asm1 permissions changed during read")

        pub = publish_stage1b_bundle(out_root, target_results, source_meta, is_real_mode=True)
    except Stage1BError as exc:
        out_root.mkdir(parents=True, exist_ok=True)
        pub = {
            "schema": "phase5_card4_stage1b_run_failed_v1",
            "STAGE1B_ELIGIBILITY_PASS": False,
            "failure_code": exc.code,
            "failure_message": exc.message,
            "blind_deliverables_published": False,
            "script_sha256": _sha256_bytes(Path(__file__).resolve().read_bytes()),
            "details": exc.details,
        }
        raw = (json.dumps(pub, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        failed_json.write_bytes(raw)
        os.chmod(failed_json, 0o444)

    # Zero-leakage sanitized stdout summary ONLY
    summary_line = (
        f"STAGE1B_REAL_DONE pass={pub.get('STAGE1B_ELIGIBILITY_PASS')} "
        f"blind_published={pub.get('blind_deliverables_published')} "
        f"blind_sha={pub.get('blind_packets_sha256', 'NONE')}"
    )
    scan_blind_text_for_leakage(summary_line, "stdout_summary")
    print(summary_line)
    return pub


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5 Card #4 Sub-Stage 1B Packet Constructor & Eligibility Auditor")
    ap.add_argument("--synthetic_self_test", action="store_true", help="Run zero-data nobody synthetic & negative test suite")
    ap.add_argument("--out_json", type=str, default="", help="Output deterministic JSON path for --synthetic_self_test")
    ap.add_argument("--run_stage1b_real", action="store_true", help="Authorized single-shot root run on 9ZIF & 9N9C")
    ap.add_argument("--out_root", type=str, default="", help="Output root directory for --run_stage1b_real")
    args = ap.parse_args()

    _require(bool(args.synthetic_self_test) ^ bool(args.run_stage1b_real), "BAD_ARGS", "Specify exactly one of --synthetic_self_test or --run_stage1b_real")

    if args.synthetic_self_test:
        _require(bool(args.out_json), "BAD_ARGS", "--out_json required for --synthetic_self_test")
        rep = run_synthetic_self_test()
        payload = json.dumps(rep, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8")
        print(f"STAGE1B_SYNTH_V1_PASS=TRUE uid={os.getuid()} out_sha={_sha256_bytes(payload.encode('utf-8'))}")
    else:
        _require(bool(args.out_root), "BAD_ARGS", "--out_root required for --run_stage1b_real")
        res = run_stage1b_real(Path(args.out_root))
        if not res.get("STAGE1B_ELIGIBILITY_PASS"):
            raise SystemExit(2)


if __name__ == "__main__":
    main()
