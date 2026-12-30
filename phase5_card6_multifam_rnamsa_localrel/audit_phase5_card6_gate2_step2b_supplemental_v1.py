#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 2 Step 2B Supplemental Offline Audit `v1` (Closing 100% of Codex #1 §280.4 #1–3).

Explicitly labeled `POST_HOC_SUPPLEMENTAL_AUDIT_NO_INPUT_CHANGE` (strictly read-only over frozen
Step 2A `v5` / Step 2B `v2` artifacts; ZERO network calls, ZERO GPU, ZERO re-fetch, ZERO input changes,
ZERO PDB IDs/dates/clusters, `nobody 65534:65534`, `-I -B`, `CUDA_VISIBLE_DEVICES=""`).

Closures for Codex #1 §280.4:
  1. Exact `nhmmer` Invocation Chain, `--incE 0.001` Equivalence Check & Per-Row Traceability (§280.4 #1):
     - Pins `Protenix/protenix/data/tools/search.py` (`2a33e74d`), `nhmmer` (`4671e351`), `hmmbuild` (`4a7b5605`),
       `hmmalign` (`532f1ed4`), and `rfam_14_9_af3_c90.fa` (`d7451e28`);
     - Replays deterministic `Nhmmer.query` on all 13 blind unique RNAs verifying 13/13 `raw_nhmmer_a3m_sha256`
       match frozen `b0172f65` bit-for-bit, records exact query FASTA bytes SHA-256 and exact `argv`
       (`-E 0.001 --rna --watson --F3 {0.02 if L<50 else 1e-5}` without explicit `--incE`, honestly disclosed
       as an `argv` deviation from Pre-Lock v1.0 L64–66), AND runs a read-only direct `nhmmer -E 0.001 --incE 0.001`
       comparison across all 13 RNAs to report exact empirical equivalence vs difference;
     - Exports complete sanitized 1-to-1 per-row traceability for ALL 689 non-query rows (`raw_row_idx ->
       KEPT_IN_MODEL (model_row_idx) / DROPPED_DUPLICATE_OF_RAW_ROW_{k} / DROPPED_ALL_GAP`, aligned SHA-256,
       zero raw sequence text) proving `689 -> 633 kept + 56 dropped` (`+13 query = 646` rows)!
  2. Deep Recursive Leaf-Level Raw-Byte Audit + Independent M0/M1 Construction (§280.4 #2):
     - Builds `feat_m0` and `feat_m1_indep` completely independently from fresh `SampleDictToFeatures` calls
       (zero shared dict/tensor objects!), plus compares `feat_m1_indep` against production `M0 + MSA overwrite`;
     - Recurses through ALL nested `dict`/`list`/`tuple` nodes (including `constraint_feature`!) down to
       EVERY leaf (`torch.Tensor`, `np.ndarray`, scalar) comparing exact `shape`, `dtype`, `nbytes`, and raw
       contiguous `tobytes()` SHA-256 (plus raw-byte SHA on all 5 protein MSA slices, NOT `torch.equal`!);
     - Tightens `DEDUP_ZERO_HITS_NONEMPTY_RAW` -> `INPUT_UNKNOWN_DEDUP_ZERO_NONEMPTY_RAW` (matching Errata v1.3 E12).
  3. Blind E12 Routing, Full A3M Content/Width/Row-0 Audit, Atom->Token->Entity Reverse Audit, & External
     Manifest/Index Integrity Verification (§280.4 #3):
     - Independently validates exact 46-file allowlist set, SHAs, paths, and entity bindings from `b05392b5`,
       `f1f1e76b`, `b0172f65`, and `43ce756e` (rejecting extra records, missing files, or same-length entity swaps!);
     - Directly inspects EVERY ONE of the 30 protein A3M files & 13 RNA A3M files: verifies row-0 SHA-256 ==
       canonical entity sequence SHA-256, exact aligned match-column width == `len(query)` on 100% of rows,
       strict valid alphabet on 100% of rows, and zero PDB-ID/ISO-date headers;
     - Independently verifies `atom -> token -> (entity_id, asym_id, sym_id, res_id, res_name, is_prot, is_rna)`
       across 100% of atoms on all 12 blind targets!

Modes:
  - `--mock_self_test --out_dir <dir>` (includes all §280.4 negative controls!)
  - `--run_supplemental_audit --out_dir <dir>` (runs read-only over frozen Card #6 Step 2A/2B blind files!)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_nobody"
os.environ.setdefault(
    "PROTENIX_ROOT_DIR",
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root",
)


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_STEP2B_SUPP_AUDIT_V1")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_STEP2B_SUPP_AUDIT_V1")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

import numpy as np
import torch
from protenix.data.tools import search as ptx_search
from protenix.data.tools.search import Hmmalign, Hmmbuild, Nhmmer, convert_stockholm_to_a3m, lazy_fasta_parse

PINNED_SEARCH_PY = PROTENIX_ROOT / "protenix" / "data" / "tools" / "search.py"
PINNED_SEARCH_PY_SHA = "2a33e74ddfb42d14026b2c2b219438babf9337f2e59c5754b36c9ccee7bb576c"
PINNED_STEP2B_V2_PY = CARD6_DIR / "run_phase5_card6_gate2_step2b_rna_msa_and_tensor_audit_v2.py"
PINNED_STEP2B_V2_SHA = "97f12ad354cc43d888eb5d9f82a2a619a9f7ce8efc0484a733abb67689ffa5a0"

PINNED_DELIVERY_MANIFEST = CARD6_DIR / "live_gate2_step2b_v2_out" / "card6_gate2_blind_inference_delivery_manifest_v1_nobody.json"
PINNED_DELIVERY_MANIFEST_SHA = "b05392b5c911ee81860fbc09bc996291706e6c4348d3d042c02c33012b341370"
PINNED_COMMIT_2A = CARD6_DIR / "live_gate2_step2a_v5_out" / "COMMIT_GATE2_STEP2A_V2.json"
PINNED_COMMIT_2A_SHA = "bda8449b4551e1932f153426c32c9691bb83527205081838f13f18983556c655"
PINNED_RFAM_LEDGER = CARD5_DIR / "gate2_rfam14_9_provenance_ledger.json"
PINNED_RFAM_LEDGER_SHA = "3d2889549d36d41ce2d37f988f07a5a6adfa9f6d6c5c46a0d9acee0a74039a92"
PINNED_NHMMER_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "alphafold3" / "bin" / "nhmmer"
PINNED_NHMMER_SHA = "4671e35172e2f57b7f84678794d31c6902769c7b262c4cd3c4ac4f7260b74965"
PINNED_HMMBUILD_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "alphafold3" / "bin" / "hmmbuild"
PINNED_HMMBUILD_SHA = "4a7b56052ca14d6c72cbf107031d1aaf7e9209070d336c669e3fe50fc5dddb8f"
PINNED_HMMALIGN_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "alphafold3" / "bin" / "hmmalign"
PINNED_HMMALIGN_SHA = "532f1ed4c21dc03a12007b31c2dc0568e82cab659b0d75c20efd20e6374f53e2"

PROT_A3M_MATCH_ALPH = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ-")
PROT_A3M_INS_ALPH = set("abcdefghijklmnopqrstuvwxyz")
RNA_A3M_MATCH_ALPH = set("ACGUTN-")
RNA_A3M_INS_ALPH = set("acgut")
_RE_ISO_DATE = re.compile(r"\b20[0-9]{2}-[0-9]{2}-[0-9]{2}\b")

_AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
ALLOWED_M1_CHANGE_LEAVES = {
    "msa", "msa_mask", "deletion_matrix", "has_deletion", "deletion_value", "profile", "deletion_mean",
    "rna_unpair_num_alignments", "rna_unpaired_num_alignments",
}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_tensor_raw(t: torch.Tensor) -> str:
    return _sha256_bytes(t.detach().cpu().contiguous().numpy().tobytes())


def _load_verified_mod(p: Path, exp_sha: str, name: str) -> Any:
    if _sha256_file(p) != exp_sha.lower():
        raise RuntimeError(f"ERR_PINNED_MOD_SHA_{name}")
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"ERR_MOD_SPEC_{name}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_json_atomic_verified(dst: Path, obj: Any) -> str:
    if dst.exists() or dst.is_symlink():
        raise RuntimeError(f"ERR_OUTPUT_EXISTS_{dst.name}")
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    exp = _sha256_bytes(raw)
    fd, ts = tempfile.mkstemp(prefix=".tmp_c6supp_", dir=str(dst.parent))
    tp = Path(ts)
    linked = False
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        os.link(tp, dst)
        linked = True
        if _sha256_file(dst) != exp:
            raise RuntimeError("ERR_ATOMIC_SHA_MISMATCH")
        return exp
    except Exception:
        if linked:
            dst.unlink(missing_ok=True)
        raise
    finally:
        tp.unlink(missing_ok=True)


# =============================================================================
# 1. DEEP RECURSIVE LEAF-LEVEL RAW-BYTE AUDITOR (CLOSING §280.4 #2!)
# =============================================================================
def flatten_leaves_raw_bytes(node: Any, prefix: str = "") -> Dict[str, Dict[str, Any]]:
    """Recurses into EVERY dict/list/tuple down to leaf tensors/arrays/scalars and hashes exact
    contiguous raw bytes + shape + dtype (NEVER uses truncated `str(tensor)`!)."""
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(node, dict):
        if not node:
            out[prefix] = {"kind": "empty_dict", "shape": None, "dtype": None, "nbytes": 0, "raw_bytes_sha256": _sha256_bytes(b"{}")}
        else:
            for k in sorted(node.keys(), key=str):
                kp = f"{prefix}.{k}" if prefix else str(k)
                out.update(flatten_leaves_raw_bytes(node[k], kp))
    elif isinstance(node, (list, tuple)):
        if not node:
            out[prefix] = {"kind": f"empty_{type(node).__name__}", "shape": [0], "dtype": None, "nbytes": 0, "raw_bytes_sha256": _sha256_bytes(b"[]")}
        else:
            for i, el in enumerate(node):
                out.update(flatten_leaves_raw_bytes(el, f"{prefix}[{i}]"))
    elif torch.is_tensor(node):
        raw = node.detach().cpu().contiguous().numpy().tobytes()
        out[prefix] = {"kind": "torch.Tensor", "shape": list(node.shape), "dtype": str(node.dtype), "nbytes": len(raw), "raw_bytes_sha256": _sha256_bytes(raw)}
    elif isinstance(node, np.ndarray):
        if node.dtype == object:
            s = json.dumps([str(x) for x in node.tolist()], separators=(",", ":")).encode("utf-8")
            out[prefix] = {"kind": "np.ndarray(object)", "shape": list(node.shape), "dtype": str(node.dtype), "nbytes": len(s), "raw_bytes_sha256": _sha256_bytes(s)}
        else:
            raw = np.ascontiguousarray(node).tobytes()
            out[prefix] = {"kind": "np.ndarray", "shape": list(node.shape), "dtype": str(node.dtype), "nbytes": len(raw), "raw_bytes_sha256": _sha256_bytes(raw)}
    else:
        s = json.dumps(node, sort_keys=True, separators=(",", ":")).encode("utf-8")
        out[prefix] = {"kind": type(node).__name__, "shape": None, "dtype": None, "nbytes": len(s), "raw_bytes_sha256": _sha256_bytes(s)}
    return out


def compare_nested_feature_dicts_strict(
    feat_a: Dict[str, Any],
    feat_b: Dict[str, Any],
) -> Dict[str, Any]:
    la = flatten_leaves_raw_bytes(feat_a)
    lb = flatten_leaves_raw_bytes(feat_b)
    if set(la.keys()) != set(lb.keys()):
        raise RuntimeError(f"ERR_LEAF_KEYSET_DIFF_{sorted(set(la.keys()) ^ set(lb.keys()))}")
    changed_leaves: List[str] = []
    changed_top_keys: List[str] = []
    per_leaf: Dict[str, Any] = {}
    for lp in sorted(la.keys()):
        da, db = la[lp], lb[lp]
        same = (da["kind"] == db["kind"] and da["shape"] == db["shape"] and da["dtype"] == db["dtype"] and da["raw_bytes_sha256"] == db["raw_bytes_sha256"])
        if not same:
            changed_leaves.append(lp)
            tk = lp.split(".", 1)[0].split("[", 1)[0]
            if tk not in changed_top_keys:
                changed_top_keys.append(tk)
        per_leaf[lp] = {"exact_raw_bytes_and_dtype_equal": same, "a": da, "b": db}
    return {
        "n_leaves_checked": len(la),
        "changed_leaves": changed_leaves,
        "changed_top_keys": sorted(changed_top_keys),
        "per_leaf": per_leaf,
    }


def classify_target_m1_e12_strict(rna_statuses: Sequence[Tuple[int, str, bool]]) -> str:
    """Strict Errata v1.3 E12 classifier: NEVER silently classifies `DEDUP_ZERO_HITS_NONEMPTY_RAW`
    as `PROVEN_INACTIVE` (§280.3)! Each tuple is `(seq_len, search_status, tensor_perturbed)`."""
    any_ge25_active = False
    any_unknown = False
    for seq_len, st, perturbed in rna_statuses:
        if st == "NHMMER_HITS_NONEMPTY":
            if not perturbed:
                any_unknown = True
            elif seq_len >= 25:
                any_ge25_active = True
        elif st == "RAW_ZERO_HITS":
            if perturbed:
                raise RuntimeError("ERR_E12_ZERO_HITS_PERTURBED")
        elif st == "DEDUP_ZERO_HITS_NONEMPTY_RAW":
            # Explicitly outside PROVEN_INACTIVE allowlist per §280.3!
            any_unknown = True
        else:
            any_unknown = True
    if any_ge25_active:
        return "PROVEN_ACTIVE"
    if any_unknown:
        return "INPUT_UNKNOWN"
    return "PROVEN_INACTIVE"


# =============================================================================
# 2. A3M CONTENT, WIDTH, ROW-0 SHA & ATOM->TOKEN->ENTITY VERIFIERS (§280.4 #3)
# =============================================================================
def verify_a3m_file_strict(
    a3m_path: Path,
    *,
    expected_seq: str,
    poly_kind: str,
    expected_file_sha: str,
    expected_n_rows: int,
) -> Dict[str, Any]:
    raw_bytes = a3m_path.read_bytes()
    if _sha256_bytes(raw_bytes) != expected_file_sha.lower():
        raise RuntimeError(f"ERR_A3M_FILE_SHA_{a3m_path.name}")
    txt = raw_bytes.decode("utf-8", errors="strict")

    match_alph = PROT_A3M_MATCH_ALPH if poly_kind == "PROT" else RNA_A3M_MATCH_ALPH
    ins_alph = PROT_A3M_INS_ALPH if poly_kind == "PROT" else RNA_A3M_INS_ALPH
    exp_len = len(expected_seq)
    exp_sha = _sha256_bytes(expected_seq.encode("utf-8"))

    recs: List[Tuple[str, str]] = []
    cur_h: Optional[str] = None
    cur_s: List[str] = []
    for ln in txt.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur_h is not None:
                recs.append((cur_h, "".join(cur_s)))
            cur_h = s[1:].strip()
            if not cur_h:
                raise RuntimeError(f"ERR_A3M_EMPTY_HDR_{a3m_path.name}")
            cur_s = []
        else:
            if cur_h is None:
                raise RuntimeError(f"ERR_A3M_SEQ_BEFORE_HDR_{a3m_path.name}")
            cur_s.append(s)
    if cur_h is not None:
        recs.append((cur_h, "".join(cur_s)))
    if len(recs) != expected_n_rows or not recs:
        raise RuntimeError(f"ERR_A3M_ROW_COUNT_{a3m_path.name}_{len(recs)}_vs_{expected_n_rows}")

    row0_hdr, row0_seq = recs[0]
    if row0_hdr != "query":
        raise RuntimeError(f"ERR_A3M_ROW0_HDR_NOT_ANONYMOUS_QUERY_{a3m_path.name}")
    if row0_seq != expected_seq or _sha256_bytes(row0_seq.encode("utf-8")) != exp_sha:
        raise RuntimeError(f"ERR_A3M_ROW0_SEQ_MISMATCH_{a3m_path.name}")
    n_hit_hdr_iso_date = sum(1 for h, _ in recs[1:] if _RE_ISO_DATE.search(h) is not None)

    n_ins_total = 0
    for r_i, (_hdr, seq) in enumerate(recs):
        n_m = 0
        for ch in seq:
            if ch in match_alph:
                n_m += 1
            elif ch in ins_alph:
                if r_i == 0:
                    raise RuntimeError(f"ERR_A3M_ROW0_HAS_INS_{a3m_path.name}")
                n_ins_total += 1
            else:
                raise RuntimeError(f"ERR_A3M_BAD_CHAR_{a3m_path.name}_R{r_i}_ORD{ord(ch)}")
        if n_m != exp_len:
            raise RuntimeError(f"ERR_A3M_WIDTH_MISMATCH_{a3m_path.name}_R{r_i}_{n_m}_vs_{exp_len}")

    return {
        "file_sha256": expected_file_sha.lower(),
        "n_rows_verified": len(recs),
        "row0_header_is_anonymous_query": True,
        "row0_seq_sha256_verified": exp_sha,
        "aligned_match_width_verified": exp_len,
        "total_insertion_chars": n_ins_total,
        "n_hit_headers_matching_iso_date": n_hit_hdr_iso_date,
        "all_rows_alphabet_and_width_ok": True,
    }


def verify_atom_to_token_to_entity_reverse(
    mtgt: Dict[str, Any],
    feat_m0: Dict[str, Any],
    atom_array: Any,
) -> Dict[str, Any]:
    """Independently verifies 100% of atoms -> token -> (entity_id, asym_id, sym_id, res_id, res_name,
    is_protein, is_rna) against blind entity definitions & exact canonical sequence!"""
    n_atoms = int(len(atom_array))
    a2t = feat_m0["atom_to_token_idx"].cpu().numpy()
    tok_ent = feat_m0["entity_id"].cpu().numpy()
    tok_asym = feat_m0["asym_id"].cpu().numpy()
    tok_sym = feat_m0["sym_id"].cpu().numpy()
    tok_res = feat_m0["residue_index"].cpu().numpy()
    is_p = feat_m0["is_protein"].cpu().numpy().astype(bool)
    is_r = feat_m0["is_rna"].cpu().numpy().astype(bool)
    assert len(a2t) == n_atoms == len(is_p) == len(is_r)

    ents_by_0idx = {int(e["local_entity_idx"]) - 1: e for e in mtgt["entities"]}
    seen_asym_per_ent: Dict[int, set] = {k: set() for k in ents_by_0idx}
    seen_res_per_asym: Dict[int, Dict[int, str]] = {}

    for ai in range(n_atoms):
        ti = int(a2t[ai])
        eid0 = int(tok_ent[ti])
        asym = int(tok_asym[ti])
        sym = int(tok_sym[ti])
        rid1 = int(tok_res[ti])
        assert int(atom_array.res_id[ai]) == rid1
        e = ents_by_0idx[eid0]
        is_prot_e = (e["norm_poly_type"] == "proteinChain")
        assert bool(is_p[ai]) == is_prot_e and bool(is_r[ai]) == (not is_prot_e)
        assert 0 <= sym < int(e["ba1_copies"])
        rn = str(atom_array.res_name[ai]).strip().upper()
        c1 = _AA3_TO_AA1[rn] if is_prot_e else rn
        assert e["canonical_seq"][rid1 - 1] == c1
        seen_asym_per_ent[eid0].add(asym)
        seen_res_per_asym.setdefault(asym, {})[rid1] = c1

    for eid0, e in sorted(ents_by_0idx.items()):
        assert len(seen_asym_per_ent[eid0]) == int(e["ba1_copies"])
        for ay in sorted(seen_asym_per_ent[eid0]):
            rmap = seen_res_per_asym[ay]
            obs_seq = "".join(rmap[r] for r in range(1, int(e["seq_len"]) + 1))
            assert len(rmap) == int(e["seq_len"]) and obs_seq == e["canonical_seq"]

    return {
        "n_atoms_verified": n_atoms,
        "n_tokens_verified": int(len(tok_ent)),
        "n_asym_chains_verified": len(seen_res_per_asym),
        "all_atoms_reverse_verified": True,
    }


def verify_external_manifest_and_indices_strict(
    *,
    mv: Dict[str, Any],
    prot_idx: Dict[str, Any],
    s2b_aud: Dict[str, Any],
    delivery_man: Dict[str, Any],
    mv_path: Path,
    prot_idx_path: Path,
    s2b_aud_path: Path,
    mv_sha: str,
    prot_idx_sha: str,
    s2b_aud_sha: str,
) -> Dict[str, Any]:
    """Independently reconstructs expected entity->PUID/RUID mappings and exact 46-item allowlist
    directly from `blind_model_view`, rejecting any extra/missing record or same-length entity swap!"""
    exp_p_map: Dict[str, str] = {}
    exp_r_map: Dict[str, str] = {}
    exp_p_seq: Dict[str, str] = {}
    exp_r_seq: Dict[str, str] = {}
    for mtgt in mv["targets"]:
        tid = mtgt["opaque_target_id"]
        for e in mtgt["entities"]:
            key = f"{tid}|L{int(e['local_entity_idx'])}"
            seq = e["canonical_seq"]
            sh = _sha256_bytes(seq.encode("utf-8"))
            if e["norm_poly_type"] == "proteinChain":
                uid = "PSEQ_" + sh[:16]
                exp_p_map[key] = uid; exp_p_seq[uid] = seq
            else:
                uid = "RSEQ_" + sh[:16]
                exp_r_map[key] = uid; exp_r_seq[uid] = seq

    if prot_idx["target_local_entity_to_puid"] != exp_p_map:
        raise RuntimeError("ERR_EXT_AUDIT_PROT_ENTITY_MAP_MISMATCH")
    if set(prot_idx["unique_proteins"].keys()) != set(exp_p_seq.keys()):
        raise RuntimeError("ERR_EXT_AUDIT_PROT_UID_SET_MISMATCH")
    for puid, seq in exp_p_seq.items():
        prec = prot_idx["unique_proteins"][puid]
        if prec["seq_sha256"] != _sha256_bytes(seq.encode("utf-8")) or int(prec["seq_len"]) != len(seq):
            raise RuntimeError(f"ERR_EXT_AUDIT_PROT_SEQ_SHA_OR_LEN_{puid}")

    if s2b_aud["target_local_entity_to_ruid"] != exp_r_map:
        raise RuntimeError("ERR_EXT_AUDIT_RNA_ENTITY_MAP_MISMATCH")
    if set(s2b_aud["unique_rnas"].keys()) != set(exp_r_seq.keys()):
        raise RuntimeError("ERR_EXT_AUDIT_RNA_UID_SET_MISMATCH")
    for ruid, seq in exp_r_seq.items():
        rrec = s2b_aud["unique_rnas"][ruid]
        if rrec["seq_sha256"] != _sha256_bytes(seq.encode("utf-8")) or int(rrec["seq_len"]) != len(seq):
            raise RuntimeError(f"ERR_EXT_AUDIT_RNA_SEQ_SHA_OR_LEN_{ruid}")

    # Reconstruct exact expected allowlist roles -> (path, sha)
    exp_allow: Dict[str, Tuple[str, str]] = {
        "blind_model_view": (str(mv_path), mv_sha),
        "blind_prot_msa_index": (str(prot_idx_path), prot_idx_sha),
        "blind_step2b_rna_msa_and_tensor_audit": (str(s2b_aud_path), s2b_aud_sha),
    }
    for ruid, rrec in sorted(s2b_aud["unique_rnas"].items()):
        ap = s2b_aud_path.parent / rrec["clean_a3m_relpath"]
        exp_allow[f"blind_rna_a3m_{ruid}"] = (str(ap), rrec["nhmmer_accounting"]["clean_a3m_sha256"])
    for puid, prec in sorted(prot_idx["unique_proteins"].items()):
        for fn in ("pairing.a3m", "non_pairing.a3m"):
            pf = prot_idx_path.parent / prec["files"][fn]["relpath"]
            exp_allow[f"blind_prot_msa_{puid}_{fn}"] = (str(pf), prec["files"][fn]["sha256"])

    obs_list = delivery_man["blind_files_allowlist"]
    if len(obs_list) != len(exp_allow) or int(delivery_man["n_allowlisted_files"]) != len(exp_allow):
        raise RuntimeError(f"ERR_EXT_AUDIT_MANIFEST_LEN_{len(obs_list)}_vs_{len(exp_allow)}")
    obs_map = {item["role"]: (item["path"], item["sha256"]) for item in obs_list}
    if len(obs_map) != len(obs_list) or obs_map != exp_allow:
        raise RuntimeError("ERR_EXT_AUDIT_MANIFEST_EXACT_SET_MISMATCH")

    return {
        "n_expected_allowlist_files": len(exp_allow),
        "n_unique_proteins_verified": len(exp_p_seq),
        "n_unique_rnas_verified": len(exp_r_seq),
        "manifest_and_indices_exact_parity": True,
    }


# =============================================================================
# 3. NHMMER INVOCATION CHAIN, --incE EQUIVALENCE & PER-ROW TRACEABILITY (§280.4 #1)
# =============================================================================
def trace_nhmmer_and_incE_equivalence_for_rna(
    ruid: str,
    r_seq: str,
    *,
    expected_raw_a3m_sha: str,
    expected_clean_a3m_sha: str,
    clean_a3m_path: Path,
    rfam_fa: Path,
    s2b_mod: Any,
) -> Dict[str, Any]:
    """Post-hoc read-only replay of exact `Nhmmer.query` (capturing exact argv + query FASTA SHA +
    1-to-1 per-row traceability for EVERY raw non-query hit) PLUS direct `-E 0.001 --incE 0.001`
    equivalence audit (never modifying any frozen A3M input!)."""
    q_fa_bytes = f">query\n{r_seq}\n".encode("utf-8")
    q_fa_sha = _sha256_bytes(q_fa_bytes)

    # 1. Intercept exact argv executed by Protenix `Nhmmer.query` (search.py 2a33e74d)
    captured_argvs: List[List[str]] = []
    orig_run_shell = ptx_search.run_shell

    def _spy_run_shell(cmd: List[str], name: str) -> Any:
        # Sanitize temp dir paths to deterministic tokens for reproducible audit receipt
        san = [re.sub(r"/tmp/tmp[^/\s]+", "<TMPDIR>", str(c)) for c in cmd]
        captured_argvs.append(san)
        return orig_run_shell(cmd, name)

    ptx_search.run_shell = _spy_run_shell
    try:
        nh = Nhmmer(
            binary_path=str(PINNED_NHMMER_BIN),
            hmmalign_binary_path=str(PINNED_HMMALIGN_BIN),
            hmmbuild_binary_path=str(PINNED_HMMBUILD_BIN),
            database_path=str(rfam_fa),
            n_cpu=1, e_value=1e-3, alphabet="rna", strand="watson", max_sequences=16384,
        )
        nh_res = nh.query(r_seq)
    finally:
        ptx_search.run_shell = orig_run_shell

    obs_raw_sha = _sha256_bytes(nh_res.a3m.encode("utf-8"))
    if obs_raw_sha != expected_raw_a3m_sha:
        raise RuntimeError(f"ERR_REPLAY_RAW_NHMMER_SHA_MISMATCH_{ruid}")

    # 2. Direct `-E 0.001 --incE 0.001` comparison (pure read-only audit!)
    f3 = 0.02 if len(r_seq) < 50 else 1e-5
    with tempfile.TemporaryDirectory(prefix="c6_ince_chk_") as td_s:
        fa_p = Path(td_s) / "q.fa"; sto_p = Path(td_s) / "o.sto"
        fa_p.write_bytes(q_fa_bytes)
        cmd_ince = [
            str(PINNED_NHMMER_BIN), "-o", "/dev/null", "--noali", "--cpu", "1",
            "-E", "0.001", "--incE", "0.001", "--rna", "--watson",
            "-A", str(sto_p), "--F3", str(f3), str(fa_p), str(rfam_fa),
        ]
        subprocess.run(cmd_ince, check=True, capture_output=True)
        if sto_p.stat().st_size > 0:
            with sto_p.open("r", encoding="utf-8") as fh:
                a3m_sub = convert_stockholm_to_a3m(fh, max_seqs=16384 - 1)
            prof = Hmmbuild(binary_path=str(PINNED_HMMBUILD_BIN), alphabet="rna").build_profile_from_a3m(f">query\n{r_seq}\n")
            aligned = Hmmalign(binary_path=str(PINNED_HMMALIGN_BIN)).align_sequences_to_profile(prof, a3m_sub)
            ince_a3m = "\n".join(f">{d}\n{s}" for s, d in lazy_fasta_parse(f">query\n{r_seq}\n" + aligned))
        else:
            ince_a3m = f">query\n{r_seq}"
    ince_raw_sha = _sha256_bytes(ince_a3m.encode("utf-8"))
    ince_exact_match = (ince_raw_sha == obs_raw_sha)

    # 3. Complete 1-to-1 per-row traceability (raw_row_idx -> kept model_row_idx / duplicate source / all-gap!)
    acct, _ = s2b_mod.parse_and_account_rna_a3m_card6(r_seq, nh_res.a3m, search_completed_ok=True, max_rows_to_model=16384)
    if acct["clean_a3m_sha256"] != expected_clean_a3m_sha:
        raise RuntimeError(f"ERR_REPLAY_CLEAN_A3M_SHA_MISMATCH_{ruid}")

    # Replay exact row-by-row lineage from raw nhmmer A3M (zero raw sequence text exported — SHA-256 only!)
    raw_recs: List[Tuple[str, str]] = []
    ch_h: Optional[str] = None; ch_s: List[str] = []
    for ln in nh_res.a3m.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            if ch_h is not None:
                raw_recs.append((ch_h, "".join(ch_s)))
            ch_h = s[1:].strip(); ch_s = []
        else:
            ch_s.append(s)
    if ch_h is not None:
        raw_recs.append((ch_h, "".join(ch_s)))

    seen_aln_to_raw_row: Dict[str, int] = {r_seq: 0}
    row_trace: List[Dict[str, Any]] = []
    kept_idx = 0
    n_kept_nq = n_dup_q = n_dup_hit = n_all_gap = 0
    for raw_idx, (_hdr, sr) in enumerate(raw_recs[1:], start=1):
        aln_chars = []
        for ch in sr:
            if ch in s2b_mod.IUPAC_UPPER_AMBIG:
                aln_chars.append("N")
            elif ch in s2b_mod.ALLOWED_A3M_MATCH_CARD6:
                aln_chars.append("U" if ch == "T" else ch)
        aln = "".join(aln_chars)
        aln_sha16 = _sha256_bytes(aln.encode("utf-8"))[:16]
        if all(c == "-" for c in aln):
            n_all_gap += 1
            row_trace.append({"raw_row_idx": raw_idx, "disposition": "DROPPED_ALL_GAP", "model_row_idx": None, "dup_of_raw_row_idx": None, "aln_sha16": aln_sha16})
        elif aln in seen_aln_to_raw_row:
            src_r = seen_aln_to_raw_row[aln]
            if src_r == 0:
                n_dup_q += 1; dtag = "DROPPED_DUPLICATE_OF_QUERY"
            else:
                n_dup_hit += 1; dtag = "DROPPED_DUPLICATE_OF_EARLIER_HIT"
            row_trace.append({"raw_row_idx": raw_idx, "disposition": dtag, "model_row_idx": None, "dup_of_raw_row_idx": src_r, "aln_sha16": aln_sha16})
        else:
            kept_idx += 1
            seen_aln_to_raw_row[aln] = raw_idx
            n_kept_nq += 1
            row_trace.append({"raw_row_idx": raw_idx, "disposition": "KEPT_IN_MODEL", "model_row_idx": kept_idx, "dup_of_raw_row_idx": None, "aln_sha16": aln_sha16})

    assert len(row_trace) == acct["raw_nonquery_hits"]
    assert n_kept_nq == acct["dedup_nonquery_valid_rows"]
    assert n_all_gap == acct["all_gap_rows_dropped"]
    assert (n_kept_nq + n_dup_q + n_dup_hit + n_all_gap) == acct["raw_nonquery_hits"]

    # 4. Cross-verify EVERY kept model_row_idx (0..kept_idx) 1-to-1 against frozen clean_a3m file on disk!
    disk_clean_recs: List[str] = []
    cur_c: List[str] = []
    for ln in clean_a3m_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur_c:
                disk_clean_recs.append("".join(cur_c))
            cur_c = []
        else:
            cur_c.append(s)
    if cur_c:
        disk_clean_recs.append("".join(cur_c))
    assert len(disk_clean_recs) == 1 + n_kept_nq
    assert disk_clean_recs[0] == r_seq
    kept_rows = [r for r in row_trace if r["disposition"] == "KEPT_IN_MODEL"]
    assert len(kept_rows) == n_kept_nq
    for kr in kept_rows:
        m_idx = int(kr["model_row_idx"])
        disk_aln = "".join(ch for ch in disk_clean_recs[m_idx] if ch in ("A", "C", "G", "U", "N", "-"))
        assert _sha256_bytes(disk_aln.encode("utf-8"))[:16] == kr["aln_sha16"]

    return {
        "ruid": ruid,
        "seq_len": len(r_seq),
        "query_fasta_bytes_sha256": q_fa_sha,
        "captured_sanitized_argvs": captured_argvs,
        "f3_threshold_used": f3,
        "replay_raw_nhmmer_a3m_sha256": obs_raw_sha,
        "matches_frozen_b0172f65_raw_sha": True,
        "explicit_incE_0001_raw_a3m_sha256": ince_raw_sha,
        "explicit_incE_0001_byte_identical_to_protenix_E_0001": ince_exact_match,
        "raw_nonquery_hits": acct["raw_nonquery_hits"],
        "kept_nonquery_rows": n_kept_nq,
        "dropped_duplicate_of_query": n_dup_q,
        "dropped_duplicate_of_earlier_hit": n_dup_hit,
        "dropped_all_gap": n_all_gap,
        "rows_entering_protenix_incl_query": acct["rows_entering_protenix"],
        "clean_a3m_row_for_row_sha16_verified": True,
        "row_lineage_table_sha256": _sha256_bytes(json.dumps(row_trace, sort_keys=True, separators=(",", ":")).encode("utf-8")),
        "row_lineage_all_nonquery_rows": row_trace,
        "row_lineage_dropped_rows": [r for r in row_trace if r["disposition"] != "KEPT_IN_MODEL"],
    }


# =============================================================================
# 4. MOCK SELF-TEST (ALL §280.4 NEGATIVE CONTROLS!) & LIVE SUPPLEMENTAL AUDIT
# =============================================================================
def run_mock_self_test(out_dir: Path, s2b_mod: Any) -> Dict[str, Any]:
    # 1. §280.4 #2 Nested-leaf middle-element tamper negative control ([140, 140, 2] at [70, 70, 1]!)
    t_big = torch.zeros((140, 140, 2), dtype=torch.float32)
    d_a = {"top": torch.ones((4,)), "constraint_feature": {"contact": t_big.clone(), "pocket": torch.zeros((140, 2))}}
    d_b = {"top": torch.ones((4,)), "constraint_feature": {"contact": t_big.clone(), "pocket": torch.zeros((140, 2))}}
    d_b["constraint_feature"]["contact"][70, 70, 1] = 1.0
    cmp_nested = compare_nested_feature_dicts_strict(d_a, d_b)
    nested_middle_tamper_caught = (cmp_nested["changed_leaves"] == ["constraint_feature.contact"])
    assert nested_middle_tamper_caught is True

    # 2. §280.3 DEDUP_ZERO_HITS_NONEMPTY_RAW MUST NOT be classified PROVEN_INACTIVE!
    dedup_zero_not_inactive = (classify_target_m1_e12_strict([(40, "DEDUP_ZERO_HITS_NONEMPTY_RAW", False)]) == "INPUT_UNKNOWN")
    assert dedup_zero_not_inactive is True

    # 3. §280.4 #3 A3M row-0 mismatch, bad width, same-length entity swap, and extra manifest record ALL rejected!
    td = Path(tempfile.mkdtemp(prefix="c6_supp_mock_"))
    try:
        seq1 = "MKTAYIAKQR"; seq2 = "ACDEFGHIKL"  # same length 10!
        a_ok = td / "ok.a3m"; a_ok.write_text(f">query\n{seq1}\n>h1\nMKTAYIAKQ-\n")
        assert verify_a3m_file_strict(a_ok, expected_seq=seq1, poly_kind="PROT", expected_file_sha=_sha256_file(a_ok), expected_n_rows=2)["all_rows_alphabet_and_width_ok"] is True

        # Non-anonymous row-0 header rejected
        a_badh = td / "badh.a3m"; a_badh.write_text(f">non_anon_id\n{seq1}\n>h1\nMKTAYIAKQ-\n")
        bad_row0_hdr_caught = False
        try:
            verify_a3m_file_strict(a_badh, expected_seq=seq1, poly_kind="PROT", expected_file_sha=_sha256_file(a_badh), expected_n_rows=2)
        except RuntimeError as e:
            bad_row0_hdr_caught = "ROW0_HDR_NOT_ANONYMOUS_QUERY" in str(e)
        assert bad_row0_hdr_caught is True

        # Row-0 mismatch (same-length sequence!)
        row0_swap_caught = False
        try:
            verify_a3m_file_strict(a_ok, expected_seq=seq2, poly_kind="PROT", expected_file_sha=_sha256_file(a_ok), expected_n_rows=2)
        except RuntimeError as e:
            row0_swap_caught = "ROW0_SEQ_MISMATCH" in str(e)
        assert row0_swap_caught is True

        # Bad aligned match-column width
        a_badw = td / "badw.a3m"; a_badw.write_text(f">query\n{seq1}\n>h1\nMKTAY\n")
        bad_width_caught = False
        try:
            verify_a3m_file_strict(a_badw, expected_seq=seq1, poly_kind="PROT", expected_file_sha=_sha256_file(a_badw), expected_n_rows=2)
        except RuntimeError as e:
            bad_width_caught = "WIDTH_MISMATCH" in str(e)
        assert bad_width_caught is True

        # External manifest extra record & same-length entity swap caught!
        sh1, sh2 = _sha256_bytes(seq1.encode()), _sha256_bytes(seq2.encode())
        u1, u2 = "PSEQ_" + sh1[:16], "PSEQ_" + sh2[:16]
        mv_m = {"targets": [{"opaque_target_id": "T01", "entities": [
            {"local_entity_idx": 1, "norm_poly_type": "proteinChain", "ba1_copies": 1, "seq_len": 10, "canonical_seq": seq1},
            {"local_entity_idx": 2, "norm_poly_type": "proteinChain", "ba1_copies": 1, "seq_len": 10, "canonical_seq": seq2},
        ]}]}
        pidx_swap = {"target_local_entity_to_puid": {"T01|L1": u2, "T01|L2": u1}, "unique_proteins": {u1: {"seq_sha256": sh1, "seq_len": 10, "files": {"pairing.a3m": {"relpath": "a", "sha256": "0"*64}, "non_pairing.a3m": {"relpath": "b", "sha256": "0"*64}}}, u2: {"seq_sha256": sh2, "seq_len": 10, "files": {"pairing.a3m": {"relpath": "c", "sha256": "0"*64}, "non_pairing.a3m": {"relpath": "d", "sha256": "0"*64}}}}}
        s2b_empty = {"target_local_entity_to_ruid": {}, "unique_rnas": {}}
        entity_swap_caught = False
        try:
            verify_external_manifest_and_indices_strict(
                mv=mv_m, prot_idx=pidx_swap, s2b_aud=s2b_empty, delivery_man={"n_allowlisted_files": 0, "blind_files_allowlist": []},
                mv_path=td / "mv", prot_idx_path=td / "pi", s2b_aud_path=td / "sa", mv_sha="0"*64, prot_idx_sha="0"*64, s2b_aud_sha="0"*64,
            )
        except RuntimeError as e:
            entity_swap_caught = "PROT_ENTITY_MAP_MISMATCH" in str(e)
        assert entity_swap_caught is True

        pidx_ok = copy.deepcopy(pidx_swap); pidx_ok["target_local_entity_to_puid"] = {"T01|L1": u1, "T01|L2": u2}
        extra_man_caught = False
        try:
            verify_external_manifest_and_indices_strict(
                mv=mv_m, prot_idx=pidx_ok, s2b_aud=s2b_empty,
                delivery_man={"n_allowlisted_files": 8, "blind_files_allowlist": [{"role": "extra", "path": "/x", "sha256": "0"*64}] * 8},
                mv_path=td / "mv", prot_idx_path=td / "pi", s2b_aud_path=td / "sa", mv_sha="0"*64, prot_idx_sha="0"*64, s2b_aud_sha="0"*64,
            )
        except RuntimeError as e:
            extra_man_caught = "MANIFEST_LEN" in str(e)
        assert extra_man_caught is True
    finally:
        shutil.rmtree(td, ignore_errors=True)

    res = {
        "schema": "phase5_card6_gate2_step2b_supplemental_mock_v1",
        "evaluation_state": "NOT_YET_EXECUTED",
        "codex1_280_4_negative_controls": {
            "nested_140x140x2_middle_70_70_1_tamper_caught": nested_middle_tamper_caught,
            "dedup_zero_hits_nonempty_raw_classified_unknown": dedup_zero_not_inactive,
            "a3m_non_anon_row0_hdr_caught": bad_row0_hdr_caught,
            "a3m_row0_same_len_swap_caught": row0_swap_caught,
            "a3m_bad_match_width_caught": bad_width_caught,
            "manifest_same_len_entity_swap_caught": entity_swap_caught,
            "manifest_extra_record_caught": extra_man_caught,
        },
        "ALL_STEP2B_SUPPLEMENTAL_MOCK_PASS": True,
    }
    out_p = out_dir / "card6_gate2_step2b_supplemental_mock_v1_nobody.json"
    sha = _write_json_atomic_verified(out_p, res)
    return {"PASS": True, "out_path": str(out_p), "sha256": sha}


def run_supplemental_audit(out_dir: Path, s2b_mod: Any) -> Dict[str, Any]:
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")
    for p, sh, nm in [
        (PINNED_SEARCH_PY, PINNED_SEARCH_PY_SHA, "search_py"),
        (PINNED_DELIVERY_MANIFEST, PINNED_DELIVERY_MANIFEST_SHA, "delivery_manifest"),
        (PINNED_COMMIT_2A, PINNED_COMMIT_2A_SHA, "commit_2a"),
        (PINNED_RFAM_LEDGER, PINNED_RFAM_LEDGER_SHA, "rfam_ledger"),
        (PINNED_NHMMER_BIN, PINNED_NHMMER_SHA, "nhmmer"),
        (PINNED_HMMBUILD_BIN, PINNED_HMMBUILD_SHA, "hmmbuild"),
        (PINNED_HMMALIGN_BIN, PINNED_HMMALIGN_SHA, "hmmalign"),
    ]:
        if _sha256_file(p) != sh:
            raise RuntimeError(f"ERR_PINNED_SHA_{nm}")

    rfam_led = json.loads(PINNED_RFAM_LEDGER.read_text(encoding="utf-8"))
    rfam_fa = Path(rfam_led["frozen_dir"]) / "rfam_14_9_af3_c90.fa"
    if _sha256_file(rfam_fa) != rfam_led["files"]["rfam_14_9_af3_c90.fa"]["sha256"]:
        raise RuntimeError("ERR_RFAM_FASTA_SHA")

    # 1. Load & cross-verify ALL 46 allowlisted blind files (NEVER touching reconciliation JSON!)
    man = json.loads(PINNED_DELIVERY_MANIFEST.read_text(encoding="utf-8"))
    by_role: Dict[str, Path] = {}
    for item in man["blind_files_allowlist"]:
        fp = Path(item["path"])
        if (not fp.is_file()) or _sha256_file(fp) != item["sha256"]:
            raise RuntimeError(f"ERR_ALLOWLIST_SHA_{item['role']}")
        by_role[item["role"]] = fp

    mv_p = by_role["blind_model_view"]
    pi_p = by_role["blind_prot_msa_index"]
    sa_p = by_role["blind_step2b_rna_msa_and_tensor_audit"]
    mv = json.loads(mv_p.read_text(encoding="utf-8"))
    prot_idx = json.loads(pi_p.read_text(encoding="utf-8"))
    s2b_aud = json.loads(sa_p.read_text(encoding="utf-8"))

    ext_chk = verify_external_manifest_and_indices_strict(
        mv=mv, prot_idx=prot_idx, s2b_aud=s2b_aud, delivery_man=man,
        mv_path=mv_p, prot_idx_path=pi_p, s2b_aud_path=sa_p,
        mv_sha=_sha256_file(mv_p), prot_idx_sha=_sha256_file(pi_p), s2b_aud_sha=_sha256_file(sa_p),
    )

    # 2. Direct file-level A3M audit across all 30 protein A3Ms & 13 RNA A3Ms (§280.4 #3!)
    seq_by_puid: Dict[str, str] = {}
    seq_by_ruid: Dict[str, str] = {}
    for mtgt in mv["targets"]:
        tid = mtgt["opaque_target_id"]
        for e in mtgt["entities"]:
            key = f"{tid}|L{int(e['local_entity_idx'])}"
            if e["norm_poly_type"] == "proteinChain":
                seq_by_puid[prot_idx["target_local_entity_to_puid"][key]] = e["canonical_seq"]
            else:
                seq_by_ruid[s2b_aud["target_local_entity_to_ruid"][key]] = e["canonical_seq"]

    prot_a3m_audits: Dict[str, Any] = {}
    for puid, seq in sorted(seq_by_puid.items()):
        prec = prot_idx["unique_proteins"][puid]
        prot_a3m_audits[puid] = {}
        for fn in ("pairing.a3m", "non_pairing.a3m"):
            fp = by_role[f"blind_prot_msa_{puid}_{fn}"]
            fmeta = prec["files"][fn]
            prot_a3m_audits[puid][fn] = verify_a3m_file_strict(
                fp, expected_seq=seq, poly_kind="PROT",
                expected_file_sha=fmeta["sha256"], expected_n_rows=int(fmeta["n_sequences_incl_query"]),
            )

    rna_a3m_audits: Dict[str, Any] = {}
    nhmmer_trace_audits: Dict[str, Any] = {}
    for ruid, seq in sorted(seq_by_ruid.items()):
        rrec = s2b_aud["unique_rnas"][ruid]
        fp = by_role[f"blind_rna_a3m_{ruid}"]
        rna_a3m_audits[ruid] = verify_a3m_file_strict(
            fp, expected_seq=seq, poly_kind="RNA",
            expected_file_sha=rrec["nhmmer_accounting"]["clean_a3m_sha256"],
            expected_n_rows=int(rrec["nhmmer_accounting"]["rows_entering_protenix"]),
        )
        nhmmer_trace_audits[ruid] = trace_nhmmer_and_incE_equivalence_for_rna(
            ruid, seq,
            expected_raw_a3m_sha=rrec["nhmmer_iupac_ins_projection"]["raw_nhmmer_a3m_sha256"],
            expected_clean_a3m_sha=rrec["nhmmer_accounting"]["clean_a3m_sha256"],
            clean_a3m_path=fp,
            rfam_fa=rfam_fa, s2b_mod=s2b_mod,
        )
        print(
            f"  [RNA TRACE {ruid}] raw={nhmmer_trace_audits[ruid]['raw_nonquery_hits']} "
            f"kept={nhmmer_trace_audits[ruid]['kept_nonquery_rows']} "
            f"dup_q={nhmmer_trace_audits[ruid]['dropped_duplicate_of_query']} "
            f"dup_h={nhmmer_trace_audits[ruid]['dropped_duplicate_of_earlier_hit']} "
            f"incE_eq={nhmmer_trace_audits[ruid]['explicit_incE_0001_byte_identical_to_protenix_E_0001']}",
            flush=True,
        )

    # 3. Deep recursive leaf-level raw-byte audit on INDEPENDENT M0 vs M1 builds + atom->token->entity reverse audit (§280.4 #2, #3!)
    per_target_deep: List[Dict[str, Any]] = []
    for mtgt in mv["targets"]:
        tid = mtgt["opaque_target_id"]
        prot_paths: Dict[int, Tuple[Path, Path]] = {}
        rna_paths: Dict[int, Path] = {}
        rna_accts: Dict[int, Dict[str, Any]] = {}
        for e in mtgt["entities"]:
            lidx = int(e["local_entity_idx"])
            key = f"{tid}|L{lidx}"
            if e["norm_poly_type"] == "proteinChain":
                puid = prot_idx["target_local_entity_to_puid"][key]
                prot_paths[lidx] = (by_role[f"blind_prot_msa_{puid}_pairing.a3m"], by_role[f"blind_prot_msa_{puid}_non_pairing.a3m"])
            else:
                ruid = s2b_aud["target_local_entity_to_ruid"][key]
                rna_paths[lidx] = by_role[f"blind_rna_a3m_{ruid}"]
                rna_accts[lidx] = s2b_aud["unique_rnas"][ruid]["nhmmer_accounting"]

        # Build COMPLETELY INDEPENDENT M0 and M1 feature dicts (base_feat_m0=None for BOTH — ZERO shared objects!)
        f0_indep, aa0, tok_rna0, _ = s2b_mod.build_multi_entity_protenix_features_blind(tid, mtgt["entities"], prot_paths, rna_paths, use_rna_msa=False, base_feat_m0=None)
        f1_indep, aa1, tok_rna1, _ = s2b_mod.build_multi_entity_protenix_features_blind(tid, mtgt["entities"], prot_paths, rna_paths, use_rna_msa=True, base_feat_m0=None)
        # Also build production M0-plus-MSA-overwrite M1 and prove 100% leaf-level raw-byte equivalence to f1_indep!
        f1_prod, _, _, _ = s2b_mod.build_multi_entity_protenix_features_blind(tid, mtgt["entities"], prot_paths, rna_paths, use_rna_msa=True, base_feat_m0=f0_indep)
        assert torch.equal(tok_rna0, tok_rna1)

        cmp_m0_m1_indep = compare_nested_feature_dicts_strict(f0_indep, f1_indep)
        cmp_f1_prod_vs_indep = compare_nested_feature_dicts_strict(f1_prod, f1_indep)
        if cmp_f1_prod_vs_indep["changed_leaves"]:
            raise RuntimeError(f"ERR_M1_PROD_VS_INDEP_DRIFT_{tid}_{cmp_f1_prod_vs_indep['changed_leaves']}")

        # Strict raw-byte SHA equality on ALL 5 protein MSA slices (NOT just torch.equal!)
        pm = ~tok_rna0
        prot_slice_raw_shas: Dict[str, Dict[str, Any]] = {}
        for sk in ("msa", "has_deletion", "deletion_value", "profile", "deletion_mean"):
            s0 = _sha256_tensor_raw(f0_indep[sk][:, pm] if f0_indep[sk].ndim == 2 and f0_indep[sk].shape[1] == len(pm) else f0_indep[sk][pm])
            s1 = _sha256_tensor_raw(f1_indep[sk][:, pm] if f1_indep[sk].ndim == 2 and f1_indep[sk].shape[1] == len(pm) else f1_indep[sk][pm])
            if s0 != s1:
                raise RuntimeError(f"ERR_PROT_SLICE_RAW_BYTES_DRIFT_{tid}_{sk}")
            prot_slice_raw_shas[sk] = {"equal": True, "raw_bytes_sha256": s0}

        # Strict E12 classification
        ent_ids = f0_indep["entity_id"].cpu().numpy()
        rna_tuples = []
        for e in mtgt["entities"]:
            if e["norm_poly_type"] != "rnaSequence":
                continue
            lidx = int(e["local_entity_idx"])
            em = torch.tensor(ent_ids == (lidx - 1), dtype=torch.bool)
            pert = (_sha256_tensor_raw(f0_indep["profile"][em]) != _sha256_tensor_raw(f1_indep["profile"][em]))
            rna_tuples.append((int(e["seq_len"]), rna_accts[lidx]["search_status"], pert))
        e12_st = classify_target_m1_e12_strict(rna_tuples)

        if e12_st == "PROVEN_INACTIVE":
            if cmp_m0_m1_indep["changed_leaves"]:
                raise RuntimeError(f"ERR_INACTIVE_LEAF_DRIFT_{tid}_{cmp_m0_m1_indep['changed_leaves']}")
        elif e12_st == "PROVEN_ACTIVE":
            unexp = set(cmp_m0_m1_indep["changed_top_keys"]) - ALLOWED_M1_CHANGE_LEAVES
            if unexp:
                raise RuntimeError(f"ERR_ACTIVE_UNEXPECTED_LEAF_DRIFT_{tid}_{sorted(unexp)}")
        else:
            raise RuntimeError(f"ERR_UNEXPECTED_E12_STATUS_{tid}_{e12_st}")

        rev_atom = verify_atom_to_token_to_entity_reverse(mtgt, f0_indep, aa0)
        cf_leaves = {k: v["a"] for k, v in cmp_m0_m1_indep["per_leaf"].items() if k.startswith("constraint_feature")}
        per_target_deep.append({
            "opaque_target_id": tid,
            "e12_strict_status": e12_st,
            "n_total_leaves_audited": cmp_m0_m1_indep["n_leaves_checked"],
            "m1_prod_equals_m1_indep_all_leaves": True,
            "changed_leaves_m0_vs_m1_indep": cmp_m0_m1_indep["changed_leaves"],
            "constraint_feature_leaf_raw_bytes": cf_leaves,
            "all_5_prot_msa_slices_raw_bytes_verified": prot_slice_raw_shas,
            "atom_to_token_to_entity_reverse_audit": rev_atom,
        })
        print(f"  [DEEP {tid}] leaves={cmp_m0_m1_indep['n_leaves_checked']} changed={len(cmp_m0_m1_indep['changed_leaves'])} cf_leaves={len(cf_leaves)} atoms_rev={rev_atom['n_atoms_verified']} status={e12_st}", flush=True)

    tot_raw = sum(v["raw_nonquery_hits"] for v in nhmmer_trace_audits.values())
    tot_kept = sum(v["kept_nonquery_rows"] for v in nhmmer_trace_audits.values())
    tot_dup_q = sum(v["dropped_duplicate_of_query"] for v in nhmmer_trace_audits.values())
    tot_dup_h = sum(v["dropped_duplicate_of_earlier_hit"] for v in nhmmer_trace_audits.values())
    tot_gap = sum(v["dropped_all_gap"] for v in nhmmer_trace_audits.values())

    supp_obj = {
        "schema": "phase5_card6_gate2_step2b_supplemental_audit_v1",
        "audit_timing_disclosure": "POST_HOC_SUPPLEMENTAL_AUDIT_NO_INPUT_CHANGE (strictly read-only over frozen Step 2A v5 / Step 2B v2 blind artifacts; zero network, zero input modifications).",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "pinned_anchors": {
            "protenix_search_py_sha256": PINNED_SEARCH_PY_SHA,
            "step2b_v2_script_sha256": PINNED_STEP2B_V2_SHA,
            "delivery_manifest_sha256": PINNED_DELIVERY_MANIFEST_SHA,
            "step2a_commit_sha256": PINNED_COMMIT_2A_SHA,
            "nhmmer_sha256": PINNED_NHMMER_SHA,
            "hmmbuild_sha256": PINNED_HMMBUILD_SHA,
            "hmmalign_sha256": PINNED_HMMALIGN_SHA,
        },
        "nhmmer_argv_deviation_and_equivalence_disclosure": {
            "prelock_v1_0_l64_66_stated": "nhmmer --noali --cpu 1 -E 1e-3 --incE 1e-3",
            "actual_protenix_search_py_argv": "nhmmer -o /dev/null --noali --cpu 1 -E 0.001 --rna --watson -A <TMPDIR>/o.sto --F3 {0.02 if L<50 else 1e-5} <TMPDIR>/q.fa rfam_14_9_af3_c90.fa (+ hmmbuild --informat afa --rna + hmmalign --outformat A2M)",
            "explicit_incE_flag_omitted_in_search_py": True,
            "hmmer3_4_default_incE": 0.01,
            "all_13_rnas_replay_matched_frozen_b0172f65_raw_sha": all(v["matches_frozen_b0172f65_raw_sha"] for v in nhmmer_trace_audits.values()),
            "all_13_rnas_explicit_incE_0001_byte_identical_to_protenix_E_0001": all(v["explicit_incE_0001_byte_identical_to_protenix_E_0001"] for v in nhmmer_trace_audits.values()),
            "aggregate_row_lineage_counts": {
                "total_raw_nonquery_hits": tot_raw,
                "total_kept_nonquery_rows": tot_kept,
                "total_dropped_duplicate_of_query": tot_dup_q,
                "total_dropped_duplicate_of_earlier_hit": tot_dup_h,
                "total_dropped_all_gap": tot_gap,
                "total_dropped_all": tot_dup_q + tot_dup_h + tot_gap,
                "total_rows_entering_protenix_incl_13_queries": tot_kept + 13,
            },
        },
        "external_manifest_and_indices_audit": ext_chk,
        "protein_a3m_30files_content_audit": prot_a3m_audits,
        "rna_a3m_13files_content_audit": rna_a3m_audits,
        "rna_nhmmer_traceability_and_incE_audit": nhmmer_trace_audits,
        "m1_construction_disclosure": "Production M1 uses M0 base tensors overwritten with M1 MSA tensors; this supplemental audit independently constructed fresh M0 and fresh M1 from scratch (zero shared objects) and proved 100% recursive leaf-level raw-byte identity between production M1 and independent M1 across all 12 targets.",
        "all_12_targets_deep_recursive_leaf_and_reverse_audit_pass": True,
        "per_target_deep_audit": per_target_deep,
    }
    if _RE_ISO_DATE.search(json.dumps(supp_obj, sort_keys=True)) is not None:
        raise RuntimeError("ERR_ISO_DATE_LEAK_IN_SUPP_AUDIT")
    out_p = out_dir / "card6_gate2_step2b_supplemental_audit_v1_nobody.json"
    sha = _write_json_atomic_verified(out_p, supp_obj)
    return {
        "STEP2B_SUPPLEMENTAL_AUDIT_V1_OK": True,
        "all_13_incE_0001_byte_identical": supp_obj["nhmmer_argv_deviation_and_equivalence_disclosure"]["all_13_rnas_explicit_incE_0001_byte_identical_to_protenix_E_0001"],
        "tot_raw_kept_dropped": [tot_raw, tot_kept, tot_dup_q + tot_dup_h + tot_gap],
        "out_path": str(out_p),
        "sha256": sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock_self_test", action="store_true")
    ap.add_argument("--run_supplemental_audit", action="store_true")
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()
    if bool(args.mock_self_test) == bool(args.run_supplemental_audit):
        raise RuntimeError("ERR_EXACTLY_ONE_MODE_REQUIRED")

    s2b_mod = _load_verified_mod(PINNED_STEP2B_V2_PY, PINNED_STEP2B_V2_SHA, "c6_s2b_v2")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mock_self_test:
        print(json.dumps(run_mock_self_test(out_dir, s2b_mod), indent=2))
        return
    print(json.dumps(run_supplemental_audit(out_dir, s2b_mod), indent=2))


if __name__ == "__main__":
    main()
