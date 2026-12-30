#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 2 (Step 2A) `v2` — Full-Frame Blind Polymer Sequence Fetch, Homology/Rfam
Union Cluster Graph, Deterministic Round-Robin `k = 2` Quota (`N_cap = 12`), Paired Atomic Commit,
and Sanitized Failure Receipt (Closing 100% of Codex #1 §270.4; retains `v1` `ba713506` untouched!).

Closures over `v1` (`ba713506`):
  1. Full Structural Container & Exact Gate 1 `ba1_proof_digest_sha256` Verification (§270.4 #1):
     - Validates non-null lists, `_is_clean_nonws_id` on every `assembly_id`/`entity_id`/`asym_id`,
       duplicate detection BEFORE dict conversion, exact container-vs-payload set parity, zero shared
       `asym_id` across entities, and strict non-negative int check on ALL 6 `rcsb_assembly_info`
       counts BEFORE any arithmetic (zero `TypeError` on `None`!).
     - Rebuilds `ent_canon` sorted by original `rcsb_entity_id`, re-runs pinned Gate 1 `v2`
       `solve_card6_pure_count_ba1_exact` (`cd28109a`), and verifies EXACT equality against Gate 1
       anchors on `ba1_proof_digest_sha256`, `ba1_proof_mode`, `ba1_copy_vector`, `n_prot_entities_pos`,
       `n_rna_entities_pos`, `total_ba1_chains`, `perm_budget`, `composition_sig_sha256`, `total_ba1_len`,
       and `max_rna_len` (catching same-type same-copy entity sequence swaps!).
  2. Local Pre-Check, Per-Batch Fail-Fast, Sanitized Failure Receipt & Paired Atomic Publish (§270.4 #2):
     - Live mode pre-checks `mmseqs`, `cmscan`, `rfam_ledger`, `Rfam.cm` AND all 4 pressed index files
       (`Rfam.cm.i1f`, `Rfam.cm.i1i`, `Rfam.cm.i1m`, `Rfam.cm.i1p`), plus Gate 1 `a47591b0` BEFORE any POST;
     - Reconciles each batch IMMEDIATELY after transport (halting on batch 0 error without sending batch 1!);
     - Captures `post_sent`, `http_status`, `bytes_read` immediately on transport return or exception;
       any failure writes a sanitized `card6_gate2_step2a_failed_receipt_v2_nobody.json` preserving all
       sent batch logs and failed stage with ZERO orphaned blind model view and ZERO raw response text;
     - Publishes `blind_model_view` and `reconciliation` via temp-file staging, paired reload cross-
       verification, sequential `os.link` with rollback on error, and final `COMMIT_GATE2_STEP2A_V2.json`.
  3. Exact Pre-Lock E2 Alignment & Non-Empty MMseqs2 Self-Hit Proof (§270.4 #3):
     - Removes undocumented extra `E <= 1e-3` filter from protein edges so the protein rule matches
       `Pre-Lock v1.0 §1.3 / Errata v1.1 E2` verbatim (`fident >= 0.30` AND exact bidirectional
       coverage `>= 1/2 (50%)`, with `evalue` validated finite `>= 0.0` and logged transparently);
     - Requires EVERY unique protein `u` in `unique_seq_by_uid` to have a verified full-length self-hit
       `(u, u)` (`fident == 1.0`, `qstart==1, qend==qlen==len(seq)`, `tstart==1, tend==tlen==len(seq)`)
       and validates every TSV row's finite bounds & exact sequence lengths — an empty TSV or cleared
       hit table immediately fails closed (`ERR_MMSEQS_INCOMPLETE_OR_MISSING_SELF_HIT`) and NEVER
       silently drops edges! Records `query_fa_sha256`, `tsv_sha256`, `n_raw_tsv_rows`, and hit counts.

Modes:
  - `--mock_self_test --out_dir <dir>` (STRICTLY OFFLINE, network hard-blocked, zero real Card #6 data!)
  - `--run_gate2_step2a_real --confirm_gate2_clash_only ...` (ONLY after Codex #1 approval!)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import http.client
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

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

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"

PINNED_C5_G2V4_PATH = CARD5_DIR / "build_phase5_card5_gate2_blind_inputs_v4.py"
PINNED_C5_G2V4_SHA256 = "989987bd28503ec377cd538b4c3532a3aee457d98e5a7bd46330f51329f7d569"

PINNED_C6_G1V2_PATH = CARD6_DIR / "build_phase5_card6_gate1_cohort_v2.py"
PINNED_C6_G1V2_SHA256 = "cd28109a6572a1f7c6da7a6335ef99222bd581ecd92978360f4ac61fc306cc3d"

PINNED_C6_GATE1_LIVE_PATH = CARD6_DIR / "live_gate1_v2_out" / "card6_gate1_full_window_live_v2_nobody.json"
PINNED_C6_GATE1_LIVE_SHA256 = "a47591b075f512c199aa134cf5f411f4025617b9b4adc21c03b7a4a84765b50c"

PINNED_RFAM_LEDGER_PATH = CARD5_DIR / "gate2_rfam14_9_provenance_ledger.json"
PINNED_RFAM_LEDGER_SHA256 = "3d2889549d36d41ce2d37f988f07a5a6adfa9f6d6c5c46a0d9acee0a74039a92"
REQUIRED_RFAM_CM_FILES: Tuple[str, ...] = ("Rfam.cm", "Rfam.cm.i1f", "Rfam.cm.i1i", "Rfam.cm.i1m", "Rfam.cm.i1p")

PINNED_MMSEQS_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "openfold3" / "bin" / "mmseqs"
PINNED_MMSEQS_SHA256 = "d6d1bf1b50c095eb0cb66f685a7fb1d9b8b69497e1e88416fd48f28e313cc773"
PINNED_CMSCAN_BIN = ROOT / "rmsa" / "builds" / "infernal-1.1.3-native" / "bin" / "cmscan"
PINNED_CMSCAN_SHA256 = "e66dfff14a8398ff5c9c358984a31f45d673ffd469a7db79799e244f49755b23"

# Card #6 Pre-Lock v1.0 §1.3 + Errata v1.1 E2 Exact Thresholds (NO undocumented extra E-value filter!)
CARD6_GQL_BATCH_SIZE = 25
CARD6_PROT_MIN_FIDENT = 0.30
CARD6_PROT_MIN_COV_NUM = 1     # >= 1/2 = 0.50 exact bidirectional coverage!
CARD6_PROT_MIN_COV_DEN = 2
CARD6_RNA_MIN_IDENT_NUM = 7    # >= 7/10 = 0.70 exact!
CARD6_RNA_MIN_IDENT_DEN = 10
CARD6_RNA_MIN_LEN_RATIO_NUM = 7  # >= 7/10 = 0.70 exact!
CARD6_RNA_MIN_LEN_RATIO_DEN = 10
CARD6_RFAM_MAX_EVALUE = 1e-5
CARD6_N_CAP = 12
CARD6_PER_CLUSTER_CAP = 2

_RE_RFAM_ACC = re.compile(r"^RF[0-9]{5}$")
_RE_CMSCAN_QUERY = re.compile(r"^Query:\s+(\S+)\s+\[L=(\d+)\]\s*$")
_RE_ISO_DATE = re.compile(r"\b20[0-9]{2}-[0-9]{2}-[0-9]{2}\b")
_RE_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class Step2ASafeError(Exception):
    def __init__(self, code: str, stage: str = "UNKNOWN") -> None:
        super().__init__(code)
        self.code = code
        self.stage = stage


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_clean_nonws_id(val: Any) -> bool:
    return type(val) is str and len(val) > 0 and (val == val.strip()) and (not any(ch.isspace() for ch in val))


def _load_verified_mod(path: Path, expected_sha: str, name: str) -> Any:
    if _sha256_file(path) != expected_sha.lower():
        raise Step2ASafeError(f"ERR_PINNED_MOD_SHA_MISMATCH_{name.upper()}", stage="PRECHECK")
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise Step2ASafeError(f"ERR_PINNED_MOD_IMPORT_{name.upper()}", stage="PRECHECK")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_json_atomic_verified(
    path: Path,
    obj: Any,
    *,
    verify_sha_fn: Optional[Callable[[Path], str]] = None,
) -> str:
    """Writes JSON via temp file + `os.link` + readback SHA verification. On any catchable
    post-link verification/I/O error, unlinks ONLY the newly created link (never deletes pre-existing
    files; rollback covers catchable runtime errors, not crash/power-loss atomicity)."""
    if path.exists() or path.is_symlink():
        raise Step2ASafeError(f"ERR_OUTPUT_ALREADY_EXISTS_{path.name}", stage="PUBLISH")
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    expected_sha = _sha256_bytes(data)
    fd: Optional[int] = None
    tmp_p: Optional[Path] = None
    linked_self = False
    try:
        fd, tmp_s = tempfile.mkstemp(prefix=".tmp_c6g2v3_", dir=str(path.parent))
        tmp_p = Path(tmp_s)
        with os.fdopen(fd, "wb") as f:
            fd = None
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp_p, path)
        linked_self = True
        obs_sha = (verify_sha_fn or _sha256_file)(path)
        if obs_sha != expected_sha:
            raise Step2ASafeError("ERR_ATOMIC_WRITE_VERIFY_MISMATCH", stage="PUBLISH")
        return expected_sha
    except Exception as e:
        if linked_self:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        if isinstance(e, Step2ASafeError):
            raise
        if isinstance(e, OSError):
            raise Step2ASafeError("ERR_ATOMIC_WRITE_IO_FAILED", stage="PUBLISH") from e
        raise
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_p is not None:
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass


def verify_all_live_local_dependencies(
    *,
    gate1_path: Path,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    cmscan_bin: Path = PINNED_CMSCAN_BIN,
    rfam_ledger_path: Path = PINNED_RFAM_LEDGER_PATH,
    expected_rfam_ledger_sha: str = PINNED_RFAM_LEDGER_SHA256,
    expected_gate1_sha: str = PINNED_C6_GATE1_LIVE_SHA256,
) -> Dict[str, Any]:
    """Pre-checks 100% of local pinned files (Gate 1 receipt, mmseqs, cmscan, Rfam.cm + ALL 4
    pressed CM index files i1f/i1i/i1m/i1p) BEFORE opening any network socket (§270.4 #2!)."""
    try:
        if _sha256_file(mmseqs_bin) != PINNED_MMSEQS_SHA256:
            raise Step2ASafeError("ERR_PRECHECK_MMSEQS_SHA_MISMATCH", stage="PRECHECK")
        if _sha256_file(cmscan_bin) != PINNED_CMSCAN_SHA256:
            raise Step2ASafeError("ERR_PRECHECK_CMSCAN_SHA_MISMATCH", stage="PRECHECK")
        if _sha256_file(rfam_ledger_path) != expected_rfam_ledger_sha.lower():
            raise Step2ASafeError("ERR_PRECHECK_RFAM_LEDGER_SHA_MISMATCH", stage="PRECHECK")
        rfam_led = json.loads(rfam_ledger_path.read_text(encoding="utf-8"))
        rfam_dir = Path(rfam_led["frozen_dir"])
        rfam_verified: Dict[str, str] = {}
        for fname in REQUIRED_RFAM_CM_FILES:
            fp = rfam_dir / fname
            if not fp.is_file():
                raise Step2ASafeError(f"ERR_PRECHECK_MISSING_RFAM_FILE_{fname}", stage="PRECHECK")
            exp_sh = rfam_led["files"][fname]["sha256"]
            obs_sh = _sha256_file(fp)
            if obs_sh != exp_sh:
                raise Step2ASafeError(f"ERR_PRECHECK_RFAM_FILE_SHA_MISMATCH_{fname}", stage="PRECHECK")
            rfam_verified[fname] = obs_sh
        g1 = load_card6_gate1_pool_anchors(gate1_path, expected_gate1_sha)
    except Step2ASafeError:
        raise
    except (OSError, ValueError, KeyError, UnicodeDecodeError) as e:
        raise Step2ASafeError("ERR_PRECHECK_IO_OR_FORMAT", stage="PRECHECK") from e
    return {
        "gate1_anchors": g1,
        "rfam_dir": str(rfam_dir),
        "rfam_cm_path": str(rfam_dir / "Rfam.cm"),
        "rfam_files_verified_sha256": rfam_verified,
    }


# =============================================================================
# 1. GATE 1 POOL ANCHORS & STRICT PER-BATCH RECONCILIATION (CLOSING §270.4 #1–2)
# =============================================================================
def load_card6_gate1_pool_anchors(gate1_path: Path, expected_sha256: str) -> Dict[str, Any]:
    raw = gate1_path.read_bytes()
    if _sha256_bytes(raw) != expected_sha256.lower():
        raise Step2ASafeError("ERR_C6_GATE1_SHA_MISMATCH", stage="PRECHECK")
    obj = json.loads(raw.decode("utf-8", errors="strict"))
    if obj.get("schema") != "phase5_card6_gate1_full_window_result_v2" or obj.get("overall_pass") is not True:
        raise Step2ASafeError("ERR_C6_GATE1_NOT_VALID", stage="PRECHECK")
    t2 = obj["track2_ledger68_desc"]
    pool_ids: List[str] = list(t2["pre_quota_dedup_eligible_ids"])
    if len(pool_ids) != t2["pre_quota_dedup_eligible_count"] or len(pool_ids) != len(set(pool_ids)):
        raise Step2ASafeError("ERR_C6_GATE1_POOL_IDS_INCONSISTENT", stage="PRECHECK")
    by_id = {r["pdb_id"]: r for r in obj["per_entry_audit"]}
    rev_map = obj["pass1_audit"]["revision_bindings"]
    anchors_by_id: Dict[str, Dict[str, Any]] = {}
    for cid in pool_ids:
        r = by_id[cid]
        if r["track2_final_disposition"] != "QUALIFIED_FULL_FRAME_POOL":
            raise Step2ASafeError(f"ERR_C6_GATE1_ROW_NOT_QUALIFIED_{cid}", stage="PRECHECK")
        if r["total_ba1_len"] > 2000 or r["max_rna_len"] < 25:
            raise Step2ASafeError(f"ERR_C6_GATE1_HARD_CAP_VIOLATION_{cid}", stage="PRECHECK")
        anchors_by_id[cid] = {
            "pdb_id": cid,
            "initial_release_utc": r["initial_release_utc"],
            "release_day_utc": r["release_day_utc"],
            "revision_binding": list(rev_map[cid]),
            "ba1_proof_mode": r["ba1_proof_mode"],
            "ba1_proof_digest_sha256": r["ba1_proof_digest_sha256"],
            "ba1_copy_vector": dict(r["ba1_copy_vector"]),
            "n_prot_entities_pos": int(r["n_prot_entities_pos"]),
            "n_rna_entities_pos": int(r["n_rna_entities_pos"]),
            "total_ba1_chains": int(r["total_ba1_chains"]),
            "perm_budget": int(r["perm_budget"]),
            "total_ba1_len": int(r["total_ba1_len"]),
            "max_rna_len": int(r["max_rna_len"]),
            "composition_sig_sha256": r["composition_sig_sha256"],
            "prior_contact_primary_tier": r["prior_contact_primary_tier"],
        }
    return {"gate1_sha256": expected_sha256.lower(), "pool_ids": pool_ids, "anchors_by_id": anchors_by_id}


def reconcile_single_entry_strict(
    ent: Dict[str, Any],
    cid: str,
    anc: Dict[str, Any],
    *,
    g2v4: Any,
    g1v2: Any,
) -> Dict[str, Any]:
    """Full structural container + exact Gate 1 P2 proof & `ba1_proof_digest_sha256` verification (§270.4 #1!)."""
    if type(ent) is not dict or g2v4.normalize_pdb_id(ent.get("rcsb_id")) != cid:
        raise Step2ASafeError("ERR_GATE2_ENTRY_ID_MISMATCH", stage="FETCH_RECONCILE")
    cids = ent.get("rcsb_entry_container_identifiers")
    if type(cids) is not dict or g2v4.normalize_pdb_id(cids.get("entry_id")) != cid:
        raise Step2ASafeError("ERR_GATE2_CONTAINER_ID_MISMATCH", stage="FETCH_RECONCILE")

    acc = ent.get("rcsb_accession_info")
    st_obj = ent.get("pdbx_database_status")
    if type(acc) is not dict or (st_obj is not None and type(st_obj) is not dict):
        raise Step2ASafeError(f"ERR_GATE2_BAD_ACCESSION_OR_STATUS_{cid}", stage="FETCH_RECONCILE")
    obs_rev = [
        st_obj.get("status_code") if st_obj is not None else None,
        acc.get("initial_release_date"), acc.get("revision_date"),
        acc.get("major_revision"), acc.get("minor_revision"),
    ]
    if obs_rev != anc["revision_binding"]:
        raise Step2ASafeError(f"ERR_GATE2_REVISION_DRIFT_{cid}", stage="FETCH_RECONCILE")

    # Strict container & non-whitespace uniqueness checks BEFORE any dict conversion (§270.4 #1!)
    c_asm_ids = cids.get("assembly_ids")
    c_pe_ids = cids.get("polymer_entity_ids")
    asms = ent.get("assemblies")
    pes = ent.get("polymer_entities")
    if type(c_asm_ids) is not list or type(asms) is not list or type(c_pe_ids) is not list or type(pes) is not list:
        raise Step2ASafeError(f"ERR_GATE2_MISSING_CONTAINER_LIST_{cid}", stage="FETCH_RECONCILE")
    if any(not _is_clean_nonws_id(a) for a in c_asm_ids) or len(c_asm_ids) != len(set(c_asm_ids)):
        raise Step2ASafeError(f"ERR_GATE2_BAD_OR_DUP_CONTAINER_ASM_ID_{cid}", stage="FETCH_RECONCILE")
    asm_actual: List[str] = []
    for a in asms:
        if type(a) is not dict or type(a.get("rcsb_assembly_container_identifiers")) is not dict:
            raise Step2ASafeError(f"ERR_GATE2_MALFORMED_ASSEMBLY_OBJ_{cid}", stage="FETCH_RECONCILE")
        asm_actual.append(a["rcsb_assembly_container_identifiers"].get("assembly_id"))
    if any(not _is_clean_nonws_id(a) for a in asm_actual) or len(asm_actual) != len(set(asm_actual)) or set(asm_actual) != set(c_asm_ids):
        raise Step2ASafeError(f"ERR_GATE2_ASSEMBLY_LIST_MISMATCH_{cid}", stage="FETCH_RECONCILE")
    if "1" not in c_asm_ids:
        raise Step2ASafeError(f"ERR_GATE2_MISSING_BA1_{cid}", stage="FETCH_RECONCILE")

    if any(not _is_clean_nonws_id(e) for e in c_pe_ids) or len(c_pe_ids) != len(set(c_pe_ids)):
        raise Step2ASafeError(f"ERR_GATE2_BAD_OR_DUP_CONTAINER_ENTITY_ID_{cid}", stage="FETCH_RECONCILE")
    pe_actual: List[str] = []
    for pe in pes:
        if type(pe) is not dict or type(pe.get("rcsb_polymer_entity_container_identifiers")) is not dict:
            raise Step2ASafeError(f"ERR_GATE2_MALFORMED_ENTITY_OBJ_{cid}", stage="FETCH_RECONCILE")
        pe_actual.append(pe["rcsb_polymer_entity_container_identifiers"].get("entity_id"))
    if any(not _is_clean_nonws_id(e) for e in pe_actual) or len(pe_actual) != len(set(pe_actual)) or set(pe_actual) != set(c_pe_ids):
        raise Step2ASafeError(f"ERR_GATE2_ENTITY_LIST_MISMATCH_{cid}", stage="FETCH_RECONCILE")

    all_asyms: List[str] = []
    for pe in pes:
        al = pe["rcsb_polymer_entity_container_identifiers"].get("asym_ids")
        if type(al) is not list or len(al) == 0 or any(not _is_clean_nonws_id(a) for a in al) or len(al) != len(set(al)):
            raise Step2ASafeError(f"ERR_GATE2_BAD_OR_DUP_ASYM_IDS_{cid}", stage="FETCH_RECONCILE")
        all_asyms.extend(al)
    if len(all_asyms) != len(set(all_asyms)):
        raise Step2ASafeError(f"ERR_GATE2_SHARED_ASYM_ACROSS_ENTITIES_{cid}", stage="FETCH_RECONCILE")

    # Strict non-negative int check on ALL 6 assembly counts BEFORE any arithmetic (§270.4 #1!)
    asm1 = [a for a in asms if a["rcsb_assembly_container_identifiers"]["assembly_id"] == "1"][0]
    ainfo = asm1.get("rcsb_assembly_info")
    if type(ainfo) is not dict:
        raise Step2ASafeError(f"ERR_GATE2_MISSING_ASSEMBLY_INFO_{cid}", stage="FETCH_RECONCILE")
    req6 = (
        "polymer_entity_count", "polymer_entity_instance_count",
        "polymer_entity_instance_count_protein", "polymer_entity_instance_count_RNA",
        "polymer_entity_instance_count_DNA", "polymer_entity_instance_count_nucleic_acid_hybrid",
    )
    if any(type(ainfo.get(k)) is not int or ainfo[k] < 0 for k in req6):
        raise Step2ASafeError(f"ERR_GATE2_NONINT_OR_NULL_BA1_COUNTS_{cid}", stage="FETCH_RECONCILE")
    c_ent = ainfo["polymer_entity_count"]
    c_tot = ainfo["polymer_entity_instance_count"]
    c_p = ainfo["polymer_entity_instance_count_protein"]
    c_r = ainfo["polymer_entity_instance_count_RNA"]
    c_dna = ainfo["polymer_entity_instance_count_DNA"]
    c_hyb = ainfo["polymer_entity_instance_count_nucleic_acid_hybrid"]
    if c_dna != 0 or c_hyb != 0 or (c_p + c_r) != c_tot or c_tot != anc["total_ba1_chains"]:
        raise Step2ASafeError(f"ERR_GATE2_BA1_COUNTS_MISMATCH_{cid}", stage="FETCH_RECONCILE")

    # Rebuild canonical entity table sorted by original rcsb_entity_id (exact Gate 1 v2 layout!)
    ent_canon_g1: List[Dict[str, Any]] = []
    for pe in sorted(pes, key=lambda x: x["rcsb_polymer_entity_container_identifiers"]["entity_id"]):
        eid = pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]
        ep = pe.get("entity_poly")
        if type(ep) is not dict:
            raise Step2ASafeError(f"ERR_GATE2_MISSING_ENTITY_POLY_{cid}_{eid}", stage="FETCH_RECONCILE")
        pt = ep.get("type")
        if pt == "polypeptide(L)":
            norm_pt = "proteinChain"; allowed_alph = g2v4.ALLOWED_CANONICAL_AA
        elif pt == "polyribonucleotide":
            norm_pt = "rnaSequence"; allowed_alph = g2v4.ALLOWED_CANONICAL_RNA
        else:
            raise Step2ASafeError(f"ERR_GATE2_FORBIDDEN_POLY_TYPE_{cid}_{eid}", stage="FETCH_RECONCILE")
        full_clean = g2v4.strip_ascii_ws_upper(ep.get("pdbx_seq_one_letter_code"))
        can_clean = g2v4.strip_ascii_ws_upper(ep.get("pdbx_seq_one_letter_code_can"))
        if full_clean is None or can_clean is None or full_clean != can_clean or not set(can_clean).issubset(allowed_alph):
            raise Step2ASafeError(f"ERR_GATE2_NONCANONICAL_OR_MISSING_SEQ_{cid}_{eid}", stage="FETCH_RECONCILE")
        ent_canon_g1.append({
            "entity_id": eid,
            "norm_poly_type": norm_pt,
            "can_clean": can_clean,
            "can_len": len(can_clean),
            "can_seq_sha256": hashlib.sha256(can_clean.encode("utf-8")).hexdigest(),
        })

    # Re-run exact Gate 1 v2 P2 solver & verify ba1_proof_digest_sha256 (catches same-type entity swaps! §270.4 #1)
    re_proof = g1v2.solve_card6_pure_count_ba1_exact(ent_canon_g1, c_ent=c_ent, c_tot=c_tot, c_p=c_p, c_r=c_r)
    if (
        not re_proof.get("proven")
        or re_proof["status"] != anc["ba1_proof_mode"]
        or re_proof["copy_vector"] != anc["ba1_copy_vector"]
        or re_proof["ba1_proof_digest_sha256"] != anc["ba1_proof_digest_sha256"]
    ):
        raise Step2ASafeError(f"ERR_GATE2_BA1_PROOF_OR_ENTITY_IDENTITY_MISMATCH_{cid}", stage="FETCH_RECONCILE")

    cvec = re_proof["copy_vector"]
    parsed_ents: List[Dict[str, Any]] = []
    collapsed: Dict[Tuple[str, str], int] = defaultdict(int)
    n_p_pos = n_r_pos = 0
    for e in ent_canon_g1:
        copies = int(cvec[e["entity_id"]])
        if copies == 0:
            continue
        if e["norm_poly_type"] == "proteinChain":
            n_p_pos += 1
        else:
            n_r_pos += 1
        collapsed[(e["norm_poly_type"], e["can_seq_sha256"])] += copies
        parsed_ents.append({
            "rcsb_entity_id": e["entity_id"],
            "norm_poly_type": e["norm_poly_type"],
            "ba1_copies": copies,
            "seq_len": e["can_len"],
            "canonical_seq": e["can_clean"],
            "canonical_seq_sha256": e["can_seq_sha256"],
        })

    if n_p_pos != anc["n_prot_entities_pos"] or n_r_pos != anc["n_rna_entities_pos"]:
        raise Step2ASafeError(f"ERR_GATE2_POS_ENTITY_COUNTS_MISMATCH_{cid}", stage="FETCH_RECONCILE")
    pb = 1
    for cq in collapsed.values():
        pb *= math.factorial(cq)
    if pb != anc["perm_budget"] or pb > 120:
        raise Step2ASafeError(f"ERR_GATE2_PERM_BUDGET_MISMATCH_{cid}", stage="FETCH_RECONCILE")

    parsed_ents.sort(key=lambda x: (0 if x["norm_poly_type"] == "proteinChain" else 1, x["rcsb_entity_id"]))
    for l_idx, x in enumerate(parsed_ents, start=1):
        x["local_entity_idx"] = l_idx

    obs_sig, obs_len = g2v4.compute_complex_comp_sig_and_len(parsed_ents)
    if obs_sig != anc["composition_sig_sha256"] or obs_len != anc["total_ba1_len"] or obs_len > 2000:
        raise Step2ASafeError(f"ERR_GATE2_COMP_SIG_OR_LEN_MISMATCH_{cid}", stage="FETCH_RECONCILE")
    obs_max_rna = max(x["seq_len"] for x in parsed_ents if x["norm_poly_type"] == "rnaSequence")
    if obs_max_rna != anc["max_rna_len"] or obs_max_rna < 25:
        raise Step2ASafeError(f"ERR_GATE2_MAX_RNA_LEN_MISMATCH_{cid}", stage="FETCH_RECONCILE")

    return {
        "pdb_id": cid,
        "initial_release_utc": anc["initial_release_utc"],
        "release_day_utc": anc["release_day_utc"],
        "revision_binding": obs_rev,
        "ba1_proof_mode": anc["ba1_proof_mode"],
        "ba1_proof_digest_sha256": anc["ba1_proof_digest_sha256"],
        "ba1_total_instances": c_tot,
        "ba1_protein_instances": c_p,
        "ba1_rna_instances": c_r,
        "total_ba1_len": obs_len,
        "max_rna_len": obs_max_rna,
        "perm_budget": pb,
        "composition_sig_sha256": obs_sig,
        "prior_contact_primary_tier": anc["prior_contact_primary_tier"],
        "entities": parsed_ents,
    }


def fetch_and_reconcile_pool_per_batch(
    *,
    g2v4: Any,
    g1v2: Any,
    conn_factory: Callable[..., Any],
    env: Dict[str, str],
    pool_ids: Sequence[str],
    anchors_by_id: Dict[str, Dict[str, Any]],
    batch_logs_out: List[Dict[str, Any]],
    batch_size: int = CARD6_GQL_BATCH_SIZE,
    total_budget_s: float = 180.0,
    clock_fn: Callable[[], float] = time.monotonic,
    wall_utc_fn: Optional[Callable[[], str]] = None,
    arm_os_hard_watchdog: bool = True,
    raw_sha_fn: Optional[Callable[[bytes], str]] = None,
) -> List[Dict[str, Any]]:
    """Per-batch fail-fast fetch + immediate batch reconciliation + exact sent-byte logging (§270.4 #2, §274.2!)."""
    if wall_utc_fn is None:
        wall_utc_fn = g2v4._default_now_utc
    sha_fn = raw_sha_fn or _sha256_bytes
    try:
        g2v4.validate_proxy_environment(env)
    except g2v4.Gate2SafeError as e:
        raise Step2ASafeError(e.code, stage="PROXY_CHECK") from e

    deadline = clock_fn() + total_budget_s
    old_handler = None
    if arm_os_hard_watchdog:
        # Raise g2v4.Gate2SafeError so g2v4._execute_single_blind_post L843 catches & attaches
        # exact write_started/post_sent/bytes_read/http_status before re-raising (§272.3 #2!).
        def _abort(_s: int, _f: Any) -> None:
            raise g2v4.Gate2SafeError("ERR_WALLCLOCK_HARD_ABORT")
        old_handler = signal.signal(signal.SIGALRM, _abort)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, float(total_budget_s)))

    reconciled_by_id: Dict[str, Dict[str, Any]] = {}
    try:
        for b_idx, b0 in enumerate(range(0, len(pool_ids), batch_size)):
            batch = list(pool_ids[b0 : b0 + batch_size])
            req_payload = {"query": g2v4.FROZEN_GATE2_BLIND12_QUERY, "variables": {"ids": batch}}
            req_bytes = json.dumps(req_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            req_sha = _sha256_bytes(req_bytes)
            brow: Dict[str, Any] = {
                "batch_idx": b_idx, "count": len(batch), "req_bytes_len": len(req_bytes),
                "req_sha256": req_sha, "attempt_utc": wall_utc_fn(),
                "write_started": False, "post_sent": False, "post_sent_utc": None,
                "http_status": None, "raw_bytes_len": 0, "raw_sha256": None,
                "response_parsed_ok": False, "reconciled_ok": False, "error_code": "OK",
            }
            batch_logs_out.append(brow)
            try:
                st, raw_bytes, p_sent, p_utc = g2v4._execute_single_blind_post(
                    conn_factory, req_bytes, deadline, clock_fn, wall_utc_fn
                )
            except g2v4.Gate2SafeError as e:
                brow["write_started"] = bool(getattr(e, "write_started", False))
                brow["post_sent"] = bool(getattr(e, "post_sent", False))
                brow["post_sent_utc"] = getattr(e, "post_sent_utc", None)
                brow["http_status"] = getattr(e, "http_status", None)
                brow["raw_bytes_len"] = int(getattr(e, "bytes_read", 0))
                brow["error_code"] = e.code
                raise Step2ASafeError(e.code, stage="FETCH_TRANSPORT") from e

            # Record transport receipt IMMEDIATELY before parsing or reconciliation!
            brow["write_started"] = True
            brow["post_sent"] = bool(p_sent)
            brow["post_sent_utc"] = p_utc
            brow["http_status"] = int(st)
            brow["raw_bytes_len"] = len(raw_bytes)
            brow["raw_sha256"] = sha_fn(raw_bytes)

            try:
                parsed = g2v4.strict_json_loads(raw_bytes)
                g2v4.validate_strict_schema(parsed, g2v4.RAW_BLIND12_SCHEMA)
            except g2v4.Gate2SafeError as e:
                brow["error_code"] = e.code
                raise Step2ASafeError(e.code, stage="FETCH_PARSE") from e
            except (ValueError, RecursionError) as e:
                code = "ERR_GATE2_PARSE_RECURSION" if isinstance(e, RecursionError) else "ERR_GATE2_PARSE_VALUE"
                brow["error_code"] = code
                raise Step2ASafeError(code, stage="FETCH_PARSE") from e
            brow["response_parsed_ok"] = True

            # Reconcile THIS batch immediately before issuing next batch (§270.4 #2!)
            try:
                entries = parsed["data"]["entries"]
                got_ids = [g2v4.normalize_pdb_id(e["rcsb_id"]) for e in entries]
                if len(got_ids) != len(batch) or len(set(got_ids)) != len(got_ids) or set(got_ids) != set(batch):
                    raise Step2ASafeError("ERR_GATE2_BATCH_1TO1_MISMATCH", stage="FETCH_RECONCILE")
                for ent, cid in zip(entries, got_ids):
                    if cid in reconciled_by_id:
                        raise Step2ASafeError("ERR_GATE2_DUP_ID_ACROSS_BATCHES", stage="FETCH_RECONCILE")
                    reconciled_by_id[cid] = reconcile_single_entry_strict(ent, cid, anchors_by_id[cid], g2v4=g2v4, g1v2=g1v2)
            except g2v4.Gate2SafeError as e:
                brow["error_code"] = e.code
                raise Step2ASafeError(e.code, stage="FETCH_RECONCILE") from e
            except Step2ASafeError as e:
                brow["error_code"] = e.code
                raise
            brow["reconciled_ok"] = True
    except g2v4.Gate2SafeError as e:
        # Full-loop watchdog guard (§274.2): catches SIGALRM (g2v4.Gate2SafeError) anywhere in the
        # fetch loop (e.g., raw_sha256 or between batches) without corrupting already-reconciled batches!
        if batch_logs_out and (batch_logs_out[-1]["reconciled_ok"] is False) and (batch_logs_out[-1]["error_code"] == "OK"):
            batch_logs_out[-1]["error_code"] = e.code
        raise Step2ASafeError(e.code, stage="FETCH_WATCHDOG") from e
    finally:
        if arm_os_hard_watchdog:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)

    return [reconciled_by_id[cid] for cid in pool_ids]


# =============================================================================
# 2. MMSEQS2 STRICT PARSER (PRE-LOCK E2 EXACT + SELF-HIT PROOF, §270.4 #3)
# =============================================================================
def parse_card6_mmseqs_tsv_strict(
    tsv_text: str,
    *,
    unique_seq_by_uid: Dict[str, str],
    unique_sha_by_uid: Dict[str, str],
    entity_to_uid: Dict[str, str],
    mmseqs_sha256: str,
    query_fa_sha256: str,
) -> Dict[str, Any]:
    """Parses & validates MMseqs2 TSV with:
    1. Exact Pre-Lock v1.0 §1.3 / Errata v1.1 E2 rule: `fident >= 0.30` AND exact bidirectional
       coverage `>= 1/2 (50%)` (NO undocumented extra `E <= 1e-3` filter!);
    2. Strict row validation (finite `fident in [0,1]`, exact `qlen/tlen == len(seq)`, valid 1-based
       coords, finite `evalue >= 0.0`, finite `bits`);
    3. Mandatory verified full-length self-hit `(u, u)` for EVERY unique protein `u` so an empty TSV
       or truncated search can NEVER pass as `search_completed_ok = True` (§270.4 #3!)."""
    if not unique_seq_by_uid or not entity_to_uid:
        raise Step2ASafeError("ERR_MMSEQS_EMPTY_QUERY_SET", stage="MMSEQS_PARSE")
    best_dir: Dict[Tuple[str, str], Dict[str, Any]] = {}
    n_raw_rows = 0
    for line in tsv_text.splitlines():
        if not line.strip():
            continue
        n_raw_rows += 1
        parts = line.split("\t")
        if len(parts) != 12:
            raise Step2ASafeError("ERR_MMSEQS_TSV_FORMAT", stage="MMSEQS_PARSE")
        q, t = parts[0], parts[1]
        if q not in unique_seq_by_uid or t not in unique_seq_by_uid:
            raise Step2ASafeError("ERR_MMSEQS_UNKNOWN_ID", stage="MMSEQS_PARSE")
        try:
            fident = float(parts[2])
            alnlen = int(parts[3])
            qstart, qend, qlen = int(parts[4]), int(parts[5]), int(parts[6])
            tstart, tend, tlen = int(parts[7]), int(parts[8]), int(parts[9])
            evalue, bits = float(parts[10]), float(parts[11])
        except ValueError as e:
            raise Step2ASafeError("ERR_MMSEQS_NONNUMERIC_FIELD", stage="MMSEQS_PARSE") from e
        if (not math.isfinite(fident)) or fident < 0.0 or fident > 1.0:
            raise Step2ASafeError("ERR_MMSEQS_BAD_FIDENT", stage="MMSEQS_PARSE")
        if (not math.isfinite(evalue)) or evalue < 0.0 or (not math.isfinite(bits)):
            raise Step2ASafeError("ERR_MMSEQS_BAD_EVALUE_OR_BITS", stage="MMSEQS_PARSE")
        if qlen != len(unique_seq_by_uid[q]) or tlen != len(unique_seq_by_uid[t]):
            raise Step2ASafeError("ERR_MMSEQS_LEN_MISMATCH", stage="MMSEQS_PARSE")
        if not (1 <= qstart <= qend <= qlen) or not (1 <= tstart <= tend <= tlen):
            raise Step2ASafeError("ERR_MMSEQS_BAD_COORDS", stage="MMSEQS_PARSE")
        qspan, tspan = (qend - qstart + 1), (tend - tstart + 1)
        if alnlen < max(qspan, tspan):
            raise Step2ASafeError("ERR_MMSEQS_BAD_ALNLEN", stage="MMSEQS_PARSE")

        qcov_ok = (qspan * CARD6_PROT_MIN_COV_DEN >= qlen * CARD6_PROT_MIN_COV_NUM)
        tcov_ok = (tspan * CARD6_PROT_MIN_COV_DEN >= tlen * CARD6_PROT_MIN_COV_NUM)
        # Pre-Lock v1.0 §1.3 / Errata v1.1 E2 verbatim: >=30% identity AND >=50% bidir coverage!
        qual = (fident >= CARD6_PROT_MIN_FIDENT) and qcov_ok and tcov_ok
        rank_key = (-bits, evalue, -fident, qstart, qend, tstart, tend)
        cur = best_dir.get((q, t))
        if cur is None or rank_key < cur["_rank_key"]:
            best_dir[(q, t)] = {
                "_rank_key": rank_key, "fident": round(fident, 8), "alnlen": alnlen,
                "qstart": qstart, "qend": qend, "qlen": qlen,
                "tstart": tstart, "tend": tend, "tlen": tlen,
                "qcov": round(qspan / qlen, 8), "tcov": round(tspan / tlen, 8),
                "evalue": evalue, "bits": bits, "qualifies": bool(qual),
            }
    for v in best_dir.values():
        v.pop("_rank_key", None)

    # Mandatory complete self-hit proof across 100% of unique proteins (blocks empty/truncated TSV!)
    n_self_ok = 0
    for uid, seq in sorted(unique_seq_by_uid.items()):
        sh = best_dir.get((uid, uid))
        L = len(seq)
        if sh is None:
            raise Step2ASafeError(f"ERR_MMSEQS_MISSING_SELF_HIT_{uid}_L{L}", stage="MMSEQS_PARSE")
        if (
            sh["qualifies"] is not True
            or sh["fident"] < 0.999999
            or sh["qstart"] != 1 or sh["qend"] != L
            or sh["tstart"] != 1 or sh["tend"] != L
        ):
            raise Step2ASafeError(
                f"ERR_MMSEQS_INCOMPLETE_SELF_HIT_{uid}_L{L}_Q{sh['qstart']}_{sh['qend']}_T{sh['tstart']}_{sh['tend']}",
                stage="MMSEQS_PARSE",
            )
        n_self_ok += 1

    n_nonself_total = sum(1 for (q, t) in best_dir.keys() if q != t)
    n_qual_non_self = sum(1 for (q, t), v in best_dir.items() if q != t and v["qualifies"])
    return {
        "search_completed_ok": True,
        "mmseqs_sha256": mmseqs_sha256.lower(),
        "query_fa_sha256": query_fa_sha256,
        "tsv_sha256": _sha256_bytes(tsv_text.encode("utf-8")),
        "n_raw_tsv_rows": n_raw_rows,
        "n_entity_keys": len(entity_to_uid),
        "n_unique_proteins": len(unique_seq_by_uid),
        "n_unique_self_hits_verified": n_self_ok,
        "all_unique_self_hits_verified": (n_self_ok == len(unique_seq_by_uid)),
        "n_nonself_directed_hits_total": n_nonself_total,
        "n_qualifying_nonself_directed_hits": n_qual_non_self,
        "entity_to_unique_prot_id": entity_to_uid,
        "unique_prot_seq_sha256": unique_sha_by_uid,
        "unique_pair_directed_hits": best_dir,
    }


def run_card6_mmseqs2_prot_edges_v2(
    prot_seqs_by_ek: Dict[str, str],
    *,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    expected_sha: str = PINNED_MMSEQS_SHA256,
) -> Dict[str, Any]:
    """Fixed-version/parameter MMseqs2 all-vs-all ungapped-prefilter returned-hit graph (`--prefilter-mode 1
    --min-ungapped-score 1 -e 1e9 --max-seqs 1000 --mask 0 --comp-bias-corr 0`), evaluated by E2
    post-search edge rules (`fident >= 0.30`, bidir cov `>= 1/2`, no `E <= 1e-3` post-filter).
    `--prefilter-mode 1 --min-ungapped-score 1` bypasses the 10-aa spaced k-mer prefilter so short
    peptides (`L <= 9 aa`) are never silently dropped (closing Live Attempt #1 `604d0228`), while
    preventing zero-score `qstart=0/tstart=0` sentinel rows emitted by `--prefilter-mode 2`."""
    try:
        if _sha256_file(mmseqs_bin) != expected_sha.lower():
            raise Step2ASafeError("ERR_MMSEQS_SHA_MISMATCH", stage="MMSEQS_RUN")
    except OSError as e:
        raise Step2ASafeError("ERR_MMSEQS_BIN_IO_FAILED", stage="MMSEQS_RUN") from e
    unique_seq_by_uid: Dict[str, str] = {}
    unique_sha_by_uid: Dict[str, str] = {}
    entity_to_uid: Dict[str, str] = {}
    for ek in sorted(prot_seqs_by_ek.keys()):
        seq = prot_seqs_by_ek[ek]
        full_sha = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        uid = "PSEQ_" + full_sha[:16]
        unique_seq_by_uid[uid] = seq
        unique_sha_by_uid[uid] = full_sha
        entity_to_uid[ek] = uid

    td: Optional[Path] = None
    try:
        td = Path(tempfile.mkdtemp(prefix="c6_g2v5_mmseqs_"))
        fa_txt = "".join(f">{u}\n{unique_seq_by_uid[u]}\n" for u in sorted(unique_seq_by_uid.keys()))
        fa = td / "unique_prots.fa"
        fa.write_text(fa_txt, encoding="utf-8")
        out_tsv = td / "res.tsv"
        tmp_sub = td / "tmp"; tmp_sub.mkdir()
        cmd = [
            str(mmseqs_bin), "easy-search", str(fa), str(fa), str(out_tsv), str(tmp_sub),
            "--threads", "1", "--prefilter-mode", "1", "--min-ungapped-score", "1",
            "-e", "1e9", "--max-seqs", "1000", "--mask", "0", "--comp-bias-corr", "0",
            "--format-output", "query,target,fident,alnlen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not out_tsv.is_file():
            raise Step2ASafeError("ERR_MMSEQS_EXECUTION_FAILED", stage="MMSEQS_RUN")
        tsv_txt = out_tsv.read_text(encoding="utf-8")
    except Step2ASafeError:
        raise
    except (OSError, UnicodeDecodeError) as e:
        raise Step2ASafeError("ERR_MMSEQS_SUBPROC_OR_IO_FAILED", stage="MMSEQS_RUN") from e
    finally:
        if td is not None:
            shutil.rmtree(td, ignore_errors=True)
    return parse_card6_mmseqs_tsv_strict(
        tsv_txt,
        unique_seq_by_uid=unique_seq_by_uid,
        unique_sha_by_uid=unique_sha_by_uid,
        entity_to_uid=entity_to_uid,
        mmseqs_sha256=expected_sha,
        query_fa_sha256=_sha256_bytes(fa_txt.encode("utf-8")),
    )


def parse_card6_cmscan_rfam_e1e5_strict(
    tbl_text: Optional[str],
    cmscan_stdout_text: Optional[str],
    expected_query_lens: Dict[str, int],
    *,
    cmscan_exit_code: int,
    query_seq_sha256_by_id: Dict[str, str],
    max_evalue: float = CARD6_RFAM_MAX_EVALUE,
) -> Dict[str, Dict[str, Any]]:
    if type(cmscan_exit_code) is not int or cmscan_exit_code != 0 or not tbl_text or not tbl_text.strip():
        raise Step2ASafeError("ERR_CMSCAN_INCOMPLETE_OR_FAILED", stage="CMSCAN_PARSE")
    if not expected_query_lens or set(query_seq_sha256_by_id.keys()) != set(expected_query_lens.keys()):
        raise Step2ASafeError("ERR_CMSCAN_QUERY_KEYSET_MISMATCH", stage="CMSCAN_PARSE")
    for q_sha in query_seq_sha256_by_id.values():
        if type(q_sha) is not str or not _RE_SHA256_HEX.fullmatch(q_sha):
            raise Step2ASafeError("ERR_CMSCAN_BAD_QUERY_SHA", stage="CMSCAN_PARSE")

    if not cmscan_stdout_text or not cmscan_stdout_text.strip():
        raise Step2ASafeError("ERR_CMSCAN_MISSING_STDOUT", stage="CMSCAN_PARSE")
    stdout_ne = [ln.strip() for ln in cmscan_stdout_text.splitlines() if ln.strip()]
    if [i for i, ln in enumerate(stdout_ne) if ln == "[ok]"] != [len(stdout_ne) - 1]:
        raise Step2ASafeError("ERR_CMSCAN_STDOUT_MISSING_TERMINAL_OK", stage="CMSCAN_PARSE")
    exec_q: Dict[str, int] = {}
    for ln in stdout_ne:
        m = _RE_CMSCAN_QUERY.match(ln)
        if m:
            qid, ql = m.group(1), int(m.group(2))
            if qid in exec_q:
                raise Step2ASafeError("ERR_CMSCAN_DUP_QUERY_STDOUT", stage="CMSCAN_PARSE")
            exec_q[qid] = ql
    if exec_q != expected_query_lens:
        raise Step2ASafeError("ERR_CMSCAN_STDOUT_QUERY_LENS_MISMATCH", stage="CMSCAN_PARSE")

    tbl_ne = [ln.strip() for ln in tbl_text.splitlines() if ln.strip()]
    if [i for i, ln in enumerate(tbl_ne) if ln == "# [ok]"] != [len(tbl_ne) - 1]:
        raise Step2ASafeError("ERR_CMSCAN_TBLOUT_MISSING_OR_MISPLACED_OK", stage="CMSCAN_PARSE")

    q_set = set(expected_query_lens.keys())
    hits_by_q: Dict[str, Dict[str, float]] = {q: {} for q in expected_query_lens}
    for s in tbl_ne[:-1]:
        if s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) < 18:
            raise Step2ASafeError("ERR_CMSCAN_TBLOUT_MALFORMED_ROW", stage="CMSCAN_PARSE")
        acc, qname, inc = toks[1], toks[2], toks[16]
        if not _RE_RFAM_ACC.fullmatch(acc) or inc not in ("!", "?"):
            raise Step2ASafeError("ERR_CMSCAN_INVALID_ROW_TOKENS", stage="CMSCAN_PARSE")
        try:
            sc_f, ev_f = float(toks[14]), float(toks[15])
        except ValueError as e:
            raise Step2ASafeError("ERR_CMSCAN_NONNUMERIC_SCORE_OR_EVALUE", stage="CMSCAN_PARSE") from e
        if (not math.isfinite(sc_f)) or (not math.isfinite(ev_f)) or ev_f < 0.0:
            raise Step2ASafeError("ERR_CMSCAN_INVALID_SCORE_OR_EVALUE", stage="CMSCAN_PARSE")
        if qname not in q_set:
            raise Step2ASafeError("ERR_CMSCAN_UNEXPECTED_QUERY_ID", stage="CMSCAN_PARSE")
        if ev_f <= max_evalue:
            prev = hits_by_q[qname].get(acc)
            if prev is None or ev_f < prev:
                hits_by_q[qname][acc] = ev_f

    return {
        q: {
            "status": "RFAM_HIT_NONEMPTY" if hits_by_q[q] else "RFAM_CONFIRMED_ZERO_HITS",
            "rfam_accessions": sorted(hits_by_q[q].keys()),
            "best_evalue_by_acc": {k: hits_by_q[q][k] for k in sorted(hits_by_q[q].keys())},
            "stdout_query_len_verified": expected_query_lens[q],
            "query_seq_sha256": query_seq_sha256_by_id[q],
        }
        for q in expected_query_lens
    }


def run_card6_cmscan_dedup_rfam14_9_v2(
    rna_seqs_by_ek: Dict[str, str],
    *,
    rfam_cm_path: Path,
    rfam_files_verified_sha256: Dict[str, str],
    cmscan_bin: Path = PINNED_CMSCAN_BIN,
    expected_cmscan_sha: str = PINNED_CMSCAN_SHA256,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    unique_seq: Dict[str, str] = {}
    unique_len: Dict[str, int] = {}
    unique_sha: Dict[str, str] = {}
    ek_to_uid: Dict[str, str] = {}
    for ek in sorted(rna_seqs_by_ek.keys()):
        seq = rna_seqs_by_ek[ek]
        sh = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        uid = "RSEQ_" + sh[:16]
        unique_seq[uid] = seq; unique_len[uid] = len(seq); unique_sha[uid] = sh
        ek_to_uid[ek] = uid

    td: Optional[Path] = None
    try:
        td = Path(tempfile.mkdtemp(prefix="c6_g2v3_cmscan_"))
        q_fa = td / "unique_rnas.fa"
        q_txt = "".join(f">{u}\n{unique_seq[u]}\n" for u in sorted(unique_seq.keys()))
        q_fa.write_text(q_txt, encoding="utf-8")
        tbl_p = td / "cmscan.tblout"
        cmd = [
            str(cmscan_bin), "--rfam", "--nohmmonly", "--cpu", "1",
            "-E", "1e-5", "--incE", "1e-5", "--tblout", str(tbl_p),
            str(rfam_cm_path), str(q_fa),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        tbl_txt = tbl_p.read_text(encoding="utf-8") if tbl_p.is_file() else ""
        stdout_txt = p.stdout
        rc_val = p.returncode
    except Step2ASafeError:
        raise
    except (OSError, UnicodeDecodeError) as e:
        raise Step2ASafeError("ERR_CMSCAN_SUBPROC_OR_IO_FAILED", stage="CMSCAN_RUN") from e
    finally:
        if td is not None:
            shutil.rmtree(td, ignore_errors=True)
    parsed_u = parse_card6_cmscan_rfam_e1e5_strict(
        tbl_txt, stdout_txt, unique_len, cmscan_exit_code=rc_val, query_seq_sha256_by_id=unique_sha,
    )
    by_ek = {ek: dict(parsed_u[uid]) for ek, uid in ek_to_uid.items()}
    meta = {
        "cmscan_sha256": expected_cmscan_sha.lower(),
        "rfam_files_verified_sha256": dict(rfam_files_verified_sha256),
        "n_unique_rnas": len(unique_seq),
        "n_hit_nonempty_rnas": sum(1 for v in parsed_u.values() if v["status"] == "RFAM_HIT_NONEMPTY"),
        "n_confirmed_zero_hit_rnas": sum(1 for v in parsed_u.values() if v["status"] == "RFAM_CONFIRMED_ZERO_HITS"),
        "query_fa_sha256": _sha256_bytes(q_txt.encode("utf-8")),
        "tblout_sha256": _sha256_bytes(tbl_txt.encode("utf-8")),
        "stdout_sha256": _sha256_bytes(stdout_txt.encode("utf-8")),
        "unique_rna_rfam_hits": {u: parsed_u[u]["rfam_accessions"] for u in sorted(parsed_u.keys()) if parsed_u[u]["rfam_accessions"]},
    }
    return by_ek, meta


def card6_rna_nw_edge_exact(g2v4: Any, seq1: str, seq2: str) -> Dict[str, Any]:
    l1, l2 = len(seq1), len(seq2)
    mn, mx = (l1, l2) if l1 <= l2 else (l2, l1)
    if mn * CARD6_RNA_MIN_LEN_RATIO_DEN < mx * CARD6_RNA_MIN_LEN_RATIO_NUM:
        return {"len_1": l1, "len_2": l2, "length_ratio": round(mn / mx, 8), "skipped_by_len_ratio_lt_070": True, "edge_qualifies": False}
    if seq1 == seq2:
        return {"len_1": l1, "len_2": l2, "length_ratio": 1.0, "exact_matches": l1, "aln_cols_with_gaps": l1, "identity_with_gaps": 1.0, "skipped_by_len_ratio_lt_070": False, "edge_qualifies": True}
    nw = g2v4.rna_global_nw_affine_exact(seq1, seq2)
    em, cols = int(nw["exact_matches"]), int(nw["aln_cols_with_gaps"])
    return {
        "len_1": l1, "len_2": l2, "length_ratio": round(mn / mx, 8),
        "exact_matches": em, "aln_cols_with_gaps": cols,
        "identity_with_gaps": round(em / cols, 8),
        "skipped_by_len_ratio_lt_070": False,
        "edge_qualifies": bool(em * CARD6_RNA_MIN_IDENT_DEN >= cols * CARD6_RNA_MIN_IDENT_NUM),
    }


def build_full_frame_graph_and_round_robin_quota_v2(
    *,
    g2v4: Any,
    pool_entries: Sequence[Dict[str, Any]],
    mmseqs_bundle: Dict[str, Any],
    rfam_by_rna_ek: Dict[str, Dict[str, Any]],
    n_cap: int = CARD6_N_CAP,
    per_cluster_cap: int = CARD6_PER_CLUSTER_CAP,
) -> Dict[str, Any]:
    if mmseqs_bundle.get("search_completed_ok") is not True or mmseqs_bundle.get("all_unique_self_hits_verified") is not True:
        raise Step2ASafeError("ERR_GRAPH_MMSEQS_NOT_VERIFIED_COMPLETE", stage="GRAPH_BUILD")
    ent_to_uid: Dict[str, str] = mmseqs_bundle["entity_to_unique_prot_id"]
    uid_to_sha: Dict[str, str] = mmseqs_bundle["unique_prot_seq_sha256"]
    uid_dir_hits: Dict[Tuple[str, str], Dict[str, Any]] = mmseqs_bundle["unique_pair_directed_hits"]

    # Re-verify every unique protein self-hit AND non-self summary parity right here (§270.4 #3)
    if not uid_to_sha or int(mmseqs_bundle.get("n_raw_tsv_rows", 0)) < len(uid_to_sha):
        raise Step2ASafeError("ERR_GRAPH_MMSEQS_EMPTY_OR_SHORT_TSV", stage="GRAPH_BUILD")
    for uid in uid_to_sha.keys():
        sh = uid_dir_hits.get((uid, uid))
        if sh is None or sh.get("qualifies") is not True:
            raise Step2ASafeError(f"ERR_GRAPH_MISSING_SELF_HIT_{uid}", stage="GRAPH_BUILD")
    obs_qual_nonself = sum(1 for (q, t), v in uid_dir_hits.items() if q != t and v.get("qualifies") is True)
    if obs_qual_nonself != mmseqs_bundle.get("n_qualifying_nonself_directed_hits"):
        raise Step2ASafeError("ERR_GRAPH_MMSEQS_NONSELF_COUNT_MISMATCH", stage="GRAPH_BUILD")

    prot_ek_set: Set[str] = set()
    rna_ek_set: Set[str] = set()
    for t in pool_entries:
        cid = t["pdb_id"]
        for e in t["entities"]:
            ek = f"{cid}|E{e['rcsb_entity_id']}"
            sh = e["canonical_seq_sha256"]
            if e["norm_poly_type"] == "proteinChain":
                prot_ek_set.add(ek)
                uid = ent_to_uid.get(ek)
                if uid != ("PSEQ_" + sh[:16]) or uid_to_sha.get(uid) != sh:
                    raise Step2ASafeError(f"ERR_MMSEQS_LIVE_SHA_MISMATCH_{ek}", stage="GRAPH_BUILD")
            else:
                rna_ek_set.add(ek)
                rrec = rfam_by_rna_ek.get(ek)
                if rrec is None or rrec.get("query_seq_sha256") != sh or rrec.get("stdout_query_len_verified") != e["seq_len"]:
                    raise Step2ASafeError(f"ERR_RFAM_LIVE_SHA_OR_LEN_MISMATCH_{ek}", stage="GRAPH_BUILD")
    if set(ent_to_uid.keys()) != prot_ek_set or set(rfam_by_rna_ek.keys()) != rna_ek_set:
        raise Step2ASafeError("ERR_GRAPH_KEYSET_MISMATCH", stage="GRAPH_BUILD")

    ordered = sorted(pool_entries, key=lambda t: (t["release_day_utc"], t["pdb_id"]))
    ids = [t["pdb_id"] for t in ordered]
    by_id = {t["pdb_id"]: t for t in ordered}
    adj: Dict[str, Set[str]] = {cid: set() for cid in ids}
    rna_nw_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    positive_edges: List[Dict[str, Any]] = []
    n_pairs = 0

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            n_pairs += 1
            a_id, b_id = ids[i], ids[j]
            ta, tb = by_id[a_id], by_id[b_id]
            p_a = [e for e in ta["entities"] if e["norm_poly_type"] == "proteinChain"]
            p_b = [e for e in tb["entities"] if e["norm_poly_type"] == "proteinChain"]
            r_a = [e for e in ta["entities"] if e["norm_poly_type"] == "rnaSequence"]
            r_b = [e for e in tb["entities"] if e["norm_poly_type"] == "rnaSequence"]

            prot_edge = False; prot_hits: List[Dict[str, Any]] = []
            for ea in p_a:
                for eb in p_b:
                    ka, kb = f"{a_id}|E{ea['rcsb_entity_id']}", f"{b_id}|E{eb['rcsb_entity_id']}"
                    ua, ub = ent_to_uid[ka], ent_to_uid[kb]
                    if ua == ub:
                        prot_edge = True
                        prot_hits.append({"pair": [ka, kb], "identical_uid": ua, "fident": 1.0, "qcov": 1.0, "tcov": 1.0})
                    else:
                        h_ab, h_ba = uid_dir_hits.get((ua, ub)), uid_dir_hits.get((ub, ua))
                        q_ab = bool(h_ab and h_ab["qualifies"])
                        q_ba = bool(h_ba and h_ba["qualifies"])
                        if q_ab or q_ba:
                            prot_edge = True
                            prot_hits.append({"pair": [ka, kb], "a_to_b": h_ab if q_ab else None, "b_to_a": h_ba if q_ba else None})

            rna_edge = False; rna_hits: List[Dict[str, Any]] = []
            rfam_edge = False; rfam_shared: Set[str] = set()
            for ea in r_a:
                for eb in r_b:
                    ka, kb = f"{a_id}|E{ea['rcsb_entity_id']}", f"{b_id}|E{eb['rcsb_entity_id']}"
                    sa, sb = ea["canonical_seq"], eb["canonical_seq"]
                    ck = (ea["canonical_seq_sha256"], eb["canonical_seq_sha256"]) if ea["canonical_seq_sha256"] <= eb["canonical_seq_sha256"] else (eb["canonical_seq_sha256"], ea["canonical_seq_sha256"])
                    if ck not in rna_nw_cache:
                        # Cache ONLY symmetric alignment stats (§272.4); write pair-ordered len_1/len_2 per hit!
                        raw_nw = card6_rna_nw_edge_exact(g2v4, sa, sb)
                        rna_nw_cache[ck] = {k: v for k, v in raw_nw.items() if k not in ("len_1", "len_2")}
                    nw_sym = rna_nw_cache[ck]
                    if nw_sym["edge_qualifies"]:
                        rna_edge = True
                        rna_hits.append({"pair": [ka, kb], "len_1": len(sa), "len_2": len(sb), **nw_sym})
                    ra, rb = rfam_by_rna_ek[ka], rfam_by_rna_ek[kb]
                    if ra["status"] == "RFAM_HIT_NONEMPTY" and rb["status"] == "RFAM_HIT_NONEMPTY":
                        sh = set(ra["rfam_accessions"]).intersection(set(rb["rfam_accessions"]))
                        if sh:
                            rfam_edge = True; rfam_shared.update(sh)

            if prot_edge or rna_edge or rfam_edge:
                adj[a_id].add(b_id); adj[b_id].add(a_id)
                positive_edges.append({
                    "pair": [a_id, b_id], "protein_edge": prot_edge, "rna_nw_edge": rna_edge,
                    "rfam_family_edge": rfam_edge, "shared_rfam_accessions": sorted(rfam_shared),
                    "protein_hits": prot_hits, "rna_nw_hits": rna_hits,
                })

    visited: Set[str] = set()
    raw_comps: List[List[str]] = []
    for cid in ids:
        if cid in visited:
            continue
        comp, stack = [], [cid]
        visited.add(cid)
        while stack:
            cur = stack.pop(); comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb); stack.append(nb)
        comp.sort(key=lambda x: (by_id[x]["release_day_utc"], x))
        raw_comps.append(comp)
    raw_comps.sort(key=lambda c: (by_id[c[0]]["release_day_utc"], c[0]))

    full_frame_clusters: List[Dict[str, Any]] = []
    for g_idx, comp in enumerate(raw_comps, start=1):
        full_frame_clusters.append({
            "cluster_id": f"C{g_idx:02d}", "full_frame_size": len(comp),
            "earliest_day_utc": by_id[comp[0]]["release_day_utc"], "members_ordered": comp,
        })

    enrolled_records: List[Dict[str, Any]] = []
    for r_idx in range(per_cluster_cap):
        for cl in full_frame_clusters:
            if len(enrolled_records) >= n_cap:
                break
            if r_idx < len(cl["members_ordered"]):
                pid = cl["members_ordered"][r_idx]
                enrolled_records.append({
                    "opaque_target_id": f"T{len(enrolled_records) + 1:02d}",
                    "pdb_id": pid, "release_day_utc": by_id[pid]["release_day_utc"],
                    "enrollment_round": r_idx + 1, "original_full_frame_cluster_id": cl["cluster_id"],
                })

    n_enr = len(enrolled_records)
    enr_by_cl: Dict[str, List[str]] = defaultdict(list)
    for rec in enrolled_records:
        enr_by_cl[rec["original_full_frame_cluster_id"]].append(rec["pdb_id"])
    g_enr = len(enr_by_cl)
    ce_sum = Fraction(0); te_sum = Fraction(0)
    for rec in enrolled_records:
        n_g = len(enr_by_cl[rec["original_full_frame_cluster_id"]])
        w_ce = Fraction(1, g_enr * n_g); w_te = Fraction(1, n_enr)
        ce_sum += w_ce; te_sum += w_te
        rec["n_g_enrolled_in_orig_cluster"] = n_g
        rec["weight_ce_exact"] = str(w_ce); rec["weight_ce_fp64"] = float(w_ce)
        rec["weight_te_exact"] = str(w_te); rec["weight_te_fp64"] = float(w_te)
    assert ce_sum == Fraction(1) and te_sum == Fraction(1)

    return {
        "n_pool": len(ids), "n_pairs_checked": n_pairs, "n_positive_edges": len(positive_edges),
        "G_frame": len(full_frame_clusters), "full_frame_clusters": full_frame_clusters,
        "positive_edges_evidence": positive_edges, "n_cap": n_cap, "per_cluster_cap": per_cluster_cap,
        "N_enrolled": n_enr, "G_enrolled": g_enr,
        "max_cluster_share_enrolled": str(Fraction(max(len(v) for v in enr_by_cl.values()), n_enr)) if n_enr > 0 else None,
        "enrolled_ids": [r["pdb_id"] for r in enrolled_records],
        "enrolled_table": enrolled_records,
        "estimand_status": "ENROLLED_FULL_FRAME_QUOTA_LOCKED_PENDING_GATE2B_MSA",
    }


def build_and_verify_card6_blind_model_view_v2(
    *,
    enrolled_table: Sequence[Dict[str, Any]],
    pool_by_id: Dict[str, Dict[str, Any]],
    all_pool_pdb_ids: Sequence[str],
    all_pool_dates: Sequence[str],
) -> Dict[str, Any]:
    targets_out: List[Dict[str, Any]] = []
    for rec in enrolled_table:
        src = pool_by_id[rec["pdb_id"]]
        targets_out.append({
            "opaque_target_id": rec["opaque_target_id"],
            "ba1_total_instances": int(src["ba1_total_instances"]),
            "total_ba1_len": int(src["total_ba1_len"]),
            "max_rna_len": int(src["max_rna_len"]),
            "entities": [
                {"local_entity_idx": int(e["local_entity_idx"]), "norm_poly_type": e["norm_poly_type"],
                 "ba1_copies": int(e["ba1_copies"]), "seq_len": int(e["seq_len"]), "canonical_seq": e["canonical_seq"]}
                for e in src["entities"]
            ],
        })
    mv = {
        "schema": "phase5_card6_gate2_blind_model_view_v2",
        "track_name": "track2_ledger68_desc",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "n_targets": len(targets_out),
        "targets": targets_out,
    }
    forb_ids = {p.upper() for p in all_pool_pdb_ids}
    forb_dates = {d for d in all_pool_dates if d}
    forb_keys = {"pdb_id", "rcsb_id", "entry_id", "initial_release_utc", "release_day_utc", "revision_binding",
                 "rcsb_entity_id", "composition_sig_sha256", "canonical_seq_sha256", "cluster_id", "original_full_frame_cluster_id"}

    def _scan(node: Any, kname: str = "") -> None:
        if type(node) is dict:
            for k, v in node.items():
                if k.lower() in forb_keys:
                    raise Step2ASafeError(f"ERR_BLIND_MV_FORBIDDEN_KEY_{k}", stage="BLIND_MV_VERIFY")
                _scan(v, k)
        elif type(node) is list:
            for el in node:
                _scan(el, kname)
        elif type(node) is str and kname != "canonical_seq":
            up = node.upper()
            for pid in forb_ids:
                if pid in up:
                    raise Step2ASafeError(f"ERR_BLIND_MV_PDB_ID_LEAK_{pid}", stage="BLIND_MV_VERIFY")
            if _RE_ISO_DATE.search(node) is not None or any(dt in node for dt in forb_dates):
                raise Step2ASafeError("ERR_BLIND_MV_DATE_LEAK", stage="BLIND_MV_VERIFY")

    _scan(mv)
    return mv


def publish_paired_step2a_outputs_atomic(
    out_dir: Path,
    *,
    blind_mv: Dict[str, Any],
    recon_obj: Dict[str, Any],
    inject_second_link_error_for_test: bool = False,
    mkstemp_fn: Optional[Callable[..., Tuple[int, str]]] = None,
    commit_verify_sha_fn: Optional[Callable[[Path], str]] = None,
) -> Dict[str, str]:
    """Stages BOTH JSON files to temp files, cross-verifies on disk, links both with rollback on
    any catchable runtime error, and writes `COMMIT_GATE2_STEP2A_V2.json` last (rolling back
    COMMIT + both data files if post-link readback/verify fails; never deletes pre-existing files;
    does not claim crash/power-loss atomicity; downstream consumers MUST verify all 3 files! §272.3 #1)."""
    mv_bytes = (json.dumps(blind_mv, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    mv_sha = _sha256_bytes(mv_bytes)
    recon_obj["anchors"]["blind_model_view_disk_sha256"] = mv_sha
    rec_bytes = (json.dumps(recon_obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    rec_sha = _sha256_bytes(rec_bytes)

    mv_path = out_dir / "card6_gate2_blind_model_view_v2_nobody.json"
    rec_path = out_dir / "card6_gate2_reconciliation_and_cluster_graph_v2_nobody.json"
    commit_path = out_dir / "COMMIT_GATE2_STEP2A_V2.json"

    mk = mkstemp_fn or tempfile.mkstemp
    fd1: Optional[int] = None
    fd2: Optional[int] = None
    t1: Optional[Path] = None
    t2: Optional[Path] = None
    linked: List[Path] = []
    try:
        fd1, t1_s = mk(prefix=".stage_mv_", dir=str(out_dir))
        t1 = Path(t1_s)
        fd2, t2_s = mk(prefix=".stage_rec_", dir=str(out_dir))
        t2 = Path(t2_s)
        with os.fdopen(fd1, "wb") as f:
            fd1 = None
            f.write(mv_bytes); f.flush(); os.fsync(f.fileno())
        with os.fdopen(fd2, "wb") as f:
            fd2 = None
            f.write(rec_bytes); f.flush(); os.fsync(f.fileno())
        # Reload & cross-verify staged files BEFORE linking!
        r_mv = json.loads(t1.read_text(encoding="utf-8"))
        r_rec = json.loads(t2.read_text(encoding="utf-8"))
        if _sha256_file(t1) != mv_sha or _sha256_file(t2) != rec_sha:
            raise Step2ASafeError("ERR_STAGE_SHA_MISMATCH", stage="PUBLISH")
        if r_rec["anchors"]["blind_model_view_disk_sha256"] != mv_sha or r_mv["n_targets"] != r_rec["full_frame_cluster_and_quota"]["N_enrolled"]:
            raise Step2ASafeError("ERR_STAGE_PAIR_CROSS_VERIFY_FAILED", stage="PUBLISH")

        os.link(t1, mv_path); linked.append(mv_path)
        if inject_second_link_error_for_test:
            raise OSError("SIMULATED_SECOND_LINK_FAILURE")
        os.link(t2, rec_path); linked.append(rec_path)

        commit_obj = {
            "schema": "phase5_card6_gate2_step2a_commit_v2",
            "blind_model_view_file": mv_path.name,
            "blind_model_view_sha256": mv_sha,
            "reconciliation_file": rec_path.name,
            "reconciliation_sha256": rec_sha,
            "N_enrolled": r_rec["full_frame_cluster_and_quota"]["N_enrolled"],
            "G_frame": r_rec["full_frame_cluster_and_quota"]["G_frame"],
            "G_enrolled": r_rec["full_frame_cluster_and_quota"]["G_enrolled"],
        }
        commit_sha = _write_json_atomic_verified(commit_path, commit_obj, verify_sha_fn=commit_verify_sha_fn)
        return {"blind_model_view_sha256": mv_sha, "reconciliation_sha256": rec_sha, "commit_sha256": commit_sha}
    except Exception as e:
        for lp in reversed(linked):
            try:
                lp.unlink(missing_ok=True)
            except OSError:
                pass
        if isinstance(e, Step2ASafeError):
            raise
        if isinstance(e, (OSError, ValueError, UnicodeDecodeError)):
            raise Step2ASafeError("ERR_PAIRED_PUBLISH_ROLLED_BACK", stage="PUBLISH") from e
        raise
    finally:
        for fd in (fd1, fd2):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        for tp in (t1, t2):
            if tp is not None:
                try:
                    tp.unlink(missing_ok=True)
                except OSError:
                    pass


# =============================================================================
# 3. COMPREHENSIVE OFFLINE MOCK SELF-TEST (ALL §270.4 COUNTEREXAMPLES INCLUDED!)
# =============================================================================
def run_card6_gate2_step2a_v2_mock_self_test(g2v4: Any, g1v2: Any) -> Dict[str, Any]:
    P_TAG = "polypeptide(L)"
    R_TAG = "polyribonucleotide"
    aa20 = "ACDEFGHIKLMNPQRSTVWY"

    def _rand_prot(seed: int, L: int) -> str:
        rng = random.Random(seed)
        return "".join(rng.choice(aa20) for _ in range(L))

    p_base = _rand_prot(101, 120)
    p_dom = p_base[:72] + _rand_prot(102, 48)
    p_iso1 = _rand_prot(201, 120)
    p_iso2 = _rand_prot(202, 120)
    p_iso3 = _rand_prot(203, 120)
    p_iso4 = _rand_prot(204, 120)
    p_iso5 = _rand_prot(205, 120)

    r_a = "GCGAUUCGGACCUUAGCUAGGCUAAUCGGAUCCGAUUGCA"
    r_b = "GCGAUUCGGACCUUAGCUAGGCUAAUCGGAUUUUUUUUUU"  # 33/40 global NW identity (> 70%!)
    r_c = "AACCGGUUAACCGGUUAACCGGUUAACCGGUUAACCGGUU"
    r_d = "UUUUAAAACCCCGGGGUUUUAAAACCCCGGGGUUUUAAAACCCCGGGGUUUUAAAACCCC"
    r_e = "CACACACACACACACACACACACACACACACACACACACA"
    r_f = "UGUGUGUGUGUGUGUGUGUGUGUGUGUGUGUGUGUGUGUG"

    def mk_ent(pid: str, day: str, ents_spec: List[Tuple[str, str, str, int]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        pes = []; cvec: Dict[str, int] = {}; c_p = c_r = 0; ent_canon_g1 = []; mv_like = []
        for idx, (eid, pt, seq, copies) in enumerate(ents_spec):
            npt = "proteinChain" if pt == P_TAG else "rnaSequence"
            cvec[eid] = copies
            if npt == "proteinChain":
                c_p += copies
            else:
                c_r += copies
            pes.append({
                "rcsb_polymer_entity_container_identifiers": {"entity_id": eid, "asym_ids": [chr(ord("A") + idx)]},
                "entity_poly": {"type": pt, "pdbx_seq_one_letter_code": seq, "pdbx_seq_one_letter_code_can": seq},
            })
            ent_canon_g1.append({"entity_id": eid, "norm_poly_type": npt, "can_len": len(seq), "can_seq_sha256": hashlib.sha256(seq.encode("utf-8")).hexdigest()})
            mv_like.append({"norm_poly_type": npt, "ba1_copies": copies, "canonical_seq": seq})
        ent_canon_g1.sort(key=lambda x: x["entity_id"])
        # Compute REAL Gate 1 v2 P2 proof & ba1_proof_digest_sha256!
        proof = g1v2.solve_card6_pure_count_ba1_exact(ent_canon_g1, c_ent=len(ents_spec), c_tot=c_p + c_r, c_p=c_p, c_r=c_r)
        assert proof["proven"] is True
        csig, tlen = g2v4.compute_complex_comp_sig_and_len(mv_like)
        max_r = max(len(s) for _, pt, s, c in ents_spec if pt == R_TAG and c > 0)
        rel = f"{day}T00:00:00Z"
        gql_ent = {
            "rcsb_id": pid,
            "rcsb_entry_container_identifiers": {"entry_id": pid, "assembly_ids": ["1"], "polymer_entity_ids": [e[0] for e in ents_spec]},
            "pdbx_database_status": {"status_code": "REL"},
            "rcsb_accession_info": {"initial_release_date": rel, "revision_date": rel, "major_revision": 1, "minor_revision": 0},
            "assemblies": [{
                "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
                "rcsb_assembly_info": {
                    "polymer_entity_count": len(ents_spec), "polymer_entity_instance_count": c_p + c_r,
                    "polymer_entity_instance_count_protein": c_p, "polymer_entity_instance_count_RNA": c_r,
                    "polymer_entity_instance_count_DNA": 0, "polymer_entity_instance_count_nucleic_acid_hybrid": 0,
                },
            }],
            "polymer_entities": pes,
        }
        anc = {
            "pdb_id": pid, "initial_release_utc": rel, "release_day_utc": day,
            "revision_binding": ["REL", rel, rel, 1, 0],
            "ba1_proof_mode": proof["status"],
            "ba1_proof_digest_sha256": proof["ba1_proof_digest_sha256"],
            "ba1_copy_vector": proof["copy_vector"],
            "n_prot_entities_pos": sum(1 for _, pt, _, c in ents_spec if pt == P_TAG and c > 0),
            "n_rna_entities_pos": sum(1 for _, pt, _, c in ents_spec if pt == R_TAG and c > 0),
            "total_ba1_chains": c_p + c_r,
            "perm_budget": 1, "total_ba1_len": tlen, "max_rna_len": max_r,
            "composition_sig_sha256": csig,
            "prior_contact_primary_tier": "T2_MACHINE_PROCESSED_PUBLIC_CONTENT_CARD5_GATE1",
        }
        return gql_ent, anc

    specs = [
        ("9AA1", "2025-12-01", [("1", P_TAG, p_base, 1), ("2", R_TAG, r_e, 1)]),
        ("9AA3", "2025-12-02", [("1", P_TAG, p_iso1, 1), ("2", R_TAG, r_a, 1)]),
        ("9BB1", "2025-12-03", [("1", P_TAG, p_iso2, 1), ("2", P_TAG, p_iso3, 1), ("3", R_TAG, r_d, 1)]),
        ("9CC1", "2025-12-04", [("1", P_TAG, p_iso4, 1), ("2", R_TAG, r_c, 1)]),
        ("9BB2", "2025-12-05", [("1", P_TAG, p_iso5, 1), ("2", R_TAG, r_f, 1), ("3", R_TAG, "ACGUACGUACGU", 1)]),
        ("9AA2", "2025-12-20", [("1", P_TAG, p_dom,  1), ("2", R_TAG, r_b, 1)]),
    ]
    gql_by_id: Dict[str, Dict[str, Any]] = {}
    anc_by_id: Dict[str, Dict[str, Any]] = {}
    pool_ids: List[str] = []
    for pid, day, es in specs:
        ge, an = mk_ent(pid, day, es)
        gql_by_id[pid] = ge; anc_by_id[pid] = an; pool_ids.append(pid)

    def _mk_conn(gmap: Dict[str, Dict[str, Any]], *, drop_second_batch_last: bool = False) -> Callable[..., Any]:
        call_n = [0]
        class _FR:
            def __init__(self, b: bytes) -> None:
                self.status = 200; self._bio = io.BytesIO(b)
                self._h = {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(b))}
            def getheader(self, k: str, d: Any = None) -> Any:
                return self._h.get(k, d)
            def read(self, n: int = -1) -> bytes:
                return self._bio.read(n)
            def close(self) -> None:
                pass
        class _FC:
            def __init__(self, h: str, p: int, timeout: float = 30.0, context: Any = None) -> None:
                assert h == "127.0.0.1" and p == 7890
                self._b = b""
            def set_tunnel(self, h: str, p: int, headers: Any = None) -> None:
                pass
            def request(self, m: str, p: str, body: bytes = b"", headers: Any = None) -> None:
                ci = call_n[0]; call_n[0] += 1
                ids = json.loads(body.decode("utf-8"))["variables"]["ids"]
                if drop_second_batch_last and ci == 1:
                    ids = ids[:-1]
                self._b = json.dumps({"data": {"entries": [gmap[x] for x in ids]}}, separators=(",", ":")).encode("utf-8")
            def getresponse(self) -> _FR:
                return _FR(self._b)
            def close(self) -> None:
                pass
        return _FC

    env_ok = {"HTTP_PROXY": g2v4.LOCKED_PROXY_URL, "HTTPS_PROXY": g2v4.LOCKED_PROXY_URL, "http_proxy": g2v4.LOCKED_PROXY_URL, "https_proxy": g2v4.LOCKED_PROXY_URL, "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1"}

    # A. Happy-path multi-batch fetch + real MMseqs2 + NW + Rfam + round-robin + paired atomic publish!
    bl_ok: List[Dict[str, Any]] = []
    pool_entries = fetch_and_reconcile_pool_per_batch(
        g2v4=g2v4, g1v2=g1v2, conn_factory=_mk_conn(gql_by_id), env=env_ok,
        pool_ids=pool_ids, anchors_by_id=anc_by_id, batch_logs_out=bl_ok, batch_size=3,
        wall_utc_fn=lambda: "2026-12-30T00:00:00Z", arm_os_hard_watchdog=False,
    )
    assert len(pool_entries) == 6 and len(bl_ok) == 2 and all(b["reconciled_ok"] for b in bl_ok)

    prot_ek = {f"{t['pdb_id']}|E{e['rcsb_entity_id']}": e["canonical_seq"] for t in pool_entries for e in t["entities"] if e["norm_poly_type"] == "proteinChain"}
    mm_b = run_card6_mmseqs2_prot_edges_v2(prot_ek)
    assert mm_b["all_unique_self_hits_verified"] is True

    rna_ek = {f"{t['pdb_id']}|E{e['rcsb_entity_id']}": e["canonical_seq"] for t in pool_entries for e in t["entities"] if e["norm_poly_type"] == "rnaSequence"}
    rna_lens = {k: len(v) for k, v in rna_ek.items()}
    rna_shas = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in rna_ek.items()}
    mock_stdout = "\n".join([f"Query: {k}  [L={rna_lens[k]}]" for k in sorted(rna_lens.keys())] + ["[ok]"]) + "\n"
    mock_tbl = (
        f"tRNA RF00005 9BB1|E3 - cm 1 60 1 60 + no 1 0.5 0.0 55.0 1.0e-6 ! mock\n"
        f"tRNA RF00005 9BB2|E2 - cm 1 40 1 40 + no 1 0.5 0.0 52.0 2.0e-6 ! mock\n"
        f"5S   RF00001 9CC1|E2 - cm 1 40 1 40 + no 1 0.5 0.0 18.0 2.0e-5 ? mock\n"
        f"# [ok]\n"
    )
    rfam_parsed = parse_card6_cmscan_rfam_e1e5_strict(mock_tbl, mock_stdout, rna_lens, cmscan_exit_code=0, query_seq_sha256_by_id=rna_shas)
    gr = build_full_frame_graph_and_round_robin_quota_v2(g2v4=g2v4, pool_entries=pool_entries, mmseqs_bundle=mm_b, rfam_by_rna_ek=rfam_parsed, n_cap=4, per_cluster_cap=2)
    assert gr["G_frame"] == 3 and gr["enrolled_ids"] == ["9AA1", "9BB1", "9CC1", "9AA3"]

    # B. Codex #1 §270.4 #1 Counterexamples (5/5 MUST FAIL CLOSED!):
    #    1. Swapping same-type same-copy entities E1 <-> E2 on 9BB1 (comp_sig/len/rev identical, proof digest catches it!)
    #    2. Duplicate conflicting entity_id before valid record
    #    3. Container missing one entity_id
    #    4. Two entities sharing same asym_id
    #    5. Null polymer_entity_instance_count_protein (clean Step2ASafeError, NEVER TypeError!)
    def _clone(x: Any) -> Any:
        return json.loads(json.dumps(x))

    g_swap = _clone(gql_by_id["9BB1"])
    g_swap["polymer_entities"][0]["entity_poly"], g_swap["polymer_entities"][1]["entity_poly"] = g_swap["polymer_entities"][1]["entity_poly"], g_swap["polymer_entities"][0]["entity_poly"]

    g_dup_pe = _clone(gql_by_id["9AA1"])
    g_dup_pe["polymer_entities"].insert(0, _clone(g_dup_pe["polymer_entities"][0]))

    g_miss_c = _clone(gql_by_id["9BB1"])
    g_miss_c["rcsb_entry_container_identifiers"]["polymer_entity_ids"] = ["1", "3"]

    g_sh_asym = _clone(gql_by_id["9BB1"])
    g_sh_asym["polymer_entities"][1]["rcsb_polymer_entity_container_identifiers"]["asym_ids"] = ["A"]

    g_null_cnt = _clone(gql_by_id["9AA1"])
    g_null_cnt["assemblies"][0]["rcsb_assembly_info"]["polymer_entity_instance_count_protein"] = None

    sec270_1_caught = 0
    for ent_bad, pid_bad in [(g_swap, "9BB1"), (g_dup_pe, "9AA1"), (g_miss_c, "9BB1"), (g_sh_asym, "9BB1"), (g_null_cnt, "9AA1")]:
        try:
            reconcile_single_entry_strict(ent_bad, pid_bad, anc_by_id[pid_bad], g2v4=g2v4, g1v2=g1v2)
        except Step2ASafeError:
            sec270_1_caught += 1
    assert sec270_1_caught == 5

    # C. Codex #1 §270.4 #2 Counterexamples:
    #    1. Batch 0 revision drift MUST halt BEFORE sending Batch 1 (len(batch_logs) == 1, post_sent=True, http_status=200!)
    gmap_b0_drift = _clone(gql_by_id)
    gmap_b0_drift["9AA1"]["rcsb_accession_info"]["minor_revision"] = 9
    bl_drift: List[Dict[str, Any]] = []
    drift_err = None
    try:
        fetch_and_reconcile_pool_per_batch(
            g2v4=g2v4, g1v2=g1v2, conn_factory=_mk_conn(gmap_b0_drift), env=env_ok,
            pool_ids=pool_ids, anchors_by_id=anc_by_id, batch_logs_out=bl_drift, batch_size=3,
            wall_utc_fn=lambda: "2026-12-30T00:00:00Z", arm_os_hard_watchdog=False,
        )
    except Step2ASafeError as e:
        drift_err = e.code
    assert drift_err == "ERR_GATE2_REVISION_DRIFT_9AA1" and len(bl_drift) == 1 and bl_drift[0]["post_sent"] is True and bl_drift[0]["http_status"] == 200

    #    2. Batch 1 missing 1 ID preserves Batch 0 ok + Batch 1 post_sent=True!
    bl_b1_miss: List[Dict[str, Any]] = []
    miss_err = None
    try:
        fetch_and_reconcile_pool_per_batch(
            g2v4=g2v4, g1v2=g1v2, conn_factory=_mk_conn(gql_by_id, drop_second_batch_last=True), env=env_ok,
            pool_ids=pool_ids, anchors_by_id=anc_by_id, batch_logs_out=bl_b1_miss, batch_size=3,
            wall_utc_fn=lambda: "2026-12-30T00:00:00Z", arm_os_hard_watchdog=False,
        )
    except Step2ASafeError as e:
        miss_err = e.code
    assert miss_err == "ERR_GATE2_BATCH_1TO1_MISMATCH" and len(bl_b1_miss) == 2 and bl_b1_miss[0]["reconciled_ok"] is True and bl_b1_miss[1]["post_sent"] is True

    #    3. Paired atomic publish rollback on simulated 2nd link failure -> ZERO orphaned blind_model_view!
    pool_by_id = {t["pdb_id"]: t for t in pool_entries}
    mv = build_and_verify_card6_blind_model_view_v2(
        enrolled_table=gr["enrolled_table"], pool_by_id=pool_by_id,
        all_pool_pdb_ids=pool_ids, all_pool_dates=[t["release_day_utc"] for t in pool_entries],
    )
    td_pub = Path(tempfile.mkdtemp(prefix="c6_g2v2_pubtest_"))
    try:
        pub_rolled_back = False
        try:
            publish_paired_step2a_outputs_atomic(
                td_pub, blind_mv=mv,
                recon_obj={"anchors": {}, "full_frame_cluster_and_quota": gr},
                inject_second_link_error_for_test=True,
            )
        except Step2ASafeError:
            pub_rolled_back = True
        assert pub_rolled_back is True and list(td_pub.iterdir()) == []
        # Also verify clean paired commit creates all 3 files & matching commit SHAs!
        pub_ok = publish_paired_step2a_outputs_atomic(
            td_pub, blind_mv=mv, recon_obj={"anchors": {}, "full_frame_cluster_and_quota": gr},
        )
        assert (td_pub / "COMMIT_GATE2_STEP2A_V2.json").is_file() and pub_ok["blind_model_view_sha256"]
    finally:
        shutil.rmtree(td_pub, ignore_errors=True)

    # D. Codex #1 §270.4 #3 Counterexamples:
    #    1. Empty MMseqs2 TSV MUST fail closed (NEVER search_completed_ok=True!)
    empty_tsv_caught = False
    try:
        parse_card6_mmseqs_tsv_strict(
            "", unique_seq_by_uid={"PSEQ_" + "a" * 16: p_base},
            unique_sha_by_uid={"PSEQ_" + "a" * 16: "a" * 64},
            entity_to_uid={"9AA1|E1": "PSEQ_" + "a" * 16},
            mmseqs_sha256=PINNED_MMSEQS_SHA256, query_fa_sha256="0" * 64,
        )
    except Step2ASafeError:
        empty_tsv_caught = True
    assert empty_tsv_caught is True

    #    2. Cleared hit table MUST fail closed inside graph builder (NEVER silently change G 3 -> 4!)
    cleared_hits_caught = False
    mm_cleared = dict(mm_b); mm_cleared["unique_pair_directed_hits"] = {}
    try:
        build_full_frame_graph_and_round_robin_quota_v2(g2v4=g2v4, pool_entries=pool_entries, mmseqs_bundle=mm_cleared, rfam_by_rna_ek=rfam_parsed)
    except Step2ASafeError:
        cleared_hits_caught = True
    assert cleared_hits_caught is True

    #    3. Pre-Lock E2 exact protein edge rule: 35% identity, 60%/60% bidir cov, E=0.002 MUST QUALIFY (no undocumented E<=1e-3)!
    u1, u2 = "PSEQ_" + "1" * 16, "PSEQ_" + "2" * 16
    tsv_e002 = (
        f"{u1}\t{u1}\t1.000\t100\t1\t100\t100\t1\t100\t100\t0.0\t200.0\n"
        f"{u2}\t{u2}\t1.000\t100\t1\t100\t100\t1\t100\t100\t0.0\t200.0\n"
        f"{u1}\t{u2}\t0.350\t60\t1\t60\t100\t1\t60\t100\t0.002\t35.0\n"
    )
    mm_e002 = parse_card6_mmseqs_tsv_strict(
        tsv_e002,
        unique_seq_by_uid={u1: "A" * 100, u2: "C" * 100},
        unique_sha_by_uid={u1: "1" * 64, u2: "2" * 64},
        entity_to_uid={"9X1|E1": u1, "9X2|E1": u2},
        mmseqs_sha256=PINNED_MMSEQS_SHA256, query_fa_sha256="0" * 64,
    )
    assert mm_e002["unique_pair_directed_hits"][(u1, u2)]["qualifies"] is True

    # E. End-to-end synthetic failure-receipt & missing-pressed-CM-index precheck tests (§270.4 #2):
    td_fail = Path(tempfile.mkdtemp(prefix="c6_g2v2_failtest_"))
    try:
        # 1. Missing pressed index file Rfam.cm.i1p fails in PRECHECK before any network socket!
        fake_rdir = td_fail / "fake_rfam"; fake_rdir.mkdir()
        fake_files_meta: Dict[str, Any] = {}
        for fn in REQUIRED_RFAM_CM_FILES:
            if fn != "Rfam.cm.i1p":
                (fake_rdir / fn).write_bytes(b"mock")
            fake_files_meta[fn] = {"sha256": _sha256_bytes(b"mock")}
        fake_led = td_fail / "fake_rfam_ledger.json"
        fake_led_bytes = json.dumps({"frozen_dir": str(fake_rdir), "files": fake_files_meta}).encode("utf-8")
        fake_led.write_bytes(fake_led_bytes)
        precheck_missing_idx_caught = False
        try:
            verify_all_live_local_dependencies(
                gate1_path=td_fail / "unused.json",
                rfam_ledger_path=fake_led,
                expected_rfam_ledger_sha=_sha256_bytes(fake_led_bytes),
            )
        except Step2ASafeError as e:
            precheck_missing_idx_caught = (e.code == "ERR_PRECHECK_MISSING_RFAM_FILE_Rfam.cm.i1p" and e.stage == "PRECHECK")
        assert precheck_missing_idx_caught is True

        # 2. Failed receipt atomic write preserves batch logs & creates ZERO blind_model_view!
        f_out = td_fail / "fail_out"; f_out.mkdir()
        f_res = write_step2a_failed_receipt_v2(
            f_out, err=Step2ASafeError("ERR_GATE2_REVISION_DRIFT_9AA1", stage="FETCH_RECONCILE"),
            script_sha256="0" * 64, batch_logs=bl_drift,
        )
        f_disk = json.loads((f_out / "card6_gate2_step2a_failed_receipt_v2_nobody.json").read_text(encoding="utf-8"))
        failed_receipt_ok = (
            f_disk["overall_pass"] is False
            and f_disk["failed_stage"] == "FETCH_RECONCILE"
            and f_disk["total_posts_sent"] == 1
            and len(f_disk["fetch_batch_logs"]) == 1
            and not (f_out / "card6_gate2_blind_model_view_v2_nobody.json").exists()
            and not (f_out / "COMMIT_GATE2_STEP2A_V2.json").exists()
            and bool(f_res["failed_receipt_sha256"])
        )
        assert failed_receipt_ok is True
        # 3. Codex #1 §272.3 #1 Counterexamples:
        #    (a) OSError on COMMIT post-link readback -> COMMIT + mv + rec ALL rolled back (empty dir)!
        #    (b) OSError on 2nd mkstemp -> 1st temp file unlinked + fd closed (empty dir)!
        td_pub272 = td_fail / "pub272"; td_pub272.mkdir()
        def _boom_commit_verify(_p: Path) -> str:
            raise OSError("SIMULATED_COMMIT_READBACK_IO")
        commit_rollback_ok = False
        try:
            publish_paired_step2a_outputs_atomic(
                td_pub272, blind_mv=mv, recon_obj={"anchors": {}, "full_frame_cluster_and_quota": gr},
                commit_verify_sha_fn=_boom_commit_verify,
            )
        except Step2ASafeError:
            commit_rollback_ok = (list(td_pub272.iterdir()) == [])
        assert commit_rollback_ok is True

        mk_calls = [0]
        def _mk_fail_second(**kw: Any) -> Tuple[int, str]:
            mk_calls[0] += 1
            if mk_calls[0] == 2:
                raise OSError("SIMULATED_SECOND_MKSTEMP_IO")
            return tempfile.mkstemp(**kw)
        mkstemp2_cleanup_ok = False
        try:
            publish_paired_step2a_outputs_atomic(
                td_pub272, blind_mv=mv, recon_obj={"anchors": {}, "full_frame_cluster_and_quota": gr},
                mkstemp_fn=_mk_fail_second,
            )
        except Step2ASafeError:
            mkstemp2_cleanup_ok = (list(td_pub272.iterdir()) == [])
        assert mkstemp2_cleanup_ok is True

        # 4. Codex #1 §272.3 #2 Counterexamples:
        #    (a) Non-numeric 'na' E-value in cmscan tblout -> Step2ASafeError (NEVER uncaught ValueError!)
        bad_ev_tbl = "tRNA RF00005 9BB1|E3 - cm 1 60 1 60 + no 1 0.5 0.0 55.0 na ! mock\n# [ok]\n"
        cmscan_na_caught = False
        try:
            parse_card6_cmscan_rfam_e1e5_strict(bad_ev_tbl, mock_stdout, rna_lens, cmscan_exit_code=0, query_seq_sha256_by_id=rna_shas)
        except Step2ASafeError as e:
            cmscan_na_caught = (e.code == "ERR_CMSCAN_NONNUMERIC_SCORE_OR_EVALUE")
        assert cmscan_na_caught is True

        #    (b) Subprocess PermissionError on non-executable binary -> Step2ASafeError (NEVER uncaught PermissionError!)
        fake_bin = td_fail / "noexec_bin"; fake_bin.write_bytes(b"#!/bin/sh\n"); os.chmod(fake_bin, 0o600)
        subproc_perm_caught = False
        try:
            run_card6_mmseqs2_prot_edges_v2(prot_ek, mmseqs_bin=fake_bin, expected_sha=_sha256_file(fake_bin))
        except Step2ASafeError as e:
            subproc_perm_caught = (e.code == "ERR_MMSEQS_SUBPROC_OR_IO_FAILED" and e.stage == "MMSEQS_RUN")
        assert subproc_perm_caught is True

        #    (c) Real SIGALRM with arm_os_hard_watchdog=True at ALL 4 injection points (§274.2):
        #        1. pre-send (0 sent, 0 B), 2. mid-read at 8 B (1 sent, 8 B, HTTP 200),
        #        3. during raw_sha256 (1 sent, full bytes, HTTP 200, error_code=ERR_WALLCLOCK_HARD_ABORT),
        #        4. between batch 0 (already reconciled -> keeps OK!) and batch 1!
        def _mk_sigalrm_conn(mode: str, gmap: Dict[str, Any]) -> Callable[..., Any]:
            c_idx = [0]
            class _SR:
                def __init__(self, b: bytes) -> None:
                    self.status = 200; self._b = b; self._pos = 0
                    self._h = {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(b))}
                def getheader(self, k: str, d: Any = None) -> Any:
                    return self._h.get(k, d)
                def read(self, n: int = -1) -> bytes:
                    if mode == "mid_read_8b":
                        if self._pos == 0:
                            self._pos = 8
                            return self._b[:8]
                        signal.raise_signal(signal.SIGALRM)
                    if self._pos >= len(self._b):
                        return b""
                    out = self._b[self._pos:] if n < 0 else self._b[self._pos : self._pos + n]
                    self._pos += len(out)
                    return out
                def close(self) -> None:
                    pass
            class _SC:
                def __init__(self, h: str, p: int, timeout: float = 30.0, context: Any = None) -> None:
                    self._b = b""
                def set_tunnel(self, h: str, p: int, headers: Any = None) -> None:
                    pass
                def request(self, m: str, p: str, body: bytes = b"", headers: Any = None) -> None:
                    i = c_idx[0]; c_idx[0] += 1
                    if mode == "pre_send":
                        signal.raise_signal(signal.SIGALRM)
                    if mode == "between_batches" and i == 1:
                        signal.raise_signal(signal.SIGALRM)
                    ids = json.loads(body.decode("utf-8"))["variables"]["ids"]
                    self._b = json.dumps({"data": {"entries": [gmap[x] for x in ids]}}, separators=(",", ":")).encode("utf-8")
                def getresponse(self) -> _SR:
                    return _SR(self._b)
                def close(self) -> None:
                    pass
            return _SC

        sig_results: Dict[str, bool] = {}
        for smode in ("pre_send", "mid_read_8b", "during_raw_sha", "between_batches"):
            bl_s: List[Dict[str, Any]] = []
            def _sha_raise(b: bytes, _m: str = smode) -> str:
                if _m == "during_raw_sha":
                    signal.raise_signal(signal.SIGALRM)
                return _sha256_bytes(b)
            s_code = None
            try:
                fetch_and_reconcile_pool_per_batch(
                    g2v4=g2v4, g1v2=g1v2, conn_factory=_mk_sigalrm_conn(smode, gql_by_id), env=env_ok,
                    pool_ids=pool_ids, anchors_by_id=anc_by_id, batch_logs_out=bl_s, batch_size=3,
                    total_budget_s=60.0, wall_utc_fn=lambda: "2026-12-30T00:00:00Z",
                    arm_os_hard_watchdog=True, raw_sha_fn=_sha_raise,
                )
            except Step2ASafeError as e:
                s_code = e.code
                # Also verify sanitized failure receipt writes cleanly for every SIGALRM point!
                sf_dir = td_fail / f"sig_{smode}"; sf_dir.mkdir()
                write_step2a_failed_receipt_v2(sf_dir, err=e, script_sha256="0" * 64, batch_logs=bl_s)
                sf_disk = json.loads((sf_dir / "card6_gate2_step2a_failed_receipt_v2_nobody.json").read_text(encoding="utf-8"))
                assert sf_disk["error_code"] == "ERR_WALLCLOCK_HARD_ABORT"
            assert s_code == "ERR_WALLCLOCK_HARD_ABORT"
            if smode == "pre_send":
                sig_results[smode] = (len(bl_s) == 1 and bl_s[0]["post_sent"] is False and bl_s[0]["raw_bytes_len"] == 0 and bl_s[0]["error_code"] == "ERR_WALLCLOCK_HARD_ABORT")
            elif smode == "mid_read_8b":
                sig_results[smode] = (len(bl_s) == 1 and bl_s[0]["post_sent"] is True and bl_s[0]["http_status"] == 200 and bl_s[0]["raw_bytes_len"] == 8 and bl_s[0]["error_code"] == "ERR_WALLCLOCK_HARD_ABORT")
            elif smode == "during_raw_sha":
                sig_results[smode] = (len(bl_s) == 1 and bl_s[0]["post_sent"] is True and bl_s[0]["http_status"] == 200 and bl_s[0]["raw_bytes_len"] > 100 and bl_s[0]["error_code"] == "ERR_WALLCLOCK_HARD_ABORT")
            elif smode == "between_batches":
                sig_results[smode] = (len(bl_s) == 2 and bl_s[0]["reconciled_ok"] is True and bl_s[0]["error_code"] == "OK" and bl_s[1]["post_sent"] is False and bl_s[1]["error_code"] == "ERR_WALLCLOCK_HARD_ABORT")
        sigalrm_preserves_sent = all(sig_results.values())
        assert sigalrm_preserves_sent is True

        # 5. Codex #1 §272.4 Non-blocking evidence check: 3-node (30, 36, 30) RNA pair cache preserves pair-ordered (36, 30)!
        r30 = "GCGAUUCGGACCUUAGCUAGGCUAAUCGGA"
        r36 = r30 + "UCGGAU"
        p_t1, p_t2, p_t3 = _rand_prot(901, 60), _rand_prot(902, 60), _rand_prot(903, 60)
        pe3 = []
        for idx3, (pid3, day3, ps3, rs3) in enumerate([("9Z01", "2025-12-01", p_t1, r30), ("9Z02", "2025-12-02", p_t2, r36), ("9Z03", "2025-12-03", p_t3, r30)]):
            pe3.append({
                "pdb_id": pid3, "release_day_utc": day3,
                "entities": [
                    {"rcsb_entity_id": "1", "norm_poly_type": "proteinChain", "ba1_copies": 1, "seq_len": len(ps3), "canonical_seq": ps3, "canonical_seq_sha256": _sha256_bytes(ps3.encode())},
                    {"rcsb_entity_id": "2", "norm_poly_type": "rnaSequence",  "ba1_copies": 1, "seq_len": len(rs3), "canonical_seq": rs3, "canonical_seq_sha256": _sha256_bytes(rs3.encode())},
                ],
            })
        mm3_ek = {f"{t['pdb_id']}|E1": t["entities"][0]["canonical_seq"] for t in pe3}
        mm3_uid = {k: "PSEQ_" + _sha256_bytes(v.encode())[:16] for k, v in mm3_ek.items()}
        mm3_sha = {mm3_uid[k]: _sha256_bytes(v.encode()) for k, v in mm3_ek.items()}
        mm3_hits = {(u, u): {"qualifies": True, "fident": 1.0} for u in mm3_sha}
        mm3_b = {"search_completed_ok": True, "all_unique_self_hits_verified": True, "n_raw_tsv_rows": 3, "n_qualifying_nonself_directed_hits": 0, "entity_to_unique_prot_id": mm3_uid, "unique_prot_seq_sha256": mm3_sha, "unique_pair_directed_hits": mm3_hits}
        rf3 = {f"{t['pdb_id']}|E2": {"status": "RFAM_CONFIRMED_ZERO_HITS", "rfam_accessions": [], "stdout_query_len_verified": t["entities"][1]["seq_len"], "query_seq_sha256": t["entities"][1]["canonical_seq_sha256"]} for t in pe3}
        g3 = build_full_frame_graph_and_round_robin_quota_v2(g2v4=g2v4, pool_entries=pe3, mmseqs_bundle=mm3_b, rfam_by_rna_ek=rf3, n_cap=3, per_cluster_cap=2)
        e23 = [e for e in g3["positive_edges_evidence"] if e["pair"] == ["9Z02", "9Z03"]][0]
        nw_pair_order_36_30_ok = (e23["rna_nw_hits"][0]["len_1"] == 36 and e23["rna_nw_hits"][0]["len_2"] == 30)
        assert nw_pair_order_36_30_ok is True
        # 6. Short-peptide (L=4, 6, 8, 9) real MMseqs2 --prefilter-mode 2 self-hit & homology regression
        #    (closing Live Attempt #1 `604d0228` where -s 7.5 spaced k-mer span 10 dropped L<=9 peptides!)
        short_ek = {"9S1|E1": "MKTAY", "9S2|E1": "MKTAYIAK", "9S3|E1": "AAAA", "9S4|E1": "GGGGGGGGG", "9S5|E1": p_base}
        mm_short = run_card6_mmseqs2_prot_edges_v2(short_ek)
        u_s1, u_s2 = mm_short["entity_to_unique_prot_id"]["9S1|E1"], mm_short["entity_to_unique_prot_id"]["9S2|E1"]
        short_pep_pf2_ok = (
            mm_short["all_unique_self_hits_verified"] is True
            and mm_short["n_unique_self_hits_verified"] == 5
            and bool(mm_short["unique_pair_directed_hits"].get((u_s1, u_s2), {}).get("qualifies")) is True
        )
        assert short_pep_pf2_ok is True
    finally:
        shutil.rmtree(td_fail, ignore_errors=True)

    return {
        "schema": "phase5_card6_gate2_step2a_offline_mock_audit_v5",
        "evaluation_state": "NOT_YET_EXECUTED",
        "real_card6_data_touched": False,
        "mmseqs_bin_sha256": PINNED_MMSEQS_SHA256,
        "cmscan_bin_sha256": PINNED_CMSCAN_SHA256,
        "mock_pool_count": len(pool_entries),
        "mock_G_frame": gr["G_frame"],
        "mock_enrolled_ids_round_robin": gr["enrolled_ids"],
        "codex1_270_4_to_live_attempt1_closures": {
            "entity_swap_dup_container_asym_null_caught": sec270_1_caught,
            "batch0_drift_halted_before_batch1_with_sent_log": (len(bl_drift) == 1 and bl_drift[0]["post_sent"] is True),
            "batch1_mismatch_preserved_both_batch_logs": (len(bl_b1_miss) == 2 and bl_b1_miss[0]["reconciled_ok"] is True and bl_b1_miss[1]["post_sent"] is True),
            "paired_publish_rollback_zero_orphan": pub_rolled_back,
            "commit_readback_io_rollback_zero_files": commit_rollback_ok,
            "second_mkstemp_io_cleanup_zero_tempfiles": mkstemp2_cleanup_ok,
            "precheck_missing_pressed_cm_index_caught": precheck_missing_idx_caught,
            "sanitized_failed_receipt_verified": failed_receipt_ok,
            "cmscan_nonnumeric_na_evalue_caught": cmscan_na_caught,
            "subproc_permission_error_caught": subproc_perm_caught,
            "real_sigalrm_4points_all_pass": sig_results,
            "nw_cache_pair_order_36_30_verified": nw_pair_order_36_30_ok,
            "empty_mmseqs_tsv_rejected": empty_tsv_caught,
            "cleared_mmseqs_hits_rejected_in_graph": cleared_hits_caught,
            "prelock_e2_prot_35pct_60cov_e002_qualifies": True,
            "short_peptide_pf1_l4_to_l9_verified": short_pep_pf2_ok,
        },
        "ALL_CARD6_GATE2_STEP2A_V5_MOCK_PASS": True,
    }


def write_step2a_failed_receipt_v2(
    out_dir: Path,
    *,
    err: Step2ASafeError,
    script_sha256: str,
    batch_logs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    fail_obj = {
        "schema": "phase5_card6_gate2_step2a_failed_receipt_v2",
        "overall_pass": False,
        "error_code": err.code,
        "failed_stage": err.stage,
        "script_sha256": script_sha256,
        "total_posts_sent": sum(1 for b in batch_logs if b["post_sent"]),
        "total_response_bytes": sum(int(b["raw_bytes_len"]) for b in batch_logs),
        "fetch_batch_logs": batch_logs,
    }
    f_path = out_dir / "card6_gate2_step2a_failed_receipt_v2_nobody.json"
    try:
        f_sha = _write_json_atomic_verified(f_path, fail_obj)
    except Step2ASafeError:
        return {
            "CARD6_GATE2_STEP2A_V3_LIVE_OK": False,
            "error_code": err.code,
            "failed_stage": err.stage,
            "failed_receipt_sha256": None,
            "failed_receipt_write_error": True,
            "total_posts_sent": fail_obj["total_posts_sent"],
            "total_response_bytes": fail_obj["total_response_bytes"],
        }
    return {
        "CARD6_GATE2_STEP2A_V3_LIVE_OK": False,
        "error_code": err.code,
        "failed_stage": err.stage,
        "failed_receipt_sha256": f_sha,
    }


def run_live_card6_gate2_step2a_v2(
    *,
    g2v4: Any,
    g1v2: Any,
    expected_script_sha256: str,
    gate1_json: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    actual_self_sha = _sha256_file(Path(__file__).resolve())
    if actual_self_sha != expected_script_sha256.lower():
        raise Step2ASafeError("ERR_SCRIPT_SELF_SHA_MISMATCH", stage="PRECHECK")
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise Step2ASafeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY", stage="PRECHECK")

    batch_logs: List[Dict[str, Any]] = []
    cur_stage = "PRECHECK"
    try:
        # 1. Pre-check 100% of local pinned files (incl. Rfam.cm + all 4 pressed indexes!) BEFORE any POST!
        deps = verify_all_live_local_dependencies(gate1_path=gate1_json)
        g1 = deps["gate1_anchors"]

        # 2. Per-batch fail-fast fetch & strict Gate 1 proof reconciliation
        cur_stage = "FETCH"
        pool_entries = fetch_and_reconcile_pool_per_batch(
            g2v4=g2v4, g1v2=g1v2, conn_factory=http.client.HTTPSConnection, env=dict(os.environ),
            pool_ids=g1["pool_ids"], anchors_by_id=g1["anchors_by_id"],
            batch_logs_out=batch_logs, batch_size=CARD6_GQL_BATCH_SIZE,
            total_budget_s=180.0, arm_os_hard_watchdog=True,
        )

        # 3. Full-frame MMseqs2 (Pre-Lock E2 exact) + Rfam 14.9 cmscan (E<=1e-5) + RNA NW (>=70%/70%) + Round-Robin k=2
        cur_stage = "MMSEQS_RUN"
        prot_ek = {f"{t['pdb_id']}|E{e['rcsb_entity_id']}": e["canonical_seq"] for t in pool_entries for e in t["entities"] if e["norm_poly_type"] == "proteinChain"}
        rna_ek = {f"{t['pdb_id']}|E{e['rcsb_entity_id']}": e["canonical_seq"] for t in pool_entries for e in t["entities"] if e["norm_poly_type"] == "rnaSequence"}
        mm_bundle = run_card6_mmseqs2_prot_edges_v2(prot_ek)
        cur_stage = "CMSCAN_RUN"
        rfam_by_ek, rfam_meta = run_card6_cmscan_dedup_rfam14_9_v2(
            rna_ek, rfam_cm_path=Path(deps["rfam_cm_path"]), rfam_files_verified_sha256=deps["rfam_files_verified_sha256"],
        )
        cur_stage = "GRAPH_BUILD"
        graph_quota = build_full_frame_graph_and_round_robin_quota_v2(
            g2v4=g2v4, pool_entries=pool_entries, mmseqs_bundle=mm_bundle, rfam_by_rna_ek=rfam_by_ek,
            n_cap=CARD6_N_CAP, per_cluster_cap=CARD6_PER_CLUSTER_CAP,
        )

        cur_stage = "BLIND_MV_VERIFY"
        pool_by_id = {t["pdb_id"]: t for t in pool_entries}
        blind_mv = build_and_verify_card6_blind_model_view_v2(
            enrolled_table=graph_quota["enrolled_table"], pool_by_id=pool_by_id,
            all_pool_pdb_ids=g1["pool_ids"], all_pool_dates=[t["release_day_utc"] for t in pool_entries],
        )
        recon_pool_summary = [
            {
                "pdb_id": t["pdb_id"], "release_day_utc": t["release_day_utc"], "revision_binding": t["revision_binding"],
                "ba1_proof_digest_sha256": t["ba1_proof_digest_sha256"],
                "ba1_total_instances": t["ba1_total_instances"], "total_ba1_len": t["total_ba1_len"],
                "max_rna_len": t["max_rna_len"], "perm_budget": t["perm_budget"],
                "composition_sig_sha256": t["composition_sig_sha256"],
                "prior_contact_primary_tier": t["prior_contact_primary_tier"],
                "entity_digest_map": [
                    {k: e[k] for k in ("local_entity_idx", "rcsb_entity_id", "norm_poly_type", "ba1_copies", "seq_len", "canonical_seq_sha256")}
                    for e in t["entities"]
                ],
            }
            for t in pool_entries
        ]
        recon_obj = {
            "schema": "phase5_card6_gate2_reconciliation_and_cluster_graph_v2",
            "evaluation_state": "NOT_YET_EXECUTED",
            "overall_pass": True,
            "error_code": "OK",
            "script_sha256": actual_self_sha,
            "anchors": {
                "card6_gate1_v2_sha256": PINNED_C6_GATE1_LIVE_SHA256,
                "card6_gate1_v2_script_sha256": PINNED_C6_G1V2_SHA256,
                "card5_g2v4_module_sha256": PINNED_C5_G2V4_SHA256,
                "mmseqs_bin_sha256": PINNED_MMSEQS_SHA256,
                "cmscan_bin_sha256": PINNED_CMSCAN_SHA256,
                "rfam_ledger_sha256": PINNED_RFAM_LEDGER_SHA256,
                "rfam_files_verified_sha256": deps["rfam_files_verified_sha256"],
                "blind_model_view_disk_sha256": None,
            },
            "thresholds": {
                "prot_mmseqs_min_fident": CARD6_PROT_MIN_FIDENT,
                "prot_mmseqs_min_bidir_cov": "1/2 (0.50 exact)",
                "prot_mmseqs_extra_evalue_cutoff": None,
                "prot_mmseqs_graph_scope": "Fixed-version/parameter MMseqs2 returned-hit graph; self-hits verify query completion, not 100% non-self recall",
                "rna_nw_min_ident": "7/10 (0.70 exact)",
                "rna_nw_min_len_ratio": "7/10 (0.70 exact)",
                "rfam14_9_cmscan_max_evalue": CARD6_RFAM_MAX_EVALUE,
                "n_cap": CARD6_N_CAP,
                "per_cluster_cap": CARD6_PER_CLUSTER_CAP,
            },
            "fetch_batch_logs": batch_logs,
            "total_posts_sent": sum(1 for b in batch_logs if b["post_sent"]),
            "total_response_bytes": sum(int(b["raw_bytes_len"]) for b in batch_logs),
            "mmseqs_summary": {
                "query_fa_sha256": mm_bundle["query_fa_sha256"],
                "tsv_sha256": mm_bundle["tsv_sha256"],
                "mmseqs_flags": ["--prefilter-mode", "1", "--min-ungapped-score", "1", "-e", "1e9", "--max-seqs", "1000", "--mask", "0", "--comp-bias-corr", "0"],
                "n_raw_tsv_rows": mm_bundle["n_raw_tsv_rows"],
                "n_entity_keys": mm_bundle["n_entity_keys"],
                "n_unique_proteins": mm_bundle["n_unique_proteins"],
                "n_unique_self_hits_verified": mm_bundle["n_unique_self_hits_verified"],
                "all_unique_self_hits_verified": mm_bundle["all_unique_self_hits_verified"],
                "n_nonself_directed_hits_total": mm_bundle["n_nonself_directed_hits_total"],
                "n_qualifying_nonself_directed_hits": mm_bundle["n_qualifying_nonself_directed_hits"],
            },
            "rfam_cmscan_summary": rfam_meta,
            "full_frame_cluster_and_quota": graph_quota,
            "reconciled_pool_digests": recon_pool_summary,
        }
        cur_stage = "PUBLISH"
        pub = publish_paired_step2a_outputs_atomic(out_dir, blind_mv=blind_mv, recon_obj=recon_obj)
        return {
            "CARD6_GATE2_STEP2A_V3_LIVE_OK": True,
            "N_pool": graph_quota["n_pool"], "G_frame": graph_quota["G_frame"],
            "N_enrolled": graph_quota["N_enrolled"], "G_enrolled": graph_quota["G_enrolled"],
            "enrolled_ids": graph_quota["enrolled_ids"], **pub,
        }
    except Step2ASafeError as e:
        return write_step2a_failed_receipt_v2(out_dir, err=e, script_sha256=actual_self_sha, batch_logs=batch_logs)
    except (OSError, ValueError, UnicodeDecodeError) as e:
        return write_step2a_failed_receipt_v2(
            out_dir, err=Step2ASafeError(f"ERR_STAGE_IO_OR_FORMAT_{cur_stage}", stage=cur_stage),
            script_sha256=actual_self_sha, batch_logs=batch_logs,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock_self_test", action="store_true")
    ap.add_argument("--run_gate2_step2a_real", action="store_true")
    ap.add_argument("--confirm_gate2_clash_only", action="store_true")
    ap.add_argument("--expected_script_sha256", type=str, default=None)
    ap.add_argument("--gate1_json", type=str, default=str(PINNED_C6_GATE1_LIVE_PATH))
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    g2v4 = _load_verified_mod(PINNED_C5_G2V4_PATH, PINNED_C5_G2V4_SHA256, "c5_g2v4_verified")
    g1v2 = _load_verified_mod(PINNED_C6_G1V2_PATH, PINNED_C6_G1V2_SHA256, "c6_g1v2_verified")
    if bool(args.mock_self_test) == bool(args.run_gate2_step2a_real):
        raise RuntimeError("ERR_EXACTLY_ONE_MODE_REQUIRED")

    out_dir = Path(args.out_dir)
    if args.mock_self_test:
        g2v4._block_network_for_offline_mode()
        out_dir.mkdir(parents=True, exist_ok=True)
        res = run_card6_gate2_step2a_v2_mock_self_test(g2v4, g1v2)
        out_p = out_dir / "card6_gate2_step2a_offline_mock_v5_nobody.json"
        sha = _write_json_atomic_verified(out_p, res)
        print(json.dumps({"ALL_CARD6_GATE2_STEP2A_V5_MOCK_PASS": True, "out_path": str(out_p), "sha256": sha}, indent=2))
        return

    if not (args.confirm_gate2_clash_only and args.expected_script_sha256):
        raise RuntimeError("ERR_LIVE_CONFIRMATION_FLAGS_REQUIRED")
    res = run_live_card6_gate2_step2a_v2(
        g2v4=g2v4, g1v2=g1v2,
        expected_script_sha256=args.expected_script_sha256,
        gate1_json=Path(args.gate1_json),
        out_dir=out_dir,
    )
    print(json.dumps(res, indent=2))
    if not res.get("CARD6_GATE2_STEP2A_V3_LIVE_OK"):
        sys.exit(1)


if __name__ == "__main__":
    main()
