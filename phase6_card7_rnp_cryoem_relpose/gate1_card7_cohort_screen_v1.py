#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage III Gate 1 Unified Cohort Construction & Metadata Screening Pipeline (`v1`)
(Implements 100% of `PHASE6_CARD7_PRELOCK_V1_3.md` Section 2 — Metadata ONLY; ZERO Coordinates!)

Strict Execution & Safety Contract:
  1. **Metadata Only / Zero Coordinates**: URL allowlist strictly permits ONLY:
     - `https://search.rcsb.org/rcsbsearch/v2/query`
     - `https://data.rcsb.org/graphql`
     - `https://www.ebi.ac.uk/emdb/api/entry/EMD-*`
     NEVER downloads `.cif`, `.pdb`, `.map`, or `.mrc` files!
  2. **Mandatory Proxy & Unprivileged Execution**:
     - `--run_gate1_live --confirm_gate1_clash_only`: requires UID/GID `65534:65534` (`nobody`),
       `CUDA_VISIBLE_DEVICES=""`, `-I -B`, strictly routes ALL outbound requests through Clash
       (`http://127.0.0.1:7890`) with zero direct fallback!
     - `--mock_self_test`: hard-blocks ALL network sockets at runtime (`ERR_NETWORK_BLOCKED_IN_OFFLINE_MOCK`),
       uses 100% synthetic HTTP fixtures + real local pinned tools (`nodes.dmp`, `MMseqs2`, `cmscan`,
       Protenix `SampleDictToFeatures`, `LocalRel v3` `26fdef6b`).
  3. **Full Pre-Lock v1.3 §2 Compliance**:
     - Exhaustive RCSB pagination (`start/rows` reconciled to `total_count`) across `2021-10-01..snapshot`
       with ZERO size or DNA pre-cut in the search query (preserving full-frame homology bridges!).
     - Exact 80-ID historical exposed ledger (`exposed56 U card5_12 U card6_12` + verified `obs_spr`
       aliases) loaded into the unified full-frame protein graph BEFORE filtering!
     - 4-way protein homology graph (`RCSB 30% U MMseqs2 30% bidir cov>=1/2 U Pfam U UniProt`) with
       100% full-length MMseqs2 self-hit proof & unannotated-singleton quarantine; RNA Rfam + 70%
       identity recorded strictly in a separate annotation column!
     - Zero silent dropping of non-polymers or modified residues; exact Protenix `SampleDictToFeatures`
       `<= 1024` tokenization + pinned `LocalRel v3` (`26fdef6b`) canonical topology verification!
     - All-linked EMDB metadata QC (exact 2 distinct half-maps, verified FSC-0.143 `<= 4.5 Å`, `singleParticle`,
       `C1`, non-focused/non-subtracted, unit-normalized imaged-sample MW consistency `[0.50, 2.00]`,
       voxel `<= 3.0 Å`).
     - Unique per-family representative by exact 4-key tuple:
       `(Fraction(fsc0143_res), -int(release_yyyymmdd), pdb_id, emdb_numeric_id)` + ZERO backfill!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nobody")
os.environ.setdefault(
    "PROTENIX_ROOT_DIR",
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root",
)

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"

CLASH_PROXY = "http://127.0.0.1:7890"

# Cryptographically pinned local tools & historical exposure ledgers
PINNED_NODES_DMP = CARD5_DIR / "gate1_ncbi_taxonomy_ref" / "nodes.dmp"
PINNED_NODES_DMP_SHA256 = "8730c6884e1264b128b9b6c273a0529e0dea4483a150a105d5c662497988ea96"

PINNED_MMSEQS_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "openfold3" / "bin" / "mmseqs"
PINNED_MMSEQS_SHA256 = "d6d1bf1b50c095eb0cb66f685a7fb1d9b8b69497e1e88416fd48f28e313cc773"

PINNED_CMSCAN_BIN = ROOT / "rmsa" / "builds" / "infernal-1.1.3-native" / "bin" / "cmscan"
PINNED_CMSCAN_SHA256 = "e66dfff14a8398ff5c9c358984a31f45d673ffd469a7db79799e244f49755b23"

PINNED_RFAM_LEDGER = CARD5_DIR / "gate2_rfam14_9_provenance_ledger.json"
PINNED_RFAM_LEDGER_SHA256 = "3d2889549d36d41ce2d37f988f07a5a6adfa9f6d6c5c46a0d9acee0a74039a92"
REQUIRED_RFAM_CM_FILES: Tuple[str, ...] = ("Rfam.cm", "Rfam.cm.i1f", "Rfam.cm.i1i", "Rfam.cm.i1m", "Rfam.cm.i1p")

PINNED_LOCALREL_V3_PY = CARD6_DIR / "localrel_v3_card6_v3.py"
PINNED_LOCALREL_V3_SHA256 = "26fdef6bec7e67c91976630842c5c94f925d1c46b9f4fb61054baf1a812908ce"

PINNED_EXP56_JSON = CARD5_DIR / "live_enrich56_v4_out" / "exposed56_enrichment_live_v4_nobody.json"
PINNED_EXP56_SHA256 = "79dc8e77f5dc099333446890264a827c60b137dcbc451222ff58031362cf499f"

PINNED_CARD5_G1_JSON = CARD5_DIR / "live_gate1_v6_out" / "gate1_full_window_live_v6_nobody.json"
PINNED_CARD5_G1_SHA256 = "b6ff10614c8324234cab3f1bda1e1668bbf7bde043f90509ba45451d454c6cff"

PINNED_CARD6_2A_JSON = CARD6_DIR / "live_gate2_step2a_v5_out" / "card6_gate2_reconciliation_and_cluster_graph_v2_nobody.json"
PINNED_CARD6_2A_SHA256 = "4f95ad9773e9a798b75387704fb4b36cf5a00c9c36e94a12489723c8ef17bbff"

# Pre-Lock v1.3 §2 Hard Constants
CARD7_WINDOW_START_DATE = "2021-10-01"
CARD7_TRACK1_MIN_DATE = "2025-07-01"
CARD7_MAX_TOTAL_TOKENS = 1024
CARD7_MIN_RNA_LEN = 15
CARD7_MAX_FSC0143_RES_A = Fraction(9, 2)  # exact 4.5 Å
CARD7_MAX_EVAL_VOXEL_A = Fraction(3, 1)   # exact 3.0 Å
CARD7_MW_RATIO_MIN = Fraction(1, 2)       # exact 0.50
CARD7_MW_RATIO_MAX = Fraction(2, 1)       # exact 2.00
CARD7_MIN_CONFIRMATORY_G = 6
CARD7_PROT_MIN_FIDENT = 0.30
CARD7_PROT_MIN_COV_NUM = 1
CARD7_PROT_MIN_COV_DEN = 2
CARD7_RNA_MIN_IDENT_NUM = 7
CARD7_RNA_MIN_IDENT_DEN = 10
CARD7_RNA_MIN_LEN_RATIO_NUM = 7
CARD7_RNA_MIN_LEN_RATIO_DEN = 10
CARD7_RFAM_MAX_EVALUE = 1e-5

CANONICAL_AA_20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
CANONICAL_RNA_4 = frozenset("ACGU")
_AA1_TO_AA3: Dict[str, str] = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}
# Exact average residue masses (Da) for sequence MW consistency check against EMDB sample MW
_AA_RES_MASS_DA: Dict[str, float] = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388,
    "E": 129.1155, "Q": 128.1307, "G": 57.0519, "H": 137.1411, "I": 113.1594,
    "L": 113.1594, "K": 128.1741, "M": 131.1926, "F": 147.1766, "P": 97.1167,
    "S": 87.0782, "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}
_RNA_RES_MASS_DA: Dict[str, float] = {"A": 329.206, "C": 305.181, "G": 345.205, "U": 306.166}

_RE_EMDB_ID = re.compile(r"^EMD-(\d+)$")
_RE_ISO_DAY = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_RE_FSC0143 = re.compile(r"0\.143")
_RE_RFAM_ACC = re.compile(r"^RF[0-9]{5}$")
_RE_CMSCAN_QUERY = re.compile(r"^Query:\s+(\S+)\s+\[L=(\d+)\]\s*$")
_RE_ALLOWED_URLS = re.compile(
    r"^(https://search\.rcsb\.org/rcsbsearch/v2/query"
    r"|https://data\.rcsb\.org/graphql"
    r"|https://www\.ebi\.ac\.uk/emdb/api/entry/EMD-\d+)$"
)

VIRAL_RE = re.compile(
    r"\b(virus|viral|phage|bacteriophage|coronavirus|sars-cov|hiv-?1|influenza|ebola|"
    r"dengue|zika|hepatitis|poliovirus|reovirus|rotavirus|flavivirus|retrovirus|"
    r"lentivirus|paramyxovirus|rhabdovirus|arenavirus|bunyavirus|filovirus|poxvirus|"
    r"herpesvirus|adenovirus|picornavirus|alphavirus|togavirus|calicivirus|norovirus|"
    r"tobacco mosaic|turnip yellow|brome mosaic|vesicular stomatitis|rabies|measles|"
    r"mumps|nipah|hendra|lassa|machupo|hantaan|marburg|chikungunya|sindbis|semliki|"
    r"bluetongue|orbivirus|cypovirus|birnavirus|totivirus|levivirus|ms2|qbeta|phi29|"
    r"phi6|t7 phage|lambda phage)\b",
    re.IGNORECASE,
)

ANTIBODY_FAB_RE = re.compile(
    r"\b(fab|f\(ab'\)|antibody|immunoglobulin|nanobody|scfv|vhh|monobody|megabody|"
    r"legobody|sybody|heavy\s+chain|light\s+chain|ig[gmakde])\b",
    re.IGNORECASE,
)

FOCUSED_MAP_RE = re.compile(
    r"\b(focused|local\s+refinement|locally\s+refined|signal\s+subtract|subtracted|"
    r"composite\s+map|consensus\s+mask|body\s+\d+|sub-?region|masked\s+refinement|"
    r"multibody|multi-body)\b",
    re.IGNORECASE,
)

GQL_ENTRY_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_accession_info { initial_release_date }
    rcsb_entry_container_identifiers { emdb_ids }
    rcsb_entry_info {
      resolution_combined
      polymer_entity_count_protein
      polymer_entity_count_RNA
      polymer_entity_count_DNA
      assembly_count
    }
    struct { title }
    struct_keywords { pdbx_keywords text }
    assemblies {
      rcsb_assembly_container_identifiers { assembly_id }
      rcsb_assembly_info {
        polymer_entity_count
        polymer_entity_count_protein
        polymer_entity_count_RNA
        polymer_entity_count_DNA
        polymer_entity_instance_count
        polymer_entity_instance_count_protein
        polymer_entity_instance_count_RNA
        polymer_entity_instance_count_DNA
        nonpolymer_entity_instance_count
        polymer_monomer_count
      }
      polymer_entity_instances {
        rcsb_polymer_entity_instance_container_identifiers { entity_id asym_id }
      }
      nonpolymer_entity_instances {
        rcsb_nonpolymer_entity_instance_container_identifiers { entity_id asym_id comp_id }
      }
    }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers {
        entity_id
        asym_ids
        uniprot_ids
      }
      entity_poly {
        type
        rcsb_sample_sequence_length
        rcsb_non_std_monomer_count
        pdbx_seq_one_letter_code
        pdbx_seq_one_letter_code_can
      }
      rcsb_polymer_entity { pdbx_description }
      rcsb_entity_source_organism { ncbi_taxonomy_id scientific_name }
      rcsb_cluster_membership { cluster_id identity }
      rcsb_polymer_entity_annotation { type annotation_id }
    }
    nonpolymer_entities {
      rcsb_nonpolymer_entity_container_identifiers { entity_id }
      nonpolymer_comp {
        chem_comp { id }
        rcsb_chem_comp_info { atom_count_heavy }
      }
    }
  }
}
"""


class Gate1Card7Error(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_clean_nonws_id(val: Any) -> bool:
    return type(val) is str and len(val) > 0 and (val == val.strip()) and (not any(ch.isspace() for ch in val))


def strict_nonneg_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise Gate1Card7Error(f"ERR_INVALID_NONNEG_INT_{label}: {val!r}")
    return int(val)


def parse_exact_positive_fraction(val: Any) -> Optional[Fraction]:
    if isinstance(val, dict):
        val = val.get("valueOf_")
    if val is None or isinstance(val, bool):
        return None
    try:
        d = Decimal(str(val).strip())
    except (InvalidOperation, ValueError):
        return None
    if not d.is_finite() or d <= 0:
        return None
    return Fraction(d)


def parse_emdb_numeric_id(emdb_id: str) -> Optional[int]:
    if not is_clean_nonws_id(emdb_id):
        return None
    m = _RE_EMDB_ID.fullmatch(emdb_id.upper())
    return int(m.group(1)) if m else None


def install_offline_network_block() -> None:
    class _BlockedSocket:
        def __init__(self, *args, **kwargs):
            raise Gate1Card7Error("ERR_NETWORK_BLOCKED_IN_OFFLINE_MOCK")

    def _blocked_fn(*args, **kwargs):
        raise Gate1Card7Error("ERR_NETWORK_BLOCKED_IN_OFFLINE_MOCK")

    socket.socket = _BlockedSocket  # type: ignore[assignment]
    socket.create_connection = _blocked_fn  # type: ignore[assignment]
    urllib.request.urlopen = _blocked_fn  # type: ignore[assignment]


def assert_metadata_only_url(url: str) -> None:
    if not isinstance(url, str) or not _RE_ALLOWED_URLS.fullmatch(url):
        raise Gate1Card7Error(f"ERR_URL_FORBIDDEN_BY_METADATA_ALLOWLIST: {url!r}")


def build_clash_http_transport() -> Callable[[str, Optional[Dict[str, Any]]], Any]:
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": CLASH_PROXY, "https": CLASH_PROXY})
    )

    def _transport(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        assert_metadata_only_url(url)
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json", "User-Agent": "card7-gate1-v1/1.0"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, data=data, headers=headers)
                with opener.open(req, timeout=45) as resp:
                    return json.loads(resp.read().decode("utf-8", errors="strict"))
            except Exception as exc:
                if attempt == 2:
                    raise Gate1Card7Error(f"ERR_HTTP_FETCH_FAILED: {url} -> {exc}") from exc
                time.sleep(1.0 * (attempt + 1))

    return _transport


def load_ncbi_nodes_dmp(nodes_path: Path = PINNED_NODES_DMP, expected_sha: Optional[str] = PINNED_NODES_DMP_SHA256) -> Dict[int, int]:
    if expected_sha is not None and sha256_file(nodes_path) != expected_sha.lower():
        raise Gate1Card7Error("ERR_NODES_DMP_SHA_MISMATCH")
    parents: Dict[int, int] = {}
    with nodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split("\t|\t", 2)
            if len(parts) >= 2:
                parents[int(parts[0].strip())] = int(parts[1].strip())
    return parents


def is_viral_taxid(tid: int, parents: Dict[int, int]) -> bool:
    cur = int(tid)
    seen: Set[int] = set()
    while cur not in seen:
        if cur == 10239:
            return True
        if cur == 1 or cur not in parents:
            return False
        seen.add(cur)
        cur = parents[cur]
    return False


def load_pinned_historical_80_ledger(
    exp56_path: Path = PINNED_EXP56_JSON,
    card5_path: Path = PINNED_CARD5_G1_JSON,
    card6_path: Path = PINNED_CARD6_2A_JSON,
    *,
    verify_shas: bool = True,
) -> Dict[str, Any]:
    if verify_shas:
        if sha256_file(exp56_path) != PINNED_EXP56_SHA256:
            raise Gate1Card7Error("ERR_EXP56_SHA_MISMATCH")
        if sha256_file(card5_path) != PINNED_CARD5_G1_SHA256:
            raise Gate1Card7Error("ERR_CARD5_G1_SHA_MISMATCH")
        if sha256_file(card6_path) != PINNED_CARD6_2A_SHA256:
            raise Gate1Card7Error("ERR_CARD6_2A_SHA_MISMATCH")
    e56_d = json.loads(exp56_path.read_text(encoding="utf-8"))
    c5_d = json.loads(card5_path.read_text(encoding="utf-8"))
    c6_d = json.loads(card6_path.read_text(encoding="utf-8"))

    s56: Set[str] = set()
    aliases: Set[str] = set()
    for r in e56_d["enriched_entries"]:
        cid = str(r["canonical_pdb_id"]).upper()
        s56.add(cid)
        for edge in (r.get("obs_spr_alias_edges") or []):
            if isinstance(edge, (list, tuple)):
                for x in edge:
                    if is_clean_nonws_id(x):
                        aliases.add(x.upper())
            elif isinstance(edge, dict):
                for k in ("obsolete_id", "superseding_id", "from_id", "to_id", "pdb_id"):
                    if is_clean_nonws_id(edge.get(k)):
                        aliases.add(str(edge[k]).upper())
            elif is_clean_nonws_id(edge):
                aliases.add(str(edge).upper())

    s5 = {str(x).upper() for x in c5_d["track2_ledger56_desc"]["enrolled_ids"]}
    s6 = {str(x).upper() for x in c6_d["full_frame_cluster_and_quota"]["enrolled_ids"]}
    if len(s56) != 56 or len(s5) != 12 or len(s6) != 12:
        raise Gate1Card7Error(f"ERR_HISTORICAL_LEDGER_COUNTS_INVALID: {len(s56)}/{len(s5)}/{len(s6)}")
    canonical_80 = s56 | s5 | s6
    if len(canonical_80) != 80:
        raise Gate1Card7Error(f"ERR_HISTORICAL_LEDGER_UNION_NOT_80: {len(canonical_80)}")
    return {
        "exposed56": sorted(s56),
        "card5_12": sorted(s5),
        "card6_12": sorted(s6),
        "canonical_80": sorted(canonical_80),
        "all_ids_including_aliases": sorted(canonical_80 | aliases),
    }


def fetch_exhaustive_rcsb_rnp_ids(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    *,
    rows_per_page: int = 500,
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Paginates RCSB Search v2 to 100% of `total_count` across ALL Cryo-EM entries released on/after
    `2021-10-01` with `protein >= 1` and `RNA >= 1` (ZERO size pre-cut and ZERO DNA pre-cut so
    every complex remains available as a unified full-frame homology bridge!).
    """
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    collected: List[str] = []
    seen: Set[str] = set()
    start = 0
    expected_total: Optional[int] = None
    pages = 0

    while True:
        payload = {
            "query": {
                "type": "group",
                "logical_operator": "and",
                "nodes": [
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "ELECTRON MICROSCOPY"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater", "value": "2021-09-30T23:59:59Z"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "greater_or_equal", "value": 1}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_RNA", "operator": "greater_or_equal", "value": 1}},
                ],
            },
            "return_type": "entry",
            "request_options": {
                "paginate": {"start": start, "rows": int(rows_per_page)},
                "sort": [{"sort_by": "rcsb_accession_info.initial_release_date", "direction": "asc"}],
            },
        }
        resp = transport(url, payload)
        if not isinstance(resp, dict):
            raise Gate1Card7Error("ERR_RCSB_SEARCH_NON_DICT")
        tot = resp.get("total_count")
        if isinstance(tot, bool) or not isinstance(tot, int) or tot < 0:
            raise Gate1Card7Error(f"ERR_RCSB_SEARCH_BAD_TOTAL_COUNT: {tot!r}")
        if expected_total is None:
            expected_total = tot
        elif tot != expected_total:
            raise Gate1Card7Error(f"ERR_RCSB_SEARCH_DRIFTING_TOTAL_COUNT: {expected_total} -> {tot}")
        rset = resp.get("result_set")
        if rset is None and tot == 0:
            rset = []
        if not isinstance(rset, list):
            raise Gate1Card7Error("ERR_RCSB_SEARCH_BAD_RESULT_SET")
        pages += 1
        for item in rset:
            if not isinstance(item, dict) or not is_clean_nonws_id(item.get("identifier")):
                raise Gate1Card7Error(f"ERR_RCSB_SEARCH_BAD_ID: {item!r}")
            pid = item["identifier"].upper()
            if pid in seen:
                raise Gate1Card7Error(f"ERR_RCSB_SEARCH_DUPLICATE_ID: {pid}")
            seen.add(pid)
            collected.append(pid)
        start += len(rset)
        if start >= expected_total:
            break
        if len(rset) == 0:
            raise Gate1Card7Error(f"ERR_RCSB_SEARCH_PREMATURE_EMPTY_PAGE: {start}/{expected_total}")

    if len(collected) != expected_total:
        raise Gate1Card7Error(f"ERR_RCSB_SEARCH_INCOMPLETE_RECONCILIATION: {len(collected)} != {expected_total}")
    return sorted(collected), {"total_count": expected_total, "pages_fetched": pages, "rows_per_page": int(rows_per_page)}


def fetch_reconciled_graphql_entries(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    ids: Sequence[str],
    *,
    batch_size: int = 50,
    allow_missing_obsolete_ids: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    url = "https://data.rcsb.org/graphql"
    req_ids = sorted({str(x).upper() for x in ids})
    for x in req_ids:
        if not is_clean_nonws_id(x):
            raise Gate1Card7Error(f"ERR_BAD_GQL_REQ_ID: {x!r}")
    out: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(req_ids), int(batch_size)):
        batch = req_ids[i : i + int(batch_size)]
        resp = transport(url, {"query": GQL_ENTRY_QUERY, "variables": {"ids": batch}})
        if not isinstance(resp, dict) or not isinstance(resp.get("data"), dict):
            raise Gate1Card7Error("ERR_GQL_MALFORMED_RESPONSE")
        if resp.get("errors"):
            raise Gate1Card7Error(f"ERR_GQL_ERRORS: {str(resp['errors'])[:200]}")
        entries = resp["data"].get("entries")
        if not isinstance(entries, list):
            raise Gate1Card7Error("ERR_GQL_ENTRIES_NOT_LIST")
        for ent in entries:
            if ent is None:
                continue
            pid = ent.get("rcsb_id")
            if not is_clean_nonws_id(pid):
                raise Gate1Card7Error(f"ERR_GQL_BAD_RCSB_ID: {pid!r}")
            pid_u = pid.upper()
            if pid_u in out:
                raise Gate1Card7Error(f"ERR_GQL_DUPLICATE_ENTRY: {pid_u}")
            out[pid_u] = ent

    allowed_miss = allow_missing_obsolete_ids or set()
    missing = sorted(set(req_ids) - set(out.keys()) - allowed_miss)
    if missing:
        raise Gate1Card7Error(f"ERR_GRAPHQL_MISSING_IDS: {missing[:10]} (n={len(missing)})")
    return out


def compute_exact_ba1_mw_kda(prot_seq: str, rna_seq: str) -> float:
    mw_prot = sum(_AA_RES_MASS_DA[c] for c in prot_seq) + 18.015
    mw_rna = sum(_RNA_RES_MASS_DA[c] for c in rna_seq) + 18.015
    return (mw_prot + mw_rna) / 1000.0


def parse_and_screen_entry_metadata(
    ent: Dict[str, Any],
    ncbi_parents: Dict[int, int],
) -> Dict[str, Any]:
    """
    Strictly validates a single RCSB GraphQL entry record (fail-closed on None/missing/malformed
    fields) and extracts BOTH unified-graph protein/RNA homology keys AND Track-1 pre-EMDB screening!
    """
    pid = str(ent["rcsb_id"]).upper()
    acc = ent.get("rcsb_accession_info") or {}
    rel_raw = acc.get("initial_release_date")
    rel_day = str(rel_raw)[:10] if isinstance(rel_raw, str) and len(rel_raw) >= 10 else ""
    rel_day_ok = bool(_RE_ISO_DAY.fullmatch(rel_day))

    cid_blk = ent.get("rcsb_entry_container_identifiers") or {}
    raw_emdbs = cid_blk.get("emdb_ids") or []
    emdb_ids: List[str] = []
    for x in raw_emdbs:
        if is_clean_nonws_id(x) and parse_emdb_numeric_id(x) is not None:
            emdb_ids.append(x.upper())
    emdb_ids = sorted(set(emdb_ids), key=lambda s: parse_emdb_numeric_id(s) or 0)

    title = str((ent.get("struct") or {}).get("title") or "")
    kw_blk = ent.get("struct_keywords") or {}
    kw_txt = str(kw_blk.get("pdbx_keywords") or "") + " " + str(kw_blk.get("text") or "")

    # Extract polymer entities (always extracted for full-frame graph even if entry fails Track-1 filters!)
    poly_ents = ent.get("polymer_entities")
    if not isinstance(poly_ents, list) or len(poly_ents) == 0:
        return {
            "pdb_id": pid, "release_date": rel_day, "emdb_ids": emdb_ids,
            "pre_emdb_status": "ELIGIBILITY_UNKNOWN_MISSING_POLYMER_ENTITIES",
            "prot_seqs_by_eid": {}, "rna_seqs_by_eid": {},
            "prot_clusters_30": [], "prot_pfams": [], "prot_uniprots": [],
            "prot_annotated_externally": False, "has_valid_prot_seq": False,
        }

    prot_seqs_by_eid: Dict[str, str] = {}
    rna_seqs_by_eid: Dict[str, str] = {}
    prot_raw_seqs_by_eid: Dict[str, str] = {}
    rna_raw_seqs_by_eid: Dict[str, str] = {}
    prot_nonstd_by_eid: Dict[str, int] = {}
    rna_nonstd_by_eid: Dict[str, int] = {}
    prot_clusters_30: Set[int] = set()
    prot_pfams: Set[str] = set()
    prot_uniprots: Set[str] = set()

    has_forbidden_poly_type = False
    is_viral = bool(VIRAL_RE.search(title) or VIRAL_RE.search(kw_txt))
    is_antibody_fab = bool(ANTIBODY_FAB_RE.search(title) or ANTIBODY_FAB_RE.search(kw_txt))
    missing_taxonomy = False
    missing_seq_or_len = False
    seen_eids: Set[str] = set()

    for pe in poly_ents:
        if not isinstance(pe, dict):
            missing_seq_or_len = True
            continue
        pcid = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        eid = pcid.get("entity_id")
        if not is_clean_nonws_id(eid) or eid in seen_eids:
            return {
                "pdb_id": pid, "release_date": rel_day, "emdb_ids": emdb_ids,
                "pre_emdb_status": "ELIGIBILITY_UNKNOWN_INVALID_OR_DUP_ENTITY_ID",
                "prot_seqs_by_eid": {}, "rna_seqs_by_eid": {},
                "prot_clusters_30": [], "prot_pfams": [], "prot_uniprots": [],
                "prot_annotated_externally": False, "has_valid_prot_seq": False,
            }
        seen_eids.add(eid)
        ep = pe.get("entity_poly") or {}
        ptype = str(ep.get("type") or "")
        desc = str((pe.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "")
        if VIRAL_RE.search(desc):
            is_viral = True
        if ANTIBODY_FAB_RE.search(desc):
            is_antibody_fab = True

        orgs = pe.get("rcsb_entity_source_organism")
        if not isinstance(orgs, list) or len(orgs) == 0:
            missing_taxonomy = True
        else:
            ent_has_taxid = False
            for org in orgs:
                if not isinstance(org, dict):
                    continue
                sname = str(org.get("scientific_name") or "")
                if VIRAL_RE.search(sname):
                    is_viral = True
                tid = org.get("ncbi_taxonomy_id")
                if tid is not None and not isinstance(tid, bool) and isinstance(tid, int) and tid > 0:
                    ent_has_taxid = True
                    if is_viral_taxid(tid, ncbi_parents):
                        is_viral = True
            if not ent_has_taxid:
                missing_taxonomy = True

        seq_can = ep.get("pdbx_seq_one_letter_code_can")
        seq_raw = ep.get("pdbx_seq_one_letter_code")
        seq_len_field = ep.get("rcsb_sample_sequence_length")
        nonstd_cnt = ep.get("rcsb_non_std_monomer_count")

        clean_can = re.sub(r"\s+", "", str(seq_can or "")).upper()
        clean_raw = re.sub(r"\s+", "", str(seq_raw or "")).upper()
        if not clean_can or isinstance(seq_len_field, bool) or not isinstance(seq_len_field, int) or seq_len_field <= 0:
            missing_seq_or_len = True
        if isinstance(nonstd_cnt, bool) or not isinstance(nonstd_cnt, int) or nonstd_cnt < 0:
            nonstd_int = -1
        else:
            nonstd_int = int(nonstd_cnt)

        if ptype == "polypeptide(L)":
            if clean_can:
                prot_seqs_by_eid[eid] = clean_can
            prot_raw_seqs_by_eid[eid] = clean_raw
            prot_nonstd_by_eid[eid] = nonstd_int
            for cm in (pe.get("rcsb_cluster_membership") or []):
                if isinstance(cm, dict) and cm.get("identity") == 30 and isinstance(cm.get("cluster_id"), int):
                    prot_clusters_30.add(int(cm["cluster_id"]))
            for up in (pcid.get("uniprot_ids") or []):
                if is_clean_nonws_id(up):
                    prot_uniprots.add(up.upper())
            for ann in (pe.get("rcsb_polymer_entity_annotation") or []):
                if isinstance(ann, dict) and str(ann.get("type") or "").upper() == "PFAM" and is_clean_nonws_id(ann.get("annotation_id")):
                    prot_pfams.add(str(ann["annotation_id"]).upper())
        elif ptype == "polyribonucleotide":
            if clean_can:
                rna_seqs_by_eid[eid] = clean_can
            rna_raw_seqs_by_eid[eid] = clean_raw
            rna_nonstd_by_eid[eid] = nonstd_int
        else:
            has_forbidden_poly_type = True

    # Build nonpolymer heavy-atom lookup
    nonpoly_heavy_by_eid: Dict[str, Tuple[str, int]] = {}
    for npe in (ent.get("nonpolymer_entities") or []):
        if not isinstance(npe, dict):
            continue
        neid = (npe.get("rcsb_nonpolymer_entity_container_identifiers") or {}).get("entity_id")
        ncomp = npe.get("nonpolymer_comp") or {}
        ccd = str((ncomp.get("chem_comp") or {}).get("id") or "")
        ah = (ncomp.get("rcsb_chem_comp_info") or {}).get("atom_count_heavy")
        if is_clean_nonws_id(neid) and isinstance(ah, int) and not isinstance(ah, bool) and ah >= 0:
            nonpoly_heavy_by_eid[neid] = (ccd, int(ah))

    # Locate BA1 strictly
    ba1_obj = None
    for a in (ent.get("assemblies") or []):
        if isinstance(a, dict) and str((a.get("rcsb_assembly_container_identifiers") or {}).get("assembly_id")) == "1":
            ba1_obj = a
            break

    base_rec: Dict[str, Any] = {
        "pdb_id": pid,
        "release_date": rel_day,
        "post_2025_07_01": (rel_day_ok and rel_day >= CARD7_TRACK1_MIN_DATE),
        "emdb_ids": emdb_ids,
        "title": title[:200],
        "prot_seqs_by_eid": prot_seqs_by_eid,
        "rna_seqs_by_eid": rna_seqs_by_eid,
        "prot_clusters_30": sorted(prot_clusters_30),
        "prot_pfams": sorted(prot_pfams),
        "prot_uniprots": sorted(prot_uniprots),
        "prot_annotated_externally": bool(prot_clusters_30 or prot_pfams or prot_uniprots),
        "has_valid_prot_seq": bool(len(prot_seqs_by_eid) > 0),
        "is_viral": is_viral,
        "is_antibody_fab": is_antibody_fab,
        "missing_taxonomy": missing_taxonomy,
    }

    # Priority-ordered screening for Track-1 pre-EMDB candidacy
    if not rel_day_ok:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_INVALID_RELEASE_DATE"
        return base_rec
    if is_viral:
        base_rec["pre_emdb_status"] = "EXCLUDED_VIRAL"
        return base_rec
    if missing_taxonomy:
        base_rec["pre_emdb_status"] = "QUARANTINED_UNKNOWN_TAXONOMY"
        return base_rec
    if is_antibody_fab:
        base_rec["pre_emdb_status"] = "EXCLUDED_ANTIBODY_FAB_BINDER"
        return base_rec
    if has_forbidden_poly_type:
        base_rec["pre_emdb_status"] = "EXCLUDED_DNA_OR_FORBIDDEN_POLYMER"
        return base_rec
    if missing_seq_or_len:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_MISSING_SEQ_OR_LEN"
        return base_rec
    if not emdb_ids:
        base_rec["pre_emdb_status"] = "EXCLUDED_NO_EMDB_ID"
        return base_rec
    if ba1_obj is None:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_NO_BA1"
        return base_rec

    ainfo = ba1_obj.get("rcsb_assembly_info") or {}
    try:
        n_p_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count_protein"), "ba1_prot_inst")
        n_r_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count_RNA"), "ba1_rna_inst")
        n_d_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count_DNA"), "ba1_dna_inst")
        n_tot_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count"), "ba1_tot_inst")
        n_nonpoly_inst = strict_nonneg_int(ainfo.get("nonpolymer_entity_instance_count"), "ba1_nonpoly_inst")
    except Gate1Card7Error:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BAD_BA1_COUNTS"
        return base_rec

    if n_d_inst > 0:
        base_rec["pre_emdb_status"] = "EXCLUDED_BA1_CONTAINS_DNA"
        return base_rec
    if n_tot_inst != (n_p_inst + n_r_inst):
        base_rec["pre_emdb_status"] = "EXCLUDED_BA1_MIXED_POLYMER_INSTANCES"
        return base_rec

    # Reconcile BA1 exact polymer_entity_instances (Path P1!)
    p_insts = ba1_obj.get("polymer_entity_instances")
    if not isinstance(p_insts, list) or len(p_insts) != n_tot_inst:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_INSTANCE_MISMATCH"
        return base_rec
    ba1_prot_eids: List[str] = []
    ba1_rna_eids: List[str] = []
    seen_asyms: Set[str] = set()
    for inst in p_insts:
        ic = (inst or {}).get("rcsb_polymer_entity_instance_container_identifiers") or {}
        ieid = ic.get("entity_id")
        iasym = ic.get("asym_id")
        if not is_clean_nonws_id(ieid) or not is_clean_nonws_id(iasym) or iasym in seen_asyms:
            base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_BAD_INSTANCE_ID"
            return base_rec
        seen_asyms.add(iasym)
        if ieid in prot_seqs_by_eid:
            ba1_prot_eids.append(ieid)
        elif ieid in rna_seqs_by_eid:
            ba1_rna_eids.append(ieid)
        else:
            base_rec["pre_emdb_status"] = "EXCLUDED_BA1_UNKNOWN_OR_FORBIDDEN_ENTITY"
            return base_rec

    if len(ba1_prot_eids) != n_p_inst or len(ba1_rna_eids) != n_r_inst:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_STOICH_CONTRADICTION"
        return base_rec

    base_rec["ba1_prot_chains"] = n_p_inst
    base_rec["ba1_rna_chains"] = n_r_inst
    base_rec["ba1_nonpoly_instance_count"] = n_nonpoly_inst

    # Inspect BA1 non-polymer instances (never silently drop!)
    np_insts = ba1_obj.get("nonpolymer_entity_instances")
    if n_nonpoly_inst > 0:
        ccd_list: List[str] = []
        est_np_atoms = 0
        if isinstance(np_insts, list):
            for npi in np_insts:
                nc = (npi or {}).get("rcsb_nonpolymer_entity_instance_container_identifiers") or {}
                cid_np = str(nc.get("comp_id") or "")
                neid_np = str(nc.get("entity_id") or "")
                if cid_np:
                    ccd_list.append(cid_np)
                if neid_np in nonpoly_heavy_by_eid:
                    est_np_atoms += nonpoly_heavy_by_eid[neid_np][1]
        base_rec["ba1_nonpoly_ccd_ids"] = sorted(ccd_list)
        base_rec["ba1_nonpoly_heavy_atoms"] = est_np_atoms

    if not (n_p_inst == 1 and n_r_inst == 1):
        base_rec["pre_emdb_status"] = f"EXCLUDED_NON_1P1R_STOICH_{n_p_inst}P_{n_r_inst}R"
        return base_rec

    p_eid = ba1_prot_eids[0]
    r_eid = ba1_rna_eids[0]
    p_seq = prot_seqs_by_eid[p_eid]
    r_seq = rna_seqs_by_eid[r_eid]
    p_raw = prot_raw_seqs_by_eid[p_eid]
    r_raw = rna_raw_seqs_by_eid[r_eid]
    base_rec["ba1_prot_eid"] = p_eid
    base_rec["ba1_rna_eid"] = r_eid
    base_rec["ba1_prot_seq"] = p_seq
    base_rec["ba1_rna_seq"] = r_seq
    base_rec["ba1_prot_len"] = len(p_seq)
    base_rec["ba1_rna_len"] = len(r_seq)

    if len(r_seq) < CARD7_MIN_RNA_LEN:
        base_rec["pre_emdb_status"] = "EXCLUDED_RNA_LT_15_NT"
        return base_rec

    # Strict canonical check: zero modified residues / zero parenthesized CCDs / zero non-standard chars!
    if (
        prot_nonstd_by_eid.get(p_eid, -1) != 0
        or rna_nonstd_by_eid.get(r_eid, -1) != 0
        or p_raw != p_seq
        or r_raw != r_seq
        or any(ch not in CANONICAL_AA_20 for ch in p_seq)
        or any(ch not in CANONICAL_RNA_4 for ch in r_seq)
    ):
        base_rec["pre_emdb_status"] = "EXCLUDED_MODIFIED_OR_NONCANONICAL_RESIDUE"
        return base_rec

    # Zero silent drop of non-polymers unsupported by frozen LocalRel v3 (26fdef6b)!
    if n_nonpoly_inst > 0:
        base_rec["pre_emdb_status"] = "EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3"
        return base_rec

    if (len(p_seq) + len(r_seq)) > CARD7_MAX_TOTAL_TOKENS:
        base_rec["pre_emdb_status"] = "EXCLUDED_EXACT_TOKENS_GT_1024"
        return base_rec

    base_rec["ba1_mw_kda"] = round(compute_exact_ba1_mw_kda(p_seq, r_seq), 4)
    base_rec["pre_emdb_status"] = "PASS_PRE_TOKENIZATION_AND_EMDB"
    return base_rec


def verify_protenix_tokenization_and_localrel_v3(
    prot_seq: str,
    rna_seq: str,
    *,
    localrel_mod: Any,
    sample_dict_to_features_cls: Any,
) -> Dict[str, Any]:
    """
    Runs REAL Protenix `SampleDictToFeatures` tokenization AND REAL pinned `localrel_v3_card6_v3`
    (`26fdef6b`) canonical topology check on the exact `1P+1R` BA1 sequence!
    """
    sample = {
        "name": "card7_gate1_tokcheck",
        "sequences": [
            {"proteinChain": {"sequence": prot_seq, "count": 1}},
            {"rnaSequence": {"sequence": rna_seq, "count": 1}},
        ],
    }
    s2f = sample_dict_to_features_cls(sample)
    feat, atom_arr, tok_arr = s2f.get_feature_dict()
    n_tokens = int(len(tok_arr))
    n_atoms = int(len(atom_arr))
    if n_tokens > CARD7_MAX_TOTAL_TOKENS:
        return {"ok": False, "reason": "EXCLUDED_EXACT_TOKENS_GT_1024", "n_tokens": n_tokens, "n_atoms": n_atoms}

    chain_ids = [str(c).strip() for c in atom_arr.chain_id]
    uniq_cids: List[str] = []
    for c in chain_ids:
        if c not in uniq_cids:
            uniq_cids.append(c)
    if len(uniq_cids) != 2:
        return {"ok": False, "reason": "ERR_PROTENIX_CHAIN_COUNT_NE_2", "n_tokens": n_tokens, "n_atoms": n_atoms}
    c_p, c_r = uniq_cids[0], uniq_cids[1]
    exp_specs = {c_p: ("PROT", len(prot_seq)), c_r: ("RNA", len(rna_seq))}
    exp_seqs = {c_p: ("PROT", [_AA1_TO_AA3[ch] for ch in prot_seq]), c_r: ("RNA", list(rna_seq))}

    try:
        topo = localrel_mod.build_canonical_topology_v3(
            chain_ids=chain_ids,
            res_ids=[int(r) for r in atom_arr.res_id],
            res_names=[str(r).strip().upper() for r in atom_arr.res_name],
            atom_names=[str(a).strip() for a in atom_arr.atom_name],
            is_prot_atom=[bool(x) for x in feat["is_protein"].cpu().numpy().tolist()],
            is_rna_atom=[bool(x) for x in feat["is_rna"].cpu().numpy().tolist()],
            ccd_bonds_array=atom_arr.bonds.as_array().tolist(),
            require_terminal_caps=True,
            expected_chain_specs=exp_specs,
            expected_chain_sequences=exp_seqs,
        )
    except Exception as exc:
        return {"ok": False, "reason": f"EXCLUDED_LOCALREL_V3_TOPO_FAIL:{exc}", "n_tokens": n_tokens, "n_atoms": n_atoms}

    return {
        "ok": True,
        "reason": "OK",
        "n_tokens": n_tokens,
        "n_atoms": n_atoms,
        "topology_sha256": str(topo["topology_sha256"]),
    }


def run_mmseqs2_prot_edges(
    prot_seqs_by_ek: Dict[str, str],
    *,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    expected_sha: str = PINNED_MMSEQS_SHA256,
) -> Dict[str, Any]:
    """
    Pinned MMseqs2 (`d6d1bf1b`, `--prefilter-mode 1 --min-ungapped-score 1 -e 1e9 --max-seqs 1000
    --mask 0 --comp-bias-corr 0`) all-vs-all protein homology search (`fident >= 0.30`, exact integer
    bidirectional coverage `2 * aln >= len`), enforcing 100% full-length self-hits!
    """
    if sha256_file(mmseqs_bin) != expected_sha.lower():
        raise Gate1Card7Error("ERR_MMSEQS_SHA_MISMATCH")
    if not prot_seqs_by_ek:
        return {"edges_ek": [], "n_unique_prots": 0, "n_raw_tsv_rows": 0, "query_fa_sha256": None, "tsv_sha256": None}

    unique_seq_by_uid: Dict[str, str] = {}
    ek_by_uid: Dict[str, List[str]] = defaultdict(list)
    for ek in sorted(prot_seqs_by_ek.keys()):
        seq = prot_seqs_by_ek[ek]
        uid = "PSEQ_" + hashlib.sha256(seq.encode("utf-8")).hexdigest()[:16]
        unique_seq_by_uid[uid] = seq
        ek_by_uid[uid].append(ek)

    with tempfile.TemporaryDirectory(prefix="c7_g1_mmseqs_") as td_s:
        td = Path(td_s)
        fa_txt = "".join(f">{u}\n{unique_seq_by_uid[u]}\n" for u in sorted(unique_seq_by_uid.keys()))
        fa = td / "unique_prots.fa"
        fa.write_text(fa_txt, encoding="utf-8")
        out_tsv = td / "res.tsv"
        tmp_sub = td / "tmp"
        tmp_sub.mkdir()
        cmd = [
            str(mmseqs_bin), "easy-search", str(fa), str(fa), str(out_tsv), str(tmp_sub),
            "--threads", "1", "--prefilter-mode", "1", "--min-ungapped-score", "1",
            "-e", "1e9", "--max-seqs", "1000", "--mask", "0", "--comp-bias-corr", "0",
            "--format-output", "query,target,fident,alnlen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not out_tsv.is_file():
            raise Gate1Card7Error(f"ERR_MMSEQS_EXEC_FAILED: rc={p.returncode} {p.stderr[:200]}")
        tsv_txt = out_tsv.read_text(encoding="utf-8")

    self_ok: Set[str] = set()
    qualifying_uid_pairs: Set[Tuple[str, str]] = set()
    n_rows = 0
    for line in tsv_txt.splitlines():
        if not line.strip():
            continue
        n_rows += 1
        parts = line.split("\t")
        if len(parts) != 12:
            raise Gate1Card7Error(f"ERR_MMSEQS_BAD_COLS: {len(parts)}")
        q, t = parts[0], parts[1]
        if q not in unique_seq_by_uid or t not in unique_seq_by_uid:
            raise Gate1Card7Error(f"ERR_MMSEQS_UNKNOWN_ID: {q}/{t}")
        fident = float(parts[2])
        qstart, qend, qlen = int(parts[4]), int(parts[5]), int(parts[6])
        tstart, tend, tlen = int(parts[7]), int(parts[8]), int(parts[9])
        ev = float(parts[10])
        if not (math.isfinite(fident) and math.isfinite(ev) and ev >= 0.0):
            raise Gate1Card7Error("ERR_MMSEQS_NONFINITE_ROW")
        if qlen != len(unique_seq_by_uid[q]) or tlen != len(unique_seq_by_uid[t]):
            raise Gate1Card7Error("ERR_MMSEQS_LEN_MISMATCH")
        if qstart < 1 or qend > qlen or qend < qstart or tstart < 1 or tend > tlen or tend < tstart:
            raise Gate1Card7Error("ERR_MMSEQS_COORD_OOB")
        if q == t and fident == 1.0 and qstart == 1 and qend == qlen and tstart == 1 and tend == tlen:
            self_ok.add(q)
        q_span = qend - qstart + 1
        t_span = tend - tstart + 1
        if (
            fident >= CARD7_PROT_MIN_FIDENT
            and (q_span * CARD7_PROT_MIN_COV_DEN >= qlen * CARD7_PROT_MIN_COV_NUM)
            and (t_span * CARD7_PROT_MIN_COV_DEN >= tlen * CARD7_PROT_MIN_COV_NUM)
        ):
            a, b = (q, t) if q <= t else (t, q)
            qualifying_uid_pairs.add((a, b))

    missing_self = sorted(set(unique_seq_by_uid.keys()) - self_ok)
    if missing_self:
        raise Gate1Card7Error(f"ERR_MMSEQS_MISSING_SELF_HIT: {missing_self[:10]}")

    edges_ek: List[Tuple[str, str]] = []
    for u, v in sorted(qualifying_uid_pairs):
        if u == v:
            eks = ek_by_uid[u]
            for i in range(len(eks)):
                for j in range(i + 1, len(eks)):
                    edges_ek.append((eks[i], eks[j]))
        else:
            for e1 in ek_by_uid[u]:
                for e2 in ek_by_uid[v]:
                    edges_ek.append((e1, e2) if e1 <= e2 else (e2, e1))

    return {
        "edges_ek": sorted(set(edges_ek)),
        "n_unique_prots": len(unique_seq_by_uid),
        "n_raw_tsv_rows": n_rows,
        "query_fa_sha256": sha256_bytes(fa_txt.encode("utf-8")),
        "tsv_sha256": sha256_bytes(tsv_txt.encode("utf-8")),
    }


def build_unified_protein_homology_graph(
    entries_by_pdb: Dict[str, Dict[str, Any]],
    exposed_all_ids: Set[str],
    *,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    mmseqs_sha: str = PINNED_MMSEQS_SHA256,
) -> Dict[str, Any]:
    """
    Pre-Lock v1.3 §2.3: Builds the unified full-frame protein homology graph BEFORE any Track-1
    filtering across ALL full-window Cryo-EM entries (2021-10-01..snapshot) U ALL 80 historical
    exposed ledger PDBs via 4-way edge union (`RCSB 30% U MMseqs2 30% cov>=0.5 U Pfam U UniProt`)!
    """
    all_pids = sorted(entries_by_pdb.keys())
    prot_seqs_by_ek: Dict[str, str] = {}
    for pid in all_pids:
        for eid, seq in entries_by_pdb[pid]["prot_seqs_by_eid"].items():
            prot_seqs_by_ek[f"{pid}|{eid}"] = seq

    mm_res = run_mmseqs2_prot_edges(prot_seqs_by_ek, mmseqs_bin=mmseqs_bin, expected_sha=mmseqs_sha)

    parent = {pid: pid for pid in all_pids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edge_reasons: Dict[Tuple[str, str], Set[str]] = defaultdict(set)

    def union(a: str, b: str, kind: str) -> None:
        if a == b:
            return
        k = (a, b) if a <= b else (b, a)
        edge_reasons[k].add(kind)
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 1. MMseqs2 edges
    for ek1, ek2 in mm_res["edges_ek"]:
        p1, p2 = ek1.split("|", 1)[0], ek2.split("|", 1)[0]
        union(p1, p2, "mmseqs2_30_cov50")

    # 2. RCSB 30%, Pfam, UniProt shared-key edges
    for key_field, kind in [
        ("prot_clusters_30", "rcsb_30"),
        ("prot_pfams", "pfam"),
        ("prot_uniprots", "uniprot"),
    ]:
        buckets: Dict[Any, List[str]] = defaultdict(list)
        for pid in all_pids:
            for val in entries_by_pdb[pid][key_field]:
                buckets[val].append(pid)
        for pids in buckets.values():
            if len(pids) >= 2:
                p0 = pids[0]
                for px in pids[1:]:
                    union(p0, px, kind)

    comps_raw: Dict[str, List[str]] = defaultdict(list)
    for pid in all_pids:
        comps_raw[find(pid)].append(pid)

    comp_list = sorted((sorted(members) for members in comps_raw.values()), key=lambda m: (-len(m), m[0]))
    pdb_to_comp_id: Dict[str, str] = {}
    comp_meta: Dict[str, Dict[str, Any]] = {}
    for idx, members in enumerate(comp_list, 1):
        cid = f"UFAM_{idx:04d}"
        exp_hits = sorted(m for m in members if m in exposed_all_ids)
        comp_meta[cid] = {
            "component_id": cid,
            "size": len(members),
            "members": members,
            "exposed80_hits": exp_hits,
            "is_exposed80_component": bool(len(exp_hits) > 0),
        }
        for m in members:
            pdb_to_comp_id[m] = cid

    # Quarantine unannotated protein singletons (NEVER assign independent singleton family!)
    quarantined_unannotated: List[str] = []
    for pid in all_pids:
        rec = entries_by_pdb[pid]
        cid = pdb_to_comp_id[pid]
        if (not rec["has_valid_prot_seq"]) or (
            (not rec["prot_annotated_externally"]) and comp_meta[cid]["size"] == 1
        ):
            quarantined_unannotated.append(pid)

    return {
        "n_graph_nodes": len(all_pids),
        "n_components": len(comp_list),
        "n_exposed80_components": sum(1 for c in comp_meta.values() if c["is_exposed80_component"]),
        "mmseqs2_audit": {k: v for k, v in mm_res.items() if k != "edges_ek"},
        "n_inter_pdb_edges": len(edge_reasons),
        "pdb_to_comp_id": pdb_to_comp_id,
        "components": comp_meta,
        "quarantined_unannotated_protein_pdbs": sorted(quarantined_unannotated),
    }


def _rna_global_align_ident_frac(s1: str, s2: str) -> Tuple[int, int]:
    """Exact Needleman-Wunsch linear-gap alignment returning (matches, max_len) for short/moderate RNAs."""
    n, m = len(s1), len(s2)
    if min(n, m) * CARD7_RNA_MIN_LEN_RATIO_DEN < max(n, m) * CARD7_RNA_MIN_LEN_RATIO_NUM:
        return 0, max(n, m)
    prev = list(range(0, -(m + 1), -1))
    for i in range(1, n + 1):
        cur = [-i] + [0] * m
        c1 = s1[i - 1]
        for j in range(1, m + 1):
            sc = 1 if c1 == s2[j - 1] else -1
            cur[j] = max(prev[j - 1] + sc, prev[j] - 1, cur[j - 1] - 1)
        prev = cur
    # Backtrack-free upper/exact identity via DP tracking matches alongside score
    dp = [(-j, 0) for j in range(m + 1)]
    for i in range(1, n + 1):
        ndp = [(-i, 0)] + [(0, 0)] * m
        c1 = s1[i - 1]
        for j in range(1, m + 1):
            is_m = 1 if c1 == s2[j - 1] else 0
            cand1 = (dp[j - 1][0] + (1 if is_m else -1), dp[j - 1][1] + is_m)
            cand2 = (dp[j][0] - 1, dp[j][1])
            cand3 = (ndp[j - 1][0] - 1, ndp[j - 1][1])
            ndp[j] = max(cand1, cand2, cand3)
        dp = ndp
    return int(dp[m][1]), max(n, m)


def annotate_separate_rna_homology(
    track1_rnas_by_pdb: Dict[str, str],
    exposed80_rnas_by_pdb: Dict[str, List[str]],
    *,
    run_cmscan: bool = False,
    cmscan_bin: Path = PINNED_CMSCAN_BIN,
    cmscan_sha: str = PINNED_CMSCAN_SHA256,
    rfam_ledger_path: Path = PINNED_RFAM_LEDGER,
) -> Dict[str, Any]:
    """
    Pre-Lock v1.3 §2.3: Separate RNA homology annotation / sensitivity column (NEVER merged into
    protein family edges!). Computes exact RNA pairwise identity `>= 70%` (`len_ratio >= 70%`) and
    optionally real local `cmscan` against pinned `Rfam.cm` (`E <= 1e-5`).
    """
    rfam_hits_by_id: Dict[str, List[str]] = defaultdict(list)
    cmscan_status = "SKIPPED_MOCK_OR_EMPTY"
    if run_cmscan and track1_rnas_by_pdb:
        if sha256_file(cmscan_bin) != cmscan_sha.lower():
            raise Gate1Card7Error("ERR_CMSCAN_SHA_MISMATCH")
        if sha256_file(rfam_ledger_path) != PINNED_RFAM_LEDGER_SHA256:
            raise Gate1Card7Error("ERR_RFAM_LEDGER_SHA_MISMATCH")
        rfam_led = json.loads(rfam_ledger_path.read_text(encoding="utf-8"))
        rfam_dir = Path(rfam_led["rfam_cm_dir"])
        for req_f in REQUIRED_RFAM_CM_FILES:
            if not (rfam_dir / req_f).is_file():
                raise Gate1Card7Error(f"ERR_MISSING_RFAM_FILE_{req_f}")
        with tempfile.TemporaryDirectory(prefix="c7_g1_cmscan_") as td_s:
            td = Path(td_s)
            fa = td / "rnas.fa"
            lines = [f">T1_{p}\n{s}\n" for p, s in sorted(track1_rnas_by_pdb.items())]
            for ep, slist in sorted(exposed80_rnas_by_pdb.items()):
                for idx, s in enumerate(slist):
                    if len(s) >= 10:
                        lines.append(f">EXP_{ep}_{idx}\n{s}\n")
            fa.write_text("".join(lines), encoding="utf-8")
            tbl = td / "cmscan.tbl"
            cmd = [str(cmscan_bin), "--cpu", "1", "--noali", "--tblout", str(tbl), str(rfam_dir / "Rfam.cm"), str(fa)]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0 or not tbl.is_file():
                raise Gate1Card7Error(f"ERR_CMSCAN_EXEC_FAILED: rc={p.returncode}")
            for line in tbl.read_text(encoding="utf-8").splitlines():
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 16:
                    continue
                acc = parts[1]; qname = parts[2]; ev = float(parts[15])
                if _RE_RFAM_ACC.fullmatch(acc) and math.isfinite(ev) and ev <= CARD7_RFAM_MAX_EVALUE:
                    rfam_hits_by_id[qname].append(acc)
            cmscan_status = "COMPLETED_PINNED_RFAM_14_9"

    exp_rfams: Dict[str, Set[str]] = defaultdict(set)
    for k, accs in rfam_hits_by_id.items():
        if k.startswith("EXP_"):
            ep = k.split("_")[1]
            exp_rfams[ep].update(accs)

    annotations: Dict[str, Dict[str, Any]] = {}
    t1_pids = sorted(track1_rnas_by_pdb.keys())
    for p1 in t1_pids:
        s1 = track1_rnas_by_pdb[p1]
        r1_rfams = sorted(set(rfam_hits_by_id.get(f"T1_{p1}", [])))
        t1_seq_peers: List[str] = []
        t1_rfam_peers: List[str] = []
        for p2 in t1_pids:
            if p2 == p1:
                continue
            m_cnt, max_l = _rna_global_align_ident_frac(s1, track1_rnas_by_pdb[p2])
            if max_l > 0 and (m_cnt * CARD7_RNA_MIN_IDENT_DEN >= max_l * CARD7_RNA_MIN_IDENT_NUM):
                t1_seq_peers.append(p2)
            r2_rfams = set(rfam_hits_by_id.get(f"T1_{p2}", []))
            if r1_rfams and (set(r1_rfams) & r2_rfams):
                t1_rfam_peers.append(p2)

        exp_seq_hits: List[str] = []
        exp_rfam_hits: List[str] = []
        for ep, slist in sorted(exposed80_rnas_by_pdb.items()):
            for es in slist:
                m_cnt, max_l = _rna_global_align_ident_frac(s1, es)
                if max_l > 0 and (m_cnt * CARD7_RNA_MIN_IDENT_DEN >= max_l * CARD7_RNA_MIN_IDENT_NUM):
                    exp_seq_hits.append(ep)
                    break
            if r1_rfams and (set(r1_rfams) & exp_rfams.get(ep, set())):
                exp_rfam_hits.append(ep)

        annotations[p1] = {
            "rfam_accessions": r1_rfams,
            "track1_rna_seq70_peers": sorted(set(t1_seq_peers)),
            "track1_rna_rfam_peers": sorted(set(t1_rfam_peers)),
            "exposed80_rna_seq70_hits": sorted(set(exp_seq_hits)),
            "exposed80_rna_rfam_hits": sorted(set(exp_rfam_hits)),
            "note": "SEPARATE_RNA_ANNOTATION_ONLY_NOT_MERGED_INTO_PROTEIN_GRAPH",
        }
    return {"cmscan_status": cmscan_status, "by_pdb_id": annotations}


def _extract_mw_kda(obj: Any) -> Tuple[Optional[float], Optional[str]]:
    """Normalizes EMDB molecular_weight blocks with explicit unit check (fail-closed on unknown unit!)."""
    if not isinstance(obj, dict):
        return None, None
    val = obj.get("valueOf_")
    unit = str(obj.get("units") or "").strip()
    if val is None or isinstance(val, bool):
        return None, None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None, None
    if not math.isfinite(fv) or fv <= 0.0:
        return None, None
    u_lo = unit.lower()
    if u_lo == "mda":
        return fv * 1000.0, "MDa"
    if u_lo == "kda":
        return fv, "kDa"
    if u_lo == "da":
        return fv / 1000.0, "Da"
    return None, f"UNKNOWN_UNIT:{unit}"


def evaluate_emdb_entry_qc(
    emdb_id: str,
    ed: Dict[str, Any],
    *,
    expected_pdb_id: str,
    expected_ba1_mw_kda: float,
) -> Dict[str, Any]:
    """
    Strict Pre-Lock v1.3 §2.4 EMDB metadata QC (fail-closed on missing/uncertain fields!):
      1. Exact 2 distinct official half-map files (`half_map_list.half_map` len==2);
      2. Verified EMDB FSC-0.143 resolution `<= 4.5 Å`;
      3. `singleParticle` method + `C1` symmetry (no higher symmetry / helical);
      4. Non-focused / non-subtracted / non-composite map;
      5. Dual-sided imaged-sample consistency (PDB crossref + MW ratio in `[0.50, 2.00]`);
      6. Finite positive map spacing `<= 3.0 Å` and positive dimensions.
    """
    if not isinstance(ed, dict):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MALFORMED_JSON"}

    # 1. Half-map list check
    hlist = ((ed.get("interpretation") or {}).get("half_map_list") or {}).get("half_map") or []
    if not isinstance(hlist, list) or len(hlist) != 2:
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_HALF_MAP_COUNT_NE_2:{len(hlist) if isinstance(hlist, list) else 'bad'}"}
    h_files = [str((h or {}).get("file") or "").strip() for h in hlist]
    if any(not f for f in h_files) or len(set(h_files)) != 2:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_HALF_MAP_FILES_EMPTY_OR_DUPLICATE"}
    if not all(f.lower().endswith((".map.gz", ".mrc.gz", ".map", ".mrc")) for f in h_files):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_HALF_MAP_BAD_EXT"}

    # 2. Structure determination: singleParticle + verified FSC-0.143 <= 4.5 Å + C1 symmetry
    sd_list = (ed.get("structure_determination_list") or {}).get("structure_determination") or []
    if not isinstance(sd_list, list) or len(sd_list) == 0:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_NO_STRUCT_DET"}
    sd0 = sd_list[0] or {}
    method = str(sd0.get("method") or "").strip()
    if method.lower() != "singleparticle":
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_NON_SINGLE_PARTICLE:{method}"}

    ip_list = sd0.get("image_processing") or []
    if not isinstance(ip_list, list) or len(ip_list) == 0:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_NO_IMAGE_PROC"}
    fr = (ip_list[0] or {}).get("final_reconstruction") or {}
    res_frac = parse_exact_positive_fraction(fr.get("resolution"))
    res_method = str(fr.get("resolution_method") or "")
    if res_frac is None or not _RE_FSC0143.search(res_method):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_OR_NON_FSC0143_RESOLUTION"}
    if res_frac > CARD7_MAX_FSC0143_RES_A:
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_RESOLUTION_GT_4_5A:{float(res_frac):.3f}"}

    sym = fr.get("applied_symmetry") or {}
    pg = str(sym.get("point_group") or "").strip().upper()
    if pg != "C1" or sym.get("helical_parameters") is not None:
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_NON_C1_OR_HELICAL_SYMMETRY:{pg or 'MISSING'}"}

    # 3. Focused / subtracted / composite map check
    title_txt = str((ed.get("admin") or {}).get("title") or "")
    map_blk = ed.get("map") or {}
    map_det = str(map_blk.get("annotation_details") or "")
    fr_det = str(fr.get("details") or "")
    if FOCUSED_MAP_RE.search(title_txt) or FOCUSED_MAP_RE.search(map_det) or FOCUSED_MAP_RE.search(fr_det):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_FOCUSED_SUBTRACTED_OR_COMPOSITE_MAP"}

    # 4. Map spacing & dimensions check
    sp = map_blk.get("spacing") or {}
    sp_fracs = [parse_exact_positive_fraction(sp.get(ax)) for ax in ("x", "y", "z")]
    if any(x is None for x in sp_fracs):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_MAP_SPACING"}
    if any(x > CARD7_MAX_EVAL_VOXEL_A for x in sp_fracs if x is not None):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MAP_VOXEL_GT_3A"}
    dims = map_blk.get("dimensions") or {}
    try:
        dim_vals = [strict_nonneg_int(dims.get(ax), f"dim_{ax}") for ax in ("col", "row", "sec")]
        if any(v < 16 for v in dim_vals):
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MAP_DIM_TOO_SMALL"}
    except Gate1Card7Error:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_MAP_DIMENSIONS"}

    # 5. Dual-sided cross-reference & imaged-sample MW consistency
    xref_pdbs = [
        str((x or {}).get("pdb_id") or "").upper()
        for x in (((ed.get("crossreferences") or {}).get("pdb_list") or {}).get("pdb_reference") or [])
    ]
    if expected_pdb_id.upper() not in xref_pdbs:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_PDB_CROSSREF_MISMATCH"}

    sample = ed.get("sample") or {}
    mw_blk = sample.get("molecular_weight") or {}
    emdb_mw_kda, mw_unit = _extract_mw_kda(mw_blk.get("theoretical"))
    if emdb_mw_kda is None and mw_unit is None:
        emdb_mw_kda, mw_unit = _extract_mw_kda(mw_blk.get("experimental"))
    if mw_unit and mw_unit.startswith("UNKNOWN_UNIT:"):
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_UNCERTAIN_MW_UNIT:{mw_unit}"}
    if emdb_mw_kda is None:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_MISSING_SAMPLE_MW"}

    mw_ratio = emdb_mw_kda / expected_ba1_mw_kda
    if mw_ratio < float(CARD7_MW_RATIO_MIN) or mw_ratio > float(CARD7_MW_RATIO_MAX):
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_SAMPLE_MW_INCONSISTENT:ratio={mw_ratio:.3f}"}

    return {
        "ok": True,
        "emdb_id": emdb_id,
        "emdb_num": parse_emdb_numeric_id(emdb_id),
        "resolution_fsc0143_exact": str(res_frac),
        "resolution_fsc0143_A": round(float(res_frac), 4),
        "resolution_method": res_method,
        "half_map_files": sorted(h_files),
        "point_group": pg,
        "emdb_sample_mw_kda": round(emdb_mw_kda, 4),
        "mw_ratio_emdb_over_ba1": round(mw_ratio, 4),
        "spacing_xyz_A": [round(float(x), 4) for x in sp_fracs if x is not None],
        "dimensions_crs": dim_vals,
    }


def run_gate1_pipeline(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    *,
    historical_ledger: Dict[str, Any],
    ncbi_parents: Dict[int, int],
    localrel_mod: Any,
    sample_dict_to_features_cls: Any,
    rows_per_page: int = 500,
    run_cmscan: bool = False,
    allow_missing_obsolete_hist_ids: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    window_ids, search_meta = fetch_exhaustive_rcsb_rnp_ids(transport, rows_per_page=rows_per_page)
    exp_canon_80 = set(historical_ledger["canonical_80"])
    exp_all_ids = set(historical_ledger["all_ids_including_aliases"])

    # Fetch GraphQL for ALL full-window IDs + ALL 80 historical exposed IDs!
    all_fetch_ids = sorted(set(window_ids) | exp_canon_80)
    allow_miss = (exp_canon_80 - set(window_ids)) if allow_missing_obsolete_hist_ids else set()
    gql_by_pdb = fetch_reconciled_graphql_entries(
        transport, all_fetch_ids, batch_size=50, allow_missing_obsolete_ids=allow_miss
    )
    # Fail closed if ANY full-window ID is missing!
    missing_win = sorted(set(window_ids) - set(gql_by_pdb.keys()))
    if missing_win:
        raise Gate1Card7Error(f"ERR_MISSING_WINDOW_GQL_IDS: {missing_win[:10]}")

    parsed_by_pdb: Dict[str, Dict[str, Any]] = {}
    for pid in sorted(gql_by_pdb.keys()):
        parsed_by_pdb[pid] = parse_and_screen_entry_metadata(gql_by_pdb[pid], ncbi_parents)

    # BUILD UNIFIED FULL-FRAME PROTEIN HOMOLOGY GRAPH BEFORE ANY FILTERING (§2.3)!
    graph = build_unified_protein_homology_graph(parsed_by_pdb, exp_all_ids)
    quarantined_set = set(graph["quarantined_unannotated_protein_pdbs"])

    # Screen post-2025-07-01 Track-1 candidates + record descriptive non-confirmatory strata
    funnel = defaultdict(int)
    funnel["full_window_rcsb_cryoem_rnp_entries"] = len(window_ids)
    funnel["unified_graph_total_nodes_with_hist80"] = graph["n_graph_nodes"]
    funnel["unified_graph_total_components"] = graph["n_components"]
    funnel["unified_graph_exposed80_components"] = graph["n_exposed80_components"]

    track1_verified_entries: List[Dict[str, Any]] = []
    descriptive_non_track1_strata = defaultdict(int)
    emdb_cache: Dict[str, Dict[str, Any]] = {}

    for pid in window_ids:
        rec = parsed_by_pdb[pid]
        cid = graph["pdb_to_comp_id"][pid]
        comp = graph["components"][cid]

        if comp["is_exposed80_component"]:
            funnel["drop_unified_graph_exposed80_component"] += 1
            continue
        if pid in quarantined_set:
            funnel["drop_quarantined_unannotated_protein"] += 1
            continue

        st = rec["pre_emdb_status"]
        if not rec["post_2025_07_01"]:
            if st == "PASS_PRE_TOKENIZATION_AND_EMDB":
                descriptive_non_track1_strata["pre_2025_07_01_unexposed_1p1r_le1024_canonical_NEVER_POOLED"] += 1
            funnel["drop_pre_2025_07_01_window_bridge_only"] += 1
            continue

        funnel["post_2025_07_01_unexposed_annotated_entries"] += 1
        if st != "PASS_PRE_TOKENIZATION_AND_EMDB":
            funnel[f"drop_post2025_{st}"] += 1
            if st == "EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3":
                descriptive_non_track1_strata["post_2025_07_01_unexposed_1p1r_excluded_for_ba1_nonpoly_NEVER_DROPPED"] += 1
            continue

        # Exact Protenix SampleDictToFeatures <= 1024 tokenization + LocalRel v3 topology verification!
        tok_chk = verify_protenix_tokenization_and_localrel_v3(
            rec["ba1_prot_seq"], rec["ba1_rna_seq"],
            localrel_mod=localrel_mod, sample_dict_to_features_cls=sample_dict_to_features_cls,
        )
        if not tok_chk["ok"]:
            funnel[f"drop_post2025_{tok_chk['reason']}"] += 1
            continue
        funnel["post_2025_07_01_pass_protenix_tok_and_localrel_v3"] += 1

        # Inspect ALL linked EMDB IDs (NOT only emdb_ids[0]!)
        passing_emdbs: List[Dict[str, Any]] = []
        failed_emdbs: List[Dict[str, Any]] = []
        for emd_id in rec["emdb_ids"]:
            if emd_id not in emdb_cache:
                emdb_cache[emd_id] = transport(f"https://www.ebi.ac.uk/emdb/api/entry/{emd_id}", None)
            qc = evaluate_emdb_entry_qc(
                emd_id, emdb_cache[emd_id],
                expected_pdb_id=pid, expected_ba1_mw_kda=float(rec["ba1_mw_kda"]),
            )
            if qc["ok"]:
                passing_emdbs.append(qc)
            else:
                failed_emdbs.append(qc)

        if not passing_emdbs:
            funnel["drop_post2025_failed_all_linked_emdb_qc"] += 1
            continue

        # Pick this PDB's unique best verified EMDB by (exact FSC-0.143 res asc, numeric EMDB ID asc)
        passing_emdbs.sort(key=lambda q: (Fraction(q["resolution_fsc0143_exact"]), int(q["emdb_num"])))
        best_emdb = passing_emdbs[0]
        funnel["post_2025_07_01_pass_all_track1_gates"] += 1

        track1_verified_entries.append({
            "pdb_id": pid,
            "unified_component_id": cid,
            "release_date": rec["release_date"],
            "title": rec["title"],
            "ba1_prot_len": rec["ba1_prot_len"],
            "ba1_rna_len": rec["ba1_rna_len"],
            "exact_protenix_tokens": tok_chk["n_tokens"],
            "exact_protenix_atoms": tok_chk["n_atoms"],
            "localrel_v3_topology_sha256": tok_chk["topology_sha256"],
            "ba1_mw_kda": rec["ba1_mw_kda"],
            "best_verified_emdb": best_emdb,
            "n_linked_emdbs_total": len(rec["emdb_ids"]),
            "n_linked_emdbs_passed": len(passing_emdbs),
            "failed_linked_emdb_reasons": {q["emdb_id"]: q["reason"] for q in failed_emdbs},
            "ba1_prot_seq_sha256": sha256_bytes(rec["ba1_prot_seq"].encode("utf-8")),
            "ba1_rna_seq_sha256": sha256_bytes(rec["ba1_rna_seq"].encode("utf-8")),
        })

    # Unique per-family representative selection (G = N, 1 vote/family) via Pre-Lock v1.3 §2.4 4-key tuple!
    by_comp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in track1_verified_entries:
        by_comp[row["unified_component_id"]].append(row)

    enrolled_reps: List[Dict[str, Any]] = []
    for cid in sorted(by_comp.keys()):
        members = by_comp[cid]
        members.sort(key=lambda r: (
            Fraction(r["best_verified_emdb"]["resolution_fsc0143_exact"]),
            -int(r["release_date"].replace("-", "")),
            str(r["pdb_id"]).upper(),
            int(r["best_verified_emdb"]["emdb_num"]),
        ))
        rep = dict(members[0])
        rep["family_track1_candidate_count"] = len(members)
        rep["family_track1_member_pdb_ids"] = sorted(m["pdb_id"] for m in members)
        enrolled_reps.append(rep)

    enrolled_reps.sort(key=lambda r: (r["unified_component_id"], r["pdb_id"]))
    g_families = len(enrolled_reps)

    # Zero relaxation / zero backfill rule!
    if g_families >= CARD7_MIN_CONFIRMATORY_G:
        confirmatory_status = "ELIGIBLE_G_GE_6"
        confirmatory_allowed = True
    elif g_families > 0:
        confirmatory_status = "CONFIRMATORY_SUSPENDED_G_LT_6_DESCRIPTIVE_ONLY"
        confirmatory_allowed = False
    else:
        confirmatory_status = "EMPTY_ESTIMAND"
        confirmatory_allowed = False

    # Separate RNA homology annotation column (NEVER merged into protein edges!)
    t1_rnas = {r["pdb_id"]: parsed_by_pdb[r["pdb_id"]]["ba1_rna_seq"] for r in enrolled_reps}
    exp80_rnas = {
        pid: list(parsed_by_pdb[pid]["rna_seqs_by_eid"].values())
        for pid in sorted(exp_canon_80)
        if pid in parsed_by_pdb
    }
    rna_ann = annotate_separate_rna_homology(t1_rnas, exp80_rnas, run_cmscan=run_cmscan)

    return {
        "schema": "phase6_card7_stage3_gate1_cohort_screen_v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "rcsb_search_meta": search_meta,
        "unified_protein_graph_summary": {
            "n_graph_nodes": graph["n_graph_nodes"],
            "n_components": graph["n_components"],
            "n_exposed80_components": graph["n_exposed80_components"],
            "n_inter_pdb_edges": graph["n_inter_pdb_edges"],
            "n_quarantined_unannotated_protein": len(graph["quarantined_unannotated_protein_pdbs"]),
            "mmseqs2_audit": graph["mmseqs2_audit"],
        },
        "screening_funnel": dict(sorted(funnel.items())),
        "descriptive_non_track1_strata_NEVER_POOLED": dict(sorted(descriptive_non_track1_strata.items())),
        "track1_summary": {
            "N_entries_enrolled": g_families,
            "G_families_enrolled": g_families,
            "one_vote_per_family": True,
            "zero_backfill_enforced": True,
            "confirmatory_status": confirmatory_status,
            "confirmatory_allowed": confirmatory_allowed,
        },
        "track1_enrolled_representatives": enrolled_reps,
        "separate_rna_homology_annotation": rna_ann,
        "four_part_provenance_disclosure": {
            "1_release_window": f"Track-1 strictly release_date >= {CARD7_TRACK1_MIN_DATE}; full-frame homology bridges span {CARD7_WINDOW_START_DATE}..snapshot",
            "2_protenix_v2_cutoff_provenance": "Raw protenix-v2.pt (8f931f97) declared training cutoff 2025-06-30",
            "3_local_historical_80_exposure_ledger": "Exact 80-ID union (exposed56=56 U card5_12=12 U card6_12=12 + obs_spr aliases); designated historical ledger scope ONLY (does not claim exhaustion of all unseen prior contacts)",
            "4_contemporary_msa_db_cutoff": "Contemporary ColabFold protein MSA DB cutoff is UNKNOWN -> Track-1 is strictly a conditional post-release cohort",
        },
    }


def _load_localrel_v3() -> Any:
    if sha256_file(PINNED_LOCALREL_V3_PY) != PINNED_LOCALREL_V3_SHA256:
        raise Gate1Card7Error("ERR_LOCALREL_V3_SHA_MISMATCH")
    spec = importlib.util.spec_from_file_location("localrel_v3_card7_g1", str(PINNED_LOCALREL_V3_PY))
    if spec is None or spec.loader is None:
        raise Gate1Card7Error("ERR_LOCALREL_V3_IMPORT")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_protenix_s2f() -> Any:
    if str(PROTENIX_ROOT) not in sys.path:
        sys.path.insert(0, str(PROTENIX_ROOT))
    from protenix.data.inference.json_to_feature import SampleDictToFeatures
    return SampleDictToFeatures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_gate1_live", action="store_true")
    ap.add_argument("--confirm_gate1_clash_only", action="store_true")
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    if not (args.run_gate1_live and args.confirm_gate1_clash_only):
        raise Gate1Card7Error("ERR_LIVE_GATE1_REQUIRES_BOTH_RUN_AND_CONFIRM_FLAGS_USE_TEST_SUITE_FOR_OFFLINE_MOCK")
    if os.getuid() != 65534 or os.getgid() != 65534:
        raise Gate1Card7Error(f"ERR_LIVE_GATE1_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise Gate1Card7Error("ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY")

    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise Gate1Card7Error("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")

    hist = load_pinned_historical_80_ledger(verify_shas=True)
    parents = load_ncbi_nodes_dmp(PINNED_NODES_DMP, PINNED_NODES_DMP_SHA256)
    lr_mod = _load_localrel_v3()
    s2f_cls = _load_protenix_s2f()
    transport = build_clash_http_transport()

    rep = run_gate1_pipeline(
        transport,
        historical_ledger=hist,
        ncbi_parents=parents,
        localrel_mod=lr_mod,
        sample_dict_to_features_cls=s2f_cls,
        rows_per_page=500,
        run_cmscan=True,
        allow_missing_obsolete_hist_ids=True,
    )
    out_p = out_dir / "card7_stage3_gate1_cohort_screen_v1_nobody.json"
    out_p.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"CARD7_STAGE3_GATE1_LIVE_DONE G={rep['track1_summary']['G_families_enrolled']} status={rep['track1_summary']['confirmatory_status']} sha256={sha256_file(out_p)}")


if __name__ == "__main__":
    main()
