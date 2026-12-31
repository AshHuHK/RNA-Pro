#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage III Gate 1 Unified Cohort Construction & Metadata Screening Pipeline (`v5`)
(Closes 100% of Codex #1 `§311.3 #1–#5`, `§315.3 #1–#3`, `§315.4`, and `§319.3 #1–#3` while
retaining frozen `v1`..`v4` untouched!)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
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
CLASH_SOCKS5_PROXY = "socks5h://127.0.0.1:7891"
ALLOWED_ALL_PROXY_VALUES = frozenset({"", CLASH_PROXY, CLASH_SOCKS5_PROXY})
ALLOWED_NO_PROXY_ENTRIES = frozenset({"localhost", "127.0.0.1", "::1"})
MAX_HTTP_RESPONSE_BYTES = 64 * 1024 * 1024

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

CARD7_WINDOW_START_DATE = date(2021, 10, 1)
CARD7_TRACK1_MIN_DATE = "2025-07-01"
CARD7_MAX_TOTAL_TOKENS = 1024
CARD7_MIN_RNA_LEN = 15
CARD7_MAX_FSC0143_RES_A = Fraction(9, 2)  # exact 4.5 Å
CARD7_MAX_EVAL_VOXEL_A = Fraction(3, 1)   # exact 3.0 Å
CARD7_MW_RATIO_MIN = Fraction(1, 2)       # exact 0.50
CARD7_MW_RATIO_MAX = Fraction(2, 1)       # exact 2.00
CARD7_MIN_BOX_EDGE_A = 25.0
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
_AA_RES_MASS_DA: Dict[str, float] = {
    "A": 71.0788, "R": 156.1875, "N": 114.1038, "D": 115.0886, "C": 103.1388,
    "E": 129.1155, "Q": 128.1307, "G": 57.0519, "H": 137.1411, "I": 113.1594,
    "L": 113.1594, "K": 128.1741, "M": 131.1926, "F": 147.1766, "P": 97.1167,
    "S": 87.0782, "T": 101.1051, "W": 186.2132, "Y": 163.1760, "V": 99.1326,
}
_RNA_RES_MASS_DA: Dict[str, float] = {"A": 329.206, "C": 305.181, "G": 345.205, "U": 306.166}

_RE_EMDB_ID = re.compile(r"^EMD-(\d+)$")
_RE_STRICT_FSC0143_METHOD = re.compile(
    r"^(GOLD[- ]?STANDARD\s+)?FSC\s*0\.143(\s+CUT[- ]?OFF)?$",
    re.IGNORECASE,
)
_RE_RFAM_ACC = re.compile(r"^RF[0-9]{5}$")
_RE_CMSCAN_QUERY = re.compile(r"^Query:\s+(\S+)\s+\[L=(\d+)\]\s*$")
_RE_ALLOWED_URLS = re.compile(
    r"^(https://search\.rcsb\.org/rcsbsearch/v2/query"
    r"|https://data\.rcsb\.org/graphql"
    r"|https://www\.ebi\.ac\.uk/emdb/api/entry/EMD-\d+)$"
)
_ALLOWED_ANGSTROM_UNITS = frozenset({"å", "\u00e5", "\u212b", "a", "angstrom", "angstroms"})
_ALLOWED_NM_UNITS = frozenset({"nm", "nanometer", "nanometers", "nanometre", "nanometres"})
_ALLOWED_OBS_SPR_TYPES = frozenset({"OBSLTE", "SPRSDE"})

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
    r"\b(focused|local\s+refinement|locally\s+refined|signal\s+subtract\w*|subtracted|subtraction|"
    r"composite\s+map|consensus\s+mask|body\s+\d+|sub-?region|masked\s+refinement|"
    r"multibody|multi-body)\b",
    re.IGNORECASE,
)

GQL_ENTRY_QUERY = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_accession_info { initial_release_date }
    pdbx_database_PDB_obs_spr { id pdb_id replace_pdb_id }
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


def parse_strict_iso_day(val: Any) -> Optional[date]:
    if not isinstance(val, str) or len(val) < 10:
        return None
    s = val[:10]
    if len(s) != 10 or s[4] != "-" or s[7] != "-":
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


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


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise Gate1Card7Error(f"ERR_HTTP_REDIRECT_FORBIDDEN: code={code} target={newurl!r}")


def verify_clash_proxy_env_strict(env: Optional[Dict[str, str]] = None, *, probe_tcp: bool = True) -> None:
    """
    Scans ALL case variants (`k.lower().endswith("_proxy")`, matching Python 3.11 `urllib.request.getproxies_environment`!)
    for zero conflict and exact effective `http://127.0.0.1:7890` & localhost-only `no_proxy` (`§311.3 #5`)!
    """
    e = dict(os.environ) if env is None else dict(env)
    by_lo: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for k, v in e.items():
        kl = k.lower()
        if kl.endswith("_proxy"):
            by_lo[kl].append((k, v))

    for req_k in ("http_proxy", "https_proxy"):
        items = by_lo.get(req_k, [])
        if not items:
            raise Gate1Card7Error(f"ERR_CLASH_PROXY_ENV_MISSING:{req_k}")
        if any(v != CLASH_PROXY for _, v in items):
            raise Gate1Card7Error(f"ERR_CLASH_PROXY_ENV_CONFLICT_OR_BAD:{req_k}={items!r}")

    ap_items = by_lo.get("all_proxy", [])
    if ap_items:
        for k, v in ap_items:
            if v not in ALLOWED_ALL_PROXY_VALUES:
                raise Gate1Card7Error(f"ERR_ALL_PROXY_CONFLICT:{k}={v!r}")
        nonempty_ap = {v for _, v in ap_items if v != ""}
        if len(nonempty_ap) > 1 or (len(nonempty_ap) == 1 and any(v == "" for _, v in ap_items)):
            raise Gate1Card7Error(f"ERR_ALL_PROXY_CASE_CONFLICT:{ap_items!r}")

    np_items = by_lo.get("no_proxy", [])
    if not np_items:
        raise Gate1Card7Error("ERR_NO_PROXY_ENV_MISSING")
    parsed_sets = []
    for k, raw in np_items:
        parts = [x.strip() for x in raw.split(",") if x.strip()]
        if not parts or any(x not in ALLOWED_NO_PROXY_ENTRIES for x in parts):
            raise Gate1Card7Error(f"ERR_INVALID_NO_PROXY_BYPASS_LIST:{k}={raw!r}")
        parsed_sets.append(frozenset(parts))
    if len(set(parsed_sets)) > 1:
        raise Gate1Card7Error(f"ERR_NO_PROXY_CASE_CONFLICT:{np_items!r}")

    if env is None:
        eff = urllib.request.getproxies()
        if eff.get("http") != CLASH_PROXY or eff.get("https") != CLASH_PROXY:
            raise Gate1Card7Error(f"ERR_URLLIB_EFFECTIVE_PROXIES_MISMATCH:{eff!r}")
        if "all" in eff and eff["all"] not in (CLASH_PROXY, CLASH_SOCKS5_PROXY):
            raise Gate1Card7Error(f"ERR_URLLIB_EFFECTIVE_ALL_PROXY_CONFLICT:{eff!r}")
        eff_no = [x.strip() for x in str(eff.get("no") or "").split(",") if x.strip()]
        if not eff_no or any(x not in ALLOWED_NO_PROXY_ENTRIES for x in eff_no):
            raise Gate1Card7Error(f"ERR_URLLIB_EFFECTIVE_NO_PROXY_INVALID:{eff!r}")
    if probe_tcp:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(3.0)
        try:
            rc = s.connect_ex(("127.0.0.1", 7890))
        finally:
            s.close()
        if rc != 0:
            raise Gate1Card7Error(f"ERR_CLASH_PROXY_UNAVAILABLE_127_0_0_1_7890_RC_{rc}")


def read_bounded_json_response(resp: Any, *, max_bytes: int = MAX_HTTP_RESPONSE_BYTES) -> Any:
    """Validates HTTP 200, EXACT `application/json` media type (rejects `application/jsonp`!), and bounded read."""
    status = getattr(resp, "status", None)
    if status is not None and int(status) != 200:
        raise Gate1Card7Error(f"ERR_HTTP_NON_200_STATUS:{status}")
    headers = getattr(resp, "headers", None)
    ctype = str(headers.get("Content-Type", "") if headers is not None else "")
    media_type = ctype.split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise Gate1Card7Error(f"ERR_HTTP_UNEXPECTED_MEDIA_TYPE:{media_type!r}")
    buf = bytearray()
    while True:
        chunk = resp.read(65536)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > int(max_bytes):
            raise Gate1Card7Error(f"ERR_HTTP_RESPONSE_TOO_LARGE:>{max_bytes}")
    return json.loads(bytes(buf).decode("utf-8", errors="strict"))


def build_clash_http_transport() -> Callable[[str, Optional[Dict[str, Any]]], Any]:
    verify_clash_proxy_env_strict(probe_tcp=True)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": CLASH_PROXY, "https": CLASH_PROXY}),
        _NoRedirectHandler(),
    )

    def _transport(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        assert_metadata_only_url(url)
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json", "User-Agent": "card7-gate1-v5/1.0"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, data=data, headers=headers)
                with opener.open(req, timeout=45) as resp:
                    return read_bounded_json_response(resp, max_bytes=MAX_HTTP_RESPONSE_BYTES)
            except Gate1Card7Error:
                raise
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
    if cur not in parents:
        raise Gate1Card7Error(f"ERR_UNKNOWN_TAXID_NOT_IN_NODES_DMP:{cur}")
    seen: Set[int] = set()
    while cur not in seen:
        if cur == 10239:
            return True
        if cur == 1:
            return False
        seen.add(cur)
        if cur not in parents:
            raise Gate1Card7Error(f"ERR_BROKEN_TAXONOMY_PARENT_CHAIN:{cur}")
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
    aliases_by_canon: Dict[str, Set[str]] = defaultdict(set)
    for r in e56_d["enriched_entries"]:
        cid = str(r["canonical_pdb_id"]).upper()
        s56.add(cid)
        for edge in (r.get("obs_spr_alias_edges") or []):
            if isinstance(edge, (list, tuple)):
                for x in edge:
                    if is_clean_nonws_id(x) and x.upper() != cid:
                        aliases_by_canon[cid].add(x.upper())
            elif isinstance(edge, dict):
                for k in ("obsolete_id", "superseding_id", "from_id", "to_id", "pdb_id"):
                    v = edge.get(k)
                    if is_clean_nonws_id(v) and str(v).upper() != cid:
                        aliases_by_canon[cid].add(str(v).upper())
            elif is_clean_nonws_id(edge) and str(edge).upper() != cid:
                aliases_by_canon[cid].add(str(edge).upper())

    s5 = {str(x).upper() for x in c5_d["track2_ledger56_desc"]["enrolled_ids"]}
    s6 = {str(x).upper() for x in c6_d["full_frame_cluster_and_quota"]["enrolled_ids"]}
    if len(s56) != 56 or len(s5) != 12 or len(s6) != 12:
        raise Gate1Card7Error(f"ERR_HISTORICAL_LEDGER_COUNTS_INVALID: {len(s56)}/{len(s5)}/{len(s6)}")
    canonical_80 = s56 | s5 | s6
    if len(canonical_80) != 80:
        raise Gate1Card7Error(f"ERR_HISTORICAL_LEDGER_UNION_NOT_80: {len(canonical_80)}")
    all_aliases = set().union(*aliases_by_canon.values()) if aliases_by_canon else set()
    return {
        "exposed56": sorted(s56),
        "card5_12": sorted(s5),
        "card6_12": sorted(s6),
        "canonical_80": sorted(canonical_80),
        "aliases_by_canonical": {k: sorted(v) for k, v in sorted(aliases_by_canon.items())},
        "all_ids_including_aliases": sorted(canonical_80 | all_aliases),
    }


def fetch_exhaustive_rcsb_rnp_ids(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    *,
    snapshot_date: date,
    rows_per_page: int = 500,
) -> Tuple[List[str], Dict[str, Any]]:
    """Includes BOTH lower (`2021-10-01`) AND snapshot upper (`<= snapshot_dateT23:59:59Z`) bounds (`§311.3 #3`)."""
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    collected: List[str] = []
    seen: Set[str] = set()
    start = 0
    expected_total: Optional[int] = None
    pages = 0
    upper_ts = f"{snapshot_date.isoformat()}T23:59:59Z"

    while True:
        payload = {
            "query": {
                "type": "group",
                "logical_operator": "and",
                "nodes": [
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "ELECTRON MICROSCOPY"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater", "value": "2021-09-30T23:59:59Z"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less_or_equal", "value": upper_ts}},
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
    return sorted(collected), {
        "total_count": expected_total, "pages_fetched": pages, "rows_per_page": int(rows_per_page),
        "window_lower_date": CARD7_WINDOW_START_DATE.isoformat(), "snapshot_upper_ts": upper_ts,
    }


def fetch_reconciled_graphql_entries(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    ids: Sequence[str],
    *,
    batch_size: int = 50,
    allow_missing_ids: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    url = "https://data.rcsb.org/graphql"
    req_ids = sorted({str(x).upper() for x in ids})
    for x in req_ids:
        if not is_clean_nonws_id(x):
            raise Gate1Card7Error(f"ERR_BAD_GQL_REQ_ID: {x!r}")
    allow_miss = set(allow_missing_ids or set())
    out: Dict[str, Dict[str, Any]] = {}

    for i in range(0, len(req_ids), int(batch_size)):
        batch = req_ids[i : i + int(batch_size)]
        batch_set = set(batch)
        resp = transport(url, {"query": GQL_ENTRY_QUERY, "variables": {"ids": batch}})
        if not isinstance(resp, dict) or not isinstance(resp.get("data"), dict):
            raise Gate1Card7Error("ERR_GQL_MALFORMED_RESPONSE")
        if resp.get("errors"):
            raise Gate1Card7Error(f"ERR_GQL_ERRORS: {str(resp['errors'])[:200]}")
        entries = resp["data"].get("entries")
        if not isinstance(entries, list):
            raise Gate1Card7Error("ERR_GQL_ENTRIES_NOT_LIST")

        seen_in_batch: Set[str] = set()
        for ent in entries:
            if ent is None:
                continue
            pid = ent.get("rcsb_id")
            if not is_clean_nonws_id(pid):
                raise Gate1Card7Error(f"ERR_GQL_BAD_RCSB_ID: {pid!r}")
            pid_u = pid.upper()
            if pid_u not in batch_set:
                raise Gate1Card7Error(f"ERR_GQL_UNEXPECTED_EXTRA_ID:{pid_u}")
            if pid_u in seen_in_batch or pid_u in out:
                raise Gate1Card7Error(f"ERR_GQL_DUPLICATE_ENTRY:{pid_u}")
            seen_in_batch.add(pid_u)
            out[pid_u] = ent

        missing_batch = sorted(batch_set - seen_in_batch - allow_miss)
        if missing_batch:
            raise Gate1Card7Error(f"ERR_GRAPHQL_MISSING_IDS: {missing_batch[:10]} (n={len(missing_batch)})")

    return out


def compute_exact_ba1_mw_kda(prot_seq: str, rna_seq: str) -> float:
    mw_prot = sum(_AA_RES_MASS_DA[c] for c in prot_seq) + 18.015
    mw_rna = sum(_RNA_RES_MASS_DA[c] for c in rna_seq) + 18.015
    return (mw_prot + mw_rna) / 1000.0


_LEGAL_PROT_AA: Set[str] = CANONICAL_AA_20 | {"B", "Z", "J", "U", "O", "X"}
_BLOSUM_POS_AA: Set[str] = CANONICAL_AA_20 | {"B", "Z"}
_NON20_NEG_OR_AMB_AA: Set[str] = {"X", "U", "O", "J"}
_RE_RAW_POLY_TOKEN = re.compile(r"\(([A-Z0-9]{1,5})\)|([A-Z])")

POLYPEPTIDE_D_GRAPH_ROLE_DISCLOSURE = (
    "Only polypeptide(L) sequences enter MMseqs2 sequence-alignment homology edges. "
    "Verified background polypeptide(D) entities are accounted in rcsb_entry_info.polymer_entity_count_protein "
    "(declared == n_L + n_D), undergo full string/length/token/nonstd integrity validation, retain canonical SHA-256 digests, "
    "are strictly excluded from Track-1 and historical-80, and contribute ONLY verified external RCSB cluster30/UniProt/Pfam "
    "links (NOT MMseqs2 D-vs-L sequence edges; never claimed as MMseqs2 L+D sequence-aligned)."
)


def _tokenize_raw_poly_strict(clean_raw: str) -> Optional[List[str]]:
    """Strictly decomposes raw polymer sequence into single legal AA letters or `(CCD)` tokens (zero stray chars)."""
    if not clean_raw:
        return None
    toks: List[str] = []
    pos = 0
    n = len(clean_raw)
    while pos < n:
        m = _RE_RAW_POLY_TOKEN.match(clean_raw, pos)
        if m is None:
            return None
        if m.group(2) is not None:
            ch = m.group(2)
            if ch not in _LEGAL_PROT_AA:
                return None
            toks.append(ch)
        else:
            toks.append(m.group(0))  # parenthesized CCD like (MSE) or (DAL)
        pos = m.end()
    return toks


def _validate_polypeptide_entity_strict(
    *,
    eid: str,
    prefix: str,
    seq_can: Any,
    seq_raw: Any,
    seq_len_field: Any,
    nonstd_cnt: Any,
) -> Tuple[Optional[str], Optional[str], int, List[str]]:
    """
    Strict shared integrity check for BOTH `polypeptide(L)` and `polypeptide(D)` (§327.4 Blocker 2):
      - Rejects non-str `seq_can` / `seq_raw` (e.g. int 1234, None, list, bool);
      - Rejects illegal characters outside `_LEGAL_PROT_AA`;
      - Requires `len(clean_can) == seq_len_field > 0` and `0 <= nonstd_int <= len(clean_can)`;
      - Strictly tokenizes `clean_raw` (`(CCD)` or legal single AA) and enforces `len(raw_toks) == len(clean_can)`;
      - For `nonstd == 0`: requires `clean_raw == clean_can`;
      - For `nonstd > 0`: requires `n_nonstd_toks > 0` and every unmodified single-char canonical position matches `clean_can`.
    """
    issues: List[str] = []
    if type(seq_can) is not str or type(seq_raw) is not str:
        issues.append(f"{prefix}_{eid}_SEQ_NOT_STR")
        return None, None, -1, issues
    clean_can = re.sub(r"\s+", "", seq_can).upper()
    clean_raw = re.sub(r"\s+", "", seq_raw).upper()
    if not clean_can or not clean_raw or isinstance(seq_len_field, bool) or not isinstance(seq_len_field, int) or seq_len_field <= 0:
        issues.append(f"{prefix}_{eid}_MISSING_SEQ_OR_LEN")
        return None, None, -1, issues
    if len(clean_can) != int(seq_len_field):
        issues.append(f"{prefix}_{eid}_LEN_CONTRADICTION:{len(clean_can)}!={seq_len_field}")
        return None, None, -1, issues
    bad_can = sorted({ch for ch in clean_can if ch not in _LEGAL_PROT_AA})
    if bad_can:
        issues.append(f"{prefix}_{eid}_ILLEGAL_CAN_AA:{bad_can}")
        return None, None, -1, issues
    if isinstance(nonstd_cnt, bool) or not isinstance(nonstd_cnt, int) or nonstd_cnt < 0 or nonstd_cnt > len(clean_can):
        issues.append(f"{prefix}_{eid}_INVALID_NONSTD_COUNT:{nonstd_cnt!r}_LEN_{len(clean_can)}")
        return None, None, -1, issues
    nonstd_int = int(nonstd_cnt)
    raw_toks = _tokenize_raw_poly_strict(clean_raw)
    if raw_toks is None:
        issues.append(f"{prefix}_{eid}_MALFORMED_RAW_TOKENS")
        return None, None, nonstd_int, issues
    if len(raw_toks) != len(clean_can):
        issues.append(f"{prefix}_{eid}_RAW_TOKEN_LEN_MISMATCH:{len(raw_toks)}!={len(clean_can)}")
        return None, None, nonstd_int, issues
    if nonstd_int == 0:
        if clean_raw != clean_can:
            issues.append(f"{prefix}_{eid}_UNMODIFIED_RAW_VS_CAN_MISMATCH")
            return None, None, nonstd_int, issues
    else:
        n_nonstd_toks = sum(1 for tk in raw_toks if len(tk) > 1 or tk not in CANONICAL_AA_20)
        if n_nonstd_toks == 0:
            issues.append(f"{prefix}_{eid}_MODIFIED_NO_NONSTD_TOKENS")
            return None, None, nonstd_int, issues
        for tk, c_ch in zip(raw_toks, clean_can):
            if len(tk) == 1 and tk in CANONICAL_AA_20 and tk != c_ch:
                issues.append(f"{prefix}_{eid}_MODIFIED_RAW_STD_POS_MISMATCH")
                return None, None, nonstd_int, issues
    return clean_can, clean_raw, nonstd_int, issues


def parse_and_screen_entry_metadata(
    ent: Dict[str, Any],
    ncbi_parents: Dict[int, int],
    *,
    snapshot_date: date,
) -> Dict[str, Any]:
    """
    Parses AND audits BOTH graph-level protein/obs_spr completeness (`graph_prot_complete`) AND
    Track-1 pre-EMDB screening (strict raw EMDB ID audit, taxonomy, date, BA1)!
    """
    pid = str(ent["rcsb_id"]).upper()
    acc = ent.get("rcsb_accession_info") or {}
    rel_d = parse_strict_iso_day(acc.get("initial_release_date"))
    rel_day = rel_d.isoformat() if rel_d is not None else ""
    rel_date_future = bool(rel_d is not None and rel_d > snapshot_date)
    rel_day_valid = bool(rel_d is not None and not rel_date_future and rel_d >= date(1970, 1, 1))

    # Strict obs_spr parsing (§311.3 #2): validate types & endpoints!
    obs_spr_edges: List[Dict[str, str]] = []
    raw_obs = ent.get("pdbx_database_PDB_obs_spr")
    if raw_obs is not None:
        if not isinstance(raw_obs, list):
            raise Gate1Card7Error(f"ERR_MALFORMED_OBS_SPR_RECORD:{pid}")
        for obs in raw_obs:
            if not isinstance(obs, dict):
                raise Gate1Card7Error(f"ERR_MALFORMED_OBS_SPR_RECORD:{pid}")
            otype = str(obs.get("id") or "").strip().upper()
            p_a = obs.get("pdb_id")
            p_b = obs.get("replace_pdb_id")
            if otype not in _ALLOWED_OBS_SPR_TYPES or not is_clean_nonws_id(p_a) or not is_clean_nonws_id(p_b):
                raise Gate1Card7Error(f"ERR_MALFORMED_OBS_SPR_RECORD:{pid}:{obs!r}")
            pa_u, pb_u = str(p_a).upper(), str(p_b).upper()
            if pid not in (pa_u, pb_u) or pa_u == pb_u:
                raise Gate1Card7Error(f"ERR_OBS_SPR_ENDPOINT_MISMATCH_OR_SELF:{pid}:{obs!r}")
            obs_spr_edges.append({"type": otype, "pdb_id": pa_u, "replace_pdb_id": pb_u, "source_entry": pid})

    # Strict raw linked EMDB ID reconciliation (§311.3 #4: NEVER silently drop whitespace/malformed IDs!)
    cid_blk = ent.get("rcsb_entry_container_identifiers") or {}
    raw_emdbs = cid_blk.get("emdb_ids")
    malformed_emdb_ids: List[Any] = []
    emdb_ids: List[str] = []
    if raw_emdbs is not None:
        if not isinstance(raw_emdbs, list):
            malformed_emdb_ids.append(raw_emdbs)
        else:
            for x in raw_emdbs:
                if not is_clean_nonws_id(x) or parse_emdb_numeric_id(x) is None:
                    malformed_emdb_ids.append(x)
                else:
                    emdb_ids.append(x.upper())
    emdb_ids = sorted(set(emdb_ids), key=lambda s: parse_emdb_numeric_id(s) or 0)

    title = str((ent.get("struct") or {}).get("title") or "")
    kw_blk = ent.get("struct_keywords") or {}
    kw_txt = str(kw_blk.get("pdbx_keywords") or "") + " " + str(kw_blk.get("text") or "")

    einfo = ent.get("rcsb_entry_info") or {}
    ei_p_raw = einfo.get("polymer_entity_count_protein")
    ei_p_valid = (not isinstance(ei_p_raw, bool) and isinstance(ei_p_raw, int) and ei_p_raw >= 0)

    poly_ents = ent.get("polymer_entities")
    if not isinstance(poly_ents, list) or len(poly_ents) == 0:
        return {
            "pdb_id": pid, "release_date": rel_day, "release_date_obj": rel_d,
            "post_2025_07_01": False, "emdb_ids": emdb_ids, "raw_emdb_ids": raw_emdbs,
            "malformed_emdb_ids": malformed_emdb_ids, "obs_spr_edges": obs_spr_edges,
            "pre_emdb_status": "ELIGIBILITY_UNKNOWN_MISSING_POLYMER_ENTITIES",
            "graph_prot_complete": False, "graph_prot_issues": ["MISSING_POLYMER_ENTITIES"],
            "n_ent_prot_l": 0, "n_ent_prot_d": 0, "declared_ei_p": None, "prot_d_entities_by_eid": {},
            "prot_seqs_by_eid": {}, "entity_to_prot_seq_sha256": {}, "rna_seqs_by_eid": {},
            "prot_clusters_30": [], "prot_pfams": [], "prot_uniprots": [],
            "prot_annotated_externally": False, "has_valid_prot_seq": False,
        }

    prot_seqs_by_eid: Dict[str, str] = {}
    prot_d_entities_by_eid: Dict[str, Dict[str, Any]] = {}
    entity_to_prot_seq_sha256: Dict[str, str] = {}
    rna_seqs_by_eid: Dict[str, str] = {}
    prot_raw_seqs_by_eid: Dict[str, str] = {}
    rna_raw_seqs_by_eid: Dict[str, str] = {}
    prot_nonstd_by_eid: Dict[str, int] = {}
    rna_nonstd_by_eid: Dict[str, int] = {}
    asym_owner_by_asym: Dict[str, str] = {}
    entity_asyms_by_eid: Dict[str, Set[str]] = {}

    prot_clusters_30: Set[int] = set()
    prot_pfams: Set[str] = set()
    prot_uniprots: Set[str] = set()

    n_ent_prot = 0
    n_ent_prot_d = 0
    n_ent_rna = 0
    n_ent_dna = 0
    has_forbidden_poly_type = False
    is_viral = bool(VIRAL_RE.search(title) or VIRAL_RE.search(kw_txt))
    is_antibody_fab = bool(ANTIBODY_FAB_RE.search(title) or ANTIBODY_FAB_RE.search(kw_txt))
    unknown_taxonomy = False
    seq_len_contradiction = False
    missing_seq_or_len = False
    bad_entity_asym = False
    graph_prot_issues: List[str] = []
    seen_eids: Set[str] = set()

    for pe in poly_ents:
        if not isinstance(pe, dict):
            missing_seq_or_len = True
            graph_prot_issues.append("MALFORMED_POLYMER_ENTITY_OBJ")
            continue
        pcid = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        eid = pcid.get("entity_id")
        if not is_clean_nonws_id(eid) or eid in seen_eids:
            return {
                "pdb_id": pid, "release_date": rel_day, "release_date_obj": rel_d,
                "post_2025_07_01": False, "emdb_ids": emdb_ids, "raw_emdb_ids": raw_emdbs,
                "malformed_emdb_ids": malformed_emdb_ids, "obs_spr_edges": obs_spr_edges,
                "pre_emdb_status": "ELIGIBILITY_UNKNOWN_INVALID_OR_DUP_ENTITY_ID",
                "graph_prot_complete": False, "graph_prot_issues": ["INVALID_OR_DUP_ENTITY_ID"],
                "n_ent_prot_l": 0, "n_ent_prot_d": 0, "declared_ei_p": None, "prot_d_entities_by_eid": {},
                "prot_seqs_by_eid": {}, "entity_to_prot_seq_sha256": {}, "rna_seqs_by_eid": {},
                "prot_clusters_30": [], "prot_pfams": [], "prot_uniprots": [],
                "prot_annotated_externally": False, "has_valid_prot_seq": False,
            }
        seen_eids.add(eid)

        e_asyms = pcid.get("asym_ids")
        if not isinstance(e_asyms, list) or len(e_asyms) == 0:
            bad_entity_asym = True
            entity_asyms_by_eid[eid] = set()
        else:
            aset: Set[str] = set()
            for a_id in e_asyms:
                if not is_clean_nonws_id(a_id) or a_id in aset or a_id in asym_owner_by_asym:
                    bad_entity_asym = True
                else:
                    aset.add(a_id)
                    asym_owner_by_asym[a_id] = eid
            entity_asyms_by_eid[eid] = aset

        ep = pe.get("entity_poly") or {}
        ptype = str(ep.get("type") or "")
        desc = str((pe.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "")
        if VIRAL_RE.search(desc):
            is_viral = True
        if ANTIBODY_FAB_RE.search(desc):
            is_antibody_fab = True

        orgs = pe.get("rcsb_entity_source_organism")
        if not isinstance(orgs, list) or len(orgs) == 0:
            unknown_taxonomy = True
        else:
            for org in orgs:
                if not isinstance(org, dict):
                    unknown_taxonomy = True
                    continue
                sname = str(org.get("scientific_name") or "")
                if VIRAL_RE.search(sname):
                    is_viral = True
                tid = org.get("ncbi_taxonomy_id")
                if tid is None or isinstance(tid, bool) or not isinstance(tid, int) or tid <= 0 or (tid not in ncbi_parents):
                    unknown_taxonomy = True
                else:
                    if is_viral_taxid(tid, ncbi_parents):
                        is_viral = True

        seq_can = ep.get("pdbx_seq_one_letter_code_can")
        seq_raw = ep.get("pdbx_seq_one_letter_code")
        seq_len_field = ep.get("rcsb_sample_sequence_length")
        nonstd_cnt = ep.get("rcsb_non_std_monomer_count")

        seq_can_str_ok = (type(seq_can) is str)
        seq_raw_str_ok = (type(seq_raw) is str)
        clean_can = re.sub(r"\s+", "", seq_can).upper() if seq_can_str_ok else ""
        clean_raw = re.sub(r"\s+", "", seq_raw).upper() if seq_raw_str_ok else ""
        ent_missing_seq = ((not seq_can_str_ok) or (not clean_can) or isinstance(seq_len_field, bool) or not isinstance(seq_len_field, int) or seq_len_field <= 0)
        ent_len_bad = (not ent_missing_seq) and (len(clean_can) != int(seq_len_field))
        if ent_missing_seq:
            missing_seq_or_len = True
        if ent_len_bad:
            seq_len_contradiction = True

        nonstd_int = int(nonstd_cnt) if (not isinstance(nonstd_cnt, bool) and isinstance(nonstd_cnt, int) and nonstd_cnt >= 0) else -1

        if ptype == "polypeptide(L)":
            n_ent_prot += 1
            v_can, v_raw, v_nonstd, v_issues = _validate_polypeptide_entity_strict(
                eid=eid, prefix="PROT_ENTITY",
                seq_can=seq_can, seq_raw=seq_raw, seq_len_field=seq_len_field, nonstd_cnt=nonstd_cnt,
            )
            if v_issues:
                graph_prot_issues.extend(v_issues)
            else:
                assert v_can is not None and v_raw is not None
                prot_seqs_by_eid[eid] = v_can
                entity_to_prot_seq_sha256[eid] = sha256_bytes(v_can.encode("utf-8"))
                prot_raw_seqs_by_eid[eid] = v_raw
                prot_nonstd_by_eid[eid] = v_nonstd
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
            n_ent_rna += 1
            if seq_can_str_ok and clean_can:
                rna_seqs_by_eid[eid] = clean_can
            rna_raw_seqs_by_eid[eid] = clean_raw
            rna_nonstd_by_eid[eid] = nonstd_int
        elif ptype == "polypeptide(D)":
            # Track-1 & historical-80 NEVER relax: polypeptide(D) is strictly excluded from Track-1 and forbidden on hist-80.
            # Must pass full string/length/token/nonstd integrity validation BEFORE recording or accepting external links (§327.4 Blocker 2)!
            has_forbidden_poly_type = True
            n_ent_prot_d += 1
            v_can, v_raw, v_nonstd, v_issues = _validate_polypeptide_entity_strict(
                eid=eid, prefix="PROT_D_ENTITY",
                seq_can=seq_can, seq_raw=seq_raw, seq_len_field=seq_len_field, nonstd_cnt=nonstd_cnt,
            )
            if v_issues:
                graph_prot_issues.extend(v_issues)
            else:
                assert v_can is not None and v_raw is not None
                d_ext_c30 = sorted({int(cm["cluster_id"]) for cm in (pe.get("rcsb_cluster_membership") or []) if isinstance(cm, dict) and cm.get("identity") == 30 and isinstance(cm.get("cluster_id"), int)})
                d_ext_up = sorted({up.upper() for up in (pcid.get("uniprot_ids") or []) if is_clean_nonws_id(up)})
                d_ext_pf = sorted({str(ann["annotation_id"]).upper() for ann in (pe.get("rcsb_polymer_entity_annotation") or []) if isinstance(ann, dict) and str(ann.get("type") or "").upper() == "PFAM" and is_clean_nonws_id(ann.get("annotation_id"))})
                prot_d_entities_by_eid[eid] = {
                    "entity_id": eid,
                    "type": ptype,
                    "seq_len": len(v_can),
                    "nonstd_count": v_nonstd,
                    "can_seq_sha256": sha256_bytes(v_can.encode("utf-8")),
                    "mmseqs2_aligned": False,
                    "external_annotations_used": {"cluster30": d_ext_c30, "uniprot": d_ext_up, "pfam": d_ext_pf},
                }
                prot_clusters_30.update(d_ext_c30)
                prot_uniprots.update(d_ext_up)
                prot_pfams.update(d_ext_pf)
        elif ptype == "polydeoxyribonucleotide":
            n_ent_dna += 1
            has_forbidden_poly_type = True
        else:
            has_forbidden_poly_type = True
            if "polypeptide" in ptype.lower():
                graph_prot_issues.append(f"NON_L_POLYPEPTIDE_ENTITY_{eid}:{ptype}")

    if not ei_p_valid:
        graph_prot_issues.append("ENTRY_INFO_PROT_COUNT_MISSING_OR_INVALID")
    elif int(ei_p_raw) != (n_ent_prot + n_ent_prot_d):
        graph_prot_issues.append(f"ENTRY_INFO_PROT_COUNT_MISMATCH:declared={ei_p_raw},obs_l={n_ent_prot},obs_d={n_ent_prot_d}")
    if (n_ent_prot + n_ent_prot_d) == 0 or len(prot_seqs_by_eid) != n_ent_prot or len(prot_d_entities_by_eid) != n_ent_prot_d:
        graph_prot_issues.append(f"INCOMPLETE_PROT_SEQ_COVERAGE:l={len(prot_seqs_by_eid)}/{n_ent_prot},d={len(prot_d_entities_by_eid)}/{n_ent_prot_d}")

    graph_prot_complete = (len(graph_prot_issues) == 0)

    base_rec: Dict[str, Any] = {
        "pdb_id": pid,
        "release_date": rel_day,
        "release_date_obj": rel_d,
        "post_2025_07_01": (rel_day_valid and rel_day >= CARD7_TRACK1_MIN_DATE),
        "emdb_ids": emdb_ids,
        "raw_emdb_ids": raw_emdbs,
        "malformed_emdb_ids": malformed_emdb_ids,
        "obs_spr_edges": obs_spr_edges,
        "title": title[:200],
        "graph_prot_complete": graph_prot_complete,
        "graph_prot_issues": graph_prot_issues,
        "n_ent_prot_l": n_ent_prot,
        "n_ent_prot_d": n_ent_prot_d,
        "declared_ei_p": int(ei_p_raw) if ei_p_valid else None,
        "prot_seqs_by_eid": prot_seqs_by_eid,
        "prot_d_entities_by_eid": prot_d_entities_by_eid,
        "entity_to_prot_seq_sha256": entity_to_prot_seq_sha256,
        "rna_seqs_by_eid": rna_seqs_by_eid,
        "prot_clusters_30": sorted(prot_clusters_30),
        "prot_pfams": sorted(prot_pfams),
        "prot_uniprots": sorted(prot_uniprots),
        "prot_annotated_externally": bool(prot_clusters_30 or prot_pfams or prot_uniprots),
        "has_valid_prot_seq": bool(graph_prot_complete and len(prot_seqs_by_eid) > 0),
        "is_viral": is_viral,
        "is_antibody_fab": is_antibody_fab,
        "unknown_taxonomy": unknown_taxonomy,
    }

    if rel_d is None:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_INVALID_RELEASE_DATE"
        return base_rec
    if rel_date_future or not rel_day_valid:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_FUTURE_OR_OOB_RELEASE_DATE"
        return base_rec
    if is_viral:
        base_rec["pre_emdb_status"] = "EXCLUDED_VIRAL"
        return base_rec
    if unknown_taxonomy:
        base_rec["pre_emdb_status"] = "QUARANTINED_UNKNOWN_TAXONOMY"
        return base_rec
    if is_antibody_fab:
        base_rec["pre_emdb_status"] = "EXCLUDED_ANTIBODY_FAB_BINDER"
        return base_rec

    try:
        ei_p = strict_nonneg_int(einfo.get("polymer_entity_count_protein"), "ei_prot")
        ei_r = strict_nonneg_int(einfo.get("polymer_entity_count_RNA"), "ei_rna")
        ei_d = strict_nonneg_int(einfo.get("polymer_entity_count_DNA"), "ei_dna")
    except Gate1Card7Error:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BAD_ENTRY_POLY_COUNTS"
        return base_rec
    if ei_d > 0 or has_forbidden_poly_type:
        base_rec["pre_emdb_status"] = "EXCLUDED_DNA_OR_FORBIDDEN_POLYMER"
        return base_rec
    if ei_p != n_ent_prot or ei_r != n_ent_rna or ei_d != n_ent_dna:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_ENTRY_VS_ENTITY_COUNT_CONTRADICTION"
        return base_rec
    if missing_seq_or_len:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_MISSING_SEQ_OR_LEN"
        return base_rec
    if seq_len_contradiction:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_DECLARED_SEQ_LEN_CONTRADICTION"
        return base_rec
    if bad_entity_asym:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BAD_OR_COLLIDING_ENTITY_ASYM_IDS"
        return base_rec
    if malformed_emdb_ids:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_MALFORMED_EMDB_ID"
        return base_rec
    if not emdb_ids:
        base_rec["pre_emdb_status"] = "EXCLUDED_NO_EMDB_ID"
        return base_rec

    ba1_matches = [
        a for a in (ent.get("assemblies") or [])
        if isinstance(a, dict) and str((a.get("rcsb_assembly_container_identifiers") or {}).get("assembly_id")) == "1"
    ]
    if len(ba1_matches) == 0:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_NO_BA1"
        return base_rec
    if len(ba1_matches) > 1:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_DUPLICATE_BA1"
        return base_rec
    ba1_obj = ba1_matches[0]

    ainfo = ba1_obj.get("rcsb_assembly_info") or {}
    try:
        a_ent_tot = strict_nonneg_int(ainfo.get("polymer_entity_count"), "ba1_ent_tot")
        a_ent_p = strict_nonneg_int(ainfo.get("polymer_entity_count_protein"), "ba1_ent_p")
        a_ent_r = strict_nonneg_int(ainfo.get("polymer_entity_count_RNA"), "ba1_ent_r")
        a_ent_d = strict_nonneg_int(ainfo.get("polymer_entity_count_DNA"), "ba1_ent_d")
        n_p_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count_protein"), "ba1_prot_inst")
        n_r_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count_RNA"), "ba1_rna_inst")
        n_d_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count_DNA"), "ba1_dna_inst")
        n_tot_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count"), "ba1_tot_inst")
        n_nonpoly_inst = strict_nonneg_int(ainfo.get("nonpolymer_entity_instance_count"), "ba1_nonpoly_inst")
        ba1_mono_cnt = strict_nonneg_int(ainfo.get("polymer_monomer_count"), "ba1_mono_cnt")
    except Gate1Card7Error:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BAD_BA1_COUNTS"
        return base_rec

    if a_ent_d > 0 or n_d_inst > 0:
        base_rec["pre_emdb_status"] = "EXCLUDED_BA1_CONTAINS_DNA"
        return base_rec
    if a_ent_tot != (a_ent_p + a_ent_r) or n_tot_inst != (n_p_inst + n_r_inst):
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_POLYMER_COUNT_CONTRADICTION"
        return base_rec

    p_insts = ba1_obj.get("polymer_entity_instances")
    if not isinstance(p_insts, list) or len(p_insts) != n_tot_inst:
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_INSTANCE_MISMATCH"
        return base_rec

    ba1_prot_eids: List[str] = []
    ba1_rna_eids: List[str] = []
    seen_asyms: Set[str] = set()
    computed_mono_sum = 0
    for inst in p_insts:
        ic = (inst or {}).get("rcsb_polymer_entity_instance_container_identifiers") or {}
        ieid = ic.get("entity_id")
        iasym = ic.get("asym_id")
        if not is_clean_nonws_id(ieid) or not is_clean_nonws_id(iasym) or iasym in seen_asyms:
            base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_BAD_INSTANCE_ID"
            return base_rec
        if ieid not in entity_asyms_by_eid or iasym not in entity_asyms_by_eid[ieid]:
            base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_ASYM_NOT_IN_ENTITY"
            return base_rec
        seen_asyms.add(iasym)
        if ieid in prot_seqs_by_eid:
            ba1_prot_eids.append(ieid)
            computed_mono_sum += len(prot_seqs_by_eid[ieid])
        elif ieid in rna_seqs_by_eid:
            ba1_rna_eids.append(ieid)
            computed_mono_sum += len(rna_seqs_by_eid[ieid])
        else:
            base_rec["pre_emdb_status"] = "EXCLUDED_BA1_UNKNOWN_OR_FORBIDDEN_ENTITY"
            return base_rec

    if (
        len(ba1_prot_eids) != n_p_inst
        or len(ba1_rna_eids) != n_r_inst
        or len(set(ba1_prot_eids)) != a_ent_p
        or len(set(ba1_rna_eids)) != a_ent_r
        or computed_mono_sum != ba1_mono_cnt
    ):
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_STOICH_OR_MONOMER_CONTRADICTION"
        return base_rec

    np_insts = ba1_obj.get("nonpolymer_entity_instances")
    if np_insts is None:
        if n_nonpoly_inst > 0:
            base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_NONPOLY_LIST_MISSING"
            return base_rec
        np_insts_clean: List[Any] = []
    elif not isinstance(np_insts, list):
        base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_NONPOLY_LIST_MALFORMED"
        return base_rec
    else:
        np_insts_clean = np_insts
        if len(np_insts_clean) != n_nonpoly_inst:
            base_rec["pre_emdb_status"] = "ELIGIBILITY_UNKNOWN_BA1_NONPOLY_COUNT_CONTRADICTION"
            return base_rec

    base_rec["ba1_prot_chains"] = n_p_inst
    base_rec["ba1_rna_chains"] = n_r_inst
    base_rec["ba1_nonpoly_instance_count"] = n_nonpoly_inst
    if n_nonpoly_inst > 0:
        base_rec["ba1_nonpoly_ccd_ids"] = sorted(
            str(((npi or {}).get("rcsb_nonpolymer_entity_instance_container_identifiers") or {}).get("comp_id") or "")
            for npi in np_insts_clean
        )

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

    return {"ok": True, "reason": "OK", "n_tokens": n_tokens, "n_atoms": n_atoms, "topology_sha256": str(topo["topology_sha256"])}


def run_mmseqs2_prot_edges(
    prot_seqs_by_ek: Dict[str, str],
    *,
    strict_full_self_hit_pdbs: Optional[Set[str]] = None,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    expected_sha: str = PINNED_MMSEQS_SHA256,
) -> Dict[str, Any]:
    """
    Runs deterministic CPU MMseqs2 all-vs-all protein homology search (`§327.4 Blocker 1` source-aware):
      - Rejects ANY character outside `_LEGAL_PROT_AA` (`CANONICAL_AA_20 | {B,Z,J,U,O,X}`) immediately;
      - Tracks exact entity owners per deduplicated sequence `uid`;
      - If ANY owner PDB belongs to `strict_full_self_hit_pdbs` (historical-80 + transitive aliases),
        the sequence MUST NOT be all-`X/U/O` and MUST satisfy exact full-length `1..qlen` `fident==1.0` self-hit;
      - Pure 20-AA (+ B/Z) sequences ALWAYS require exact full-length `1..qlen` `fident==1.0` self-hit;
      - Background-only sequences containing legal `{X,U,O,J}` with >=1 positive BLOSUM62 residue may satisfy
        exact diagonal local self-hit (`qstart==tstart, qend==tend, fident==1.0`) and are audited in full in
        `partial_non20_local_self_hit_audit`; background-only all-`{X,U,O}` chains are audited in `unalignable_all_xuo_entities`.
    """
    if sha256_file(mmseqs_bin) != expected_sha.lower():
        raise Gate1Card7Error("ERR_MMSEQS_SHA_MISMATCH")
    if not prot_seqs_by_ek:
        return {
            "edges_ek": [], "n_unique_prots": 0, "n_raw_tsv_rows": 0, "max_seqs_cap": 0,
            "max_hits_per_query": 0, "query_fa_sha256": None, "tsv_sha256": None,
            "n_unalignable_all_xuo_entities": 0, "unalignable_all_xuo_entities": [],
            "n_partial_non20_local_self_hit_uids": 0, "partial_non20_local_self_hit_audit": [],
        }

    strict_owners = set(strict_full_self_hit_pdbs or set())
    unique_seq_by_uid: Dict[str, str] = {}
    ek_by_uid: Dict[str, List[str]] = defaultdict(list)
    uid_has_strict_owner: Dict[str, bool] = defaultdict(bool)
    unalignable_all_xuo_entities: List[Dict[str, Any]] = []

    for ek in sorted(prot_seqs_by_ek.keys()):
        seq = prot_seqs_by_ek[ek]
        if type(seq) is not str or not seq:
            raise Gate1Card7Error(f"ERR_MMSEQS_EMPTY_OR_NONSTR_SEQ:{ek}")
        illegal_chars = sorted({ch for ch in seq if ch not in _LEGAL_PROT_AA})
        if illegal_chars:
            raise Gate1Card7Error(f"ERR_MMSEQS_ILLEGAL_AA_CHAR:{ek}:{illegal_chars}")
        owner_pid = ek.split("|", 1)[0]
        is_strict = (owner_pid in strict_owners)
        if not any(ch in _BLOSUM_POS_AA for ch in seq):
            if is_strict:
                raise Gate1Card7Error(f"ERR_MMSEQS_STRICT_HIST_ALL_XUO_FORBIDDEN:{ek}")
            if not all(ch in {"X", "U", "O"} for ch in seq):
                raise Gate1Card7Error(f"ERR_MMSEQS_UNKNOWN_ALPHABET_NO_POS_AA:{ek}:{sorted(set(seq))}")
            unalignable_all_xuo_entities.append({
                "entity_key": ek,
                "seq_len": len(seq),
                "unique_chars": sorted(set(seq)),
                "seq_sha256": sha256_bytes(seq.encode("utf-8")),
            })
            continue
        uid = "PSEQ_" + hashlib.sha256(seq.encode("utf-8")).hexdigest()[:16]
        unique_seq_by_uid[uid] = seq
        ek_by_uid[uid].append(ek)
        if is_strict:
            uid_has_strict_owner[uid] = True

    if not unique_seq_by_uid:
        return {
            "edges_ek": [], "n_unique_prots": 0, "n_raw_tsv_rows": 0, "max_seqs_cap": 0,
            "max_hits_per_query": 0, "query_fa_sha256": None, "tsv_sha256": None,
            "n_unalignable_all_xuo_entities": len(unalignable_all_xuo_entities),
            "unalignable_all_xuo_entities": unalignable_all_xuo_entities,
            "n_partial_non20_local_self_hit_uids": 0, "partial_non20_local_self_hit_audit": [],
        }

    max_seqs_cap = max(10000, len(unique_seq_by_uid) + 100)
    with tempfile.TemporaryDirectory(prefix="c7_g1v7_mmseqs_") as td_s:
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
            "-e", "1e9", "--max-seqs", str(max_seqs_cap), "--mask", "0", "--comp-bias-corr", "0",
            "--format-output", "query,target,fident,alnlen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not out_tsv.is_file():
            raise Gate1Card7Error(f"ERR_MMSEQS_EXEC_FAILED: rc={p.returncode} {p.stderr[:200]}")
        tsv_txt = out_tsv.read_text(encoding="utf-8")

    full_self_ok: Set[str] = set()
    best_local_self: Dict[str, Dict[str, Any]] = {}
    hits_per_q: Dict[str, int] = defaultdict(int)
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
        hits_per_q[q] += 1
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
        if q == t and fident == 1.0 and qstart == tstart and qend == tend:
            if qstart == 1 and qend == qlen:
                full_self_ok.add(q)
            else:
                qseq_str = unique_seq_by_uid[q]
                non20_present = sorted({ch for ch in qseq_str if ch in _NON20_NEG_OR_AMB_AA})
                if (not uid_has_strict_owner[q]) and non20_present and (qend - qstart + 1) >= 1:
                    span = qend - qstart + 1
                    prev = best_local_self.get(q)
                    cand_rec = {
                        "uid": q,
                        "entity_keys": sorted(ek_by_uid[q]),
                        "qlen": qlen,
                        "qstart": qstart,
                        "qend": qend,
                        "tstart": tstart,
                        "tend": tend,
                        "span": span,
                        "fident": fident,
                        "non20_chars": non20_present,
                    }
                    if prev is None or (span, -qstart) > (prev["span"], -prev["qstart"]):
                        best_local_self[q] = cand_rec
        q_span = qend - qstart + 1
        t_span = tend - tstart + 1
        if (
            fident >= CARD7_PROT_MIN_FIDENT
            and (q_span * CARD7_PROT_MIN_COV_DEN >= qlen * CARD7_PROT_MIN_COV_NUM)
            and (t_span * CARD7_PROT_MIN_COV_DEN >= tlen * CARD7_PROT_MIN_COV_NUM)
        ):
            a, b = (q, t) if q <= t else (t, q)
            qualifying_uid_pairs.add((a, b))

    self_ok = full_self_ok | set(best_local_self.keys())
    missing_self = sorted(set(unique_seq_by_uid.keys()) - self_ok)
    if missing_self:
        missing_detail = [f"{u}({','.join(sorted(ek_by_uid[u])[:3])})" for u in missing_self]
        raise Gate1Card7Error(f"ERR_MMSEQS_MISSING_SELF_HIT (n={len(missing_self)}): {missing_detail}")
    partial_audit = [best_local_self[u] for u in sorted(best_local_self.keys()) if u not in full_self_ok]

    max_hits = max(hits_per_q.values()) if hits_per_q else 0
    if max_hits >= max_seqs_cap:
        raise Gate1Card7Error(f"ERR_MMSEQS_MAX_SEQS_TRUNCATION:{max_hits}>={max_seqs_cap}")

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
        "max_seqs_cap": max_seqs_cap,
        "max_hits_per_query": max_hits,
        "query_fa_sha256": sha256_bytes(fa_txt.encode("utf-8")),
        "tsv_sha256": sha256_bytes(tsv_txt.encode("utf-8")),
        "n_unalignable_all_xuo_entities": len(unalignable_all_xuo_entities),
        "unalignable_all_xuo_entities": unalignable_all_xuo_entities,
        "n_partial_non20_local_self_hit_uids": len(partial_audit),
        "partial_non20_local_self_hit_audit": partial_audit,
    }


def build_unified_protein_homology_graph(
    entries_by_pdb: Dict[str, Dict[str, Any]],
    exposed_canonical_ids: Set[str],
    frozen_aliases_by_canonical: Dict[str, List[str]],
    *,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    mmseqs_sha: str = PINNED_MMSEQS_SHA256,
) -> Dict[str, Any]:
    """
    Unified full-frame protein homology graph + BIDIRECTIONAL TRANSITIVE `obs_spr` alias closure (`§311.3 #2`):
      * Unions ALL 4 protein homology edge sources (`RCSB 30% U MMseqs2 U Pfam U UniProt`) AND
        unions ALL verified bidirectional `obs_spr` / frozen alias pairs so multi-hop alias chains
        (`7H00 -- 8OLD -- 9C01`) and one-sided `OBSLTE` (`7H00 -> 9C01`) BOTH propagate exposure
        AND prevent aliases from forming separate families!
    """
    all_pids = sorted(entries_by_pdb.keys())

    # Collect bidirectional alias graph FIRST so historical-80 AND transitive alias owners receive strict full-length MMseqs2 self-hit enforcement (§327.4 Blocker 1)!
    alias_nodes: Set[str] = set(all_pids) | set(exposed_canonical_ids)
    alias_edges_prov: List[Dict[str, str]] = []
    for cid, alist in sorted(frozen_aliases_by_canonical.items()):
        alias_nodes.add(cid)
        for al in alist:
            alias_nodes.add(al)
            alias_edges_prov.append({"u": cid, "v": al, "source": "frozen_historical_ledger"})
    directed_sprsde: Set[Tuple[str, str]] = set()
    for pid in all_pids:
        for edge in entries_by_pdb[pid].get("obs_spr_edges") or []:
            u, v = edge["pdb_id"], edge["replace_pdb_id"]
            if edge["type"] == "SPRSDE":
                directed_sprsde.add((u, v))
            alias_nodes.add(u); alias_nodes.add(v)
            alias_edges_prov.append({"u": u, "v": v, "source": f"live_obs_spr:{edge['type']}:{edge['source_entry']}"})
    for u, v in sorted(directed_sprsde):
        if (v, u) in directed_sprsde:
            raise Gate1Card7Error(f"ERR_OBS_SPR_CONTRADICTORY_RECIPROCAL_SPRSDE:{u}<->{v}")

    a_par = {x: x for x in alias_nodes}

    def a_find(x: str) -> str:
        while a_par[x] != x:
            a_par[x] = a_par[a_par[x]]
            x = a_par[x]
        return x

    def a_union(x: str, y: str) -> None:
        rx, ry = a_find(x), a_find(y)
        if rx != ry:
            if rx < ry:
                a_par[ry] = rx
            else:
                a_par[rx] = ry

    for ae in alias_edges_prov:
        a_union(ae["u"], ae["v"])

    # Compute exact transitive exposed ID closure across alias components!
    exposed_alias_roots = {a_find(x) for x in exposed_canonical_ids}
    exposed_transitive_ids = {x for x in alias_nodes if a_find(x) in exposed_alias_roots}

    prot_seqs_by_ek: Dict[str, str] = {}
    for pid in all_pids:
        for eid, seq in entries_by_pdb[pid]["prot_seqs_by_eid"].items():
            prot_seqs_by_ek[f"{pid}|{eid}"] = seq

    mm_res = run_mmseqs2_prot_edges(
        prot_seqs_by_ek,
        strict_full_self_hit_pdbs=(set(exposed_canonical_ids) | set(exposed_transitive_ids)),
        mmseqs_bin=mmseqs_bin,
        expected_sha=mmseqs_sha,
    )

    # Unified family DSU over graph nodes (protein edges U alias equivalence!)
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

    for ek1, ek2 in mm_res["edges_ek"]:
        p1, p2 = ek1.split("|", 1)[0], ek2.split("|", 1)[0]
        union(p1, p2, "mmseqs2_30_cov50")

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

    # Union any graph nodes belonging to the SAME transitive alias component (prevents alias double-counting!)
    by_alias_root: Dict[str, List[str]] = defaultdict(list)
    for pid in all_pids:
        by_alias_root[a_find(pid)].append(pid)
    for grp in by_alias_root.values():
        if len(grp) >= 2:
            for px in grp[1:]:
                union(grp[0], px, "obs_spr_alias_closure")

    comps_raw: Dict[str, List[str]] = defaultdict(list)
    for pid in all_pids:
        comps_raw[find(pid)].append(pid)

    comp_list = sorted((sorted(members) for members in comps_raw.values()), key=lambda m: (-len(m), m[0]))
    pdb_to_comp_id: Dict[str, str] = {}
    comp_meta: Dict[str, Dict[str, Any]] = {}
    for idx, members in enumerate(comp_list, 1):
        cid = f"UFAM_{idx:04d}"
        exp_hits = sorted(m for m in members if m in exposed_transitive_ids)
        distinct_alias_groups = sorted({a_find(m) for m in members})
        comp_meta[cid] = {
            "component_id": cid,
            "size": len(members),
            "alias_collapsed_size": len(distinct_alias_groups),
            "members": members,
            "exposed80_hits": exp_hits,
            "is_exposed80_component": bool(len(exp_hits) > 0),
        }
        for m in members:
            pdb_to_comp_id[m] = cid

    # Quarantine check MUST use alias-collapsed entity count + genuine protein annotation (§315.3 #2):
    # pure obs_spr alias edges between unannotated IDs NEVER lift QUARANTINED_UNANNOTATED_PROTEIN!
    ext_ann_by_alias_root: Dict[str, bool] = defaultdict(bool)
    for pid in all_pids:
        if entries_by_pdb[pid]["prot_annotated_externally"]:
            ext_ann_by_alias_root[a_find(pid)] = True

    quarantined_unannotated: List[str] = []
    for pid in all_pids:
        rec = entries_by_pdb[pid]
        cid = pdb_to_comp_id[pid]
        if (not rec["has_valid_prot_seq"]) or (
            (not ext_ann_by_alias_root[a_find(pid)]) and comp_meta[cid]["alias_collapsed_size"] == 1
        ):
            quarantined_unannotated.append(pid)

    return {
        "n_graph_nodes": len(all_pids),
        "n_components": len(comp_list),
        "n_exposed80_components": sum(1 for c in comp_meta.values() if c["is_exposed80_component"]),
        "polypeptide_d_graph_role_disclosure": POLYPEPTIDE_D_GRAPH_ROLE_DISCLOSURE,
        "mmseqs2_audit": {k: v for k, v in mm_res.items() if k != "edges_ek"},
        "n_inter_pdb_edges": len(edge_reasons),
        "alias_closure_provenance": alias_edges_prov,
        "exposed_transitive_ids_in_graph": sorted(p for p in all_pids if p in exposed_transitive_ids),
        "entity_to_prot_seq_sha256_by_pdb": {p: entries_by_pdb[p]["entity_to_prot_seq_sha256"] for p in all_pids},
        "pdb_to_comp_id": pdb_to_comp_id,
        "components": comp_meta,
        "quarantined_unannotated_protein_pdbs": sorted(quarantined_unannotated),
    }


def _rna_global_align_ident_frac(s1: str, s2: str) -> Tuple[int, int]:
    n, m = len(s1), len(s2)
    if min(n, m) * CARD7_RNA_MIN_LEN_RATIO_DEN < max(n, m) * CARD7_RNA_MIN_LEN_RATIO_NUM:
        return 0, max(n, m)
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


def parse_cmscan_rfam_strict(
    tbl_text: str,
    stdout_text: str,
    expected_query_lens: Dict[str, int],
    *,
    cmscan_exit_code: int,
    max_evalue: float = CARD7_RFAM_MAX_EVALUE,
) -> Dict[str, Dict[str, Any]]:
    if cmscan_exit_code != 0:
        raise Gate1Card7Error(f"ERR_CMSCAN_NONZERO_RC:{cmscan_exit_code}")
    stdout_ne = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
    if [i for i, ln in enumerate(stdout_ne) if ln == "[ok]"] != [len(stdout_ne) - 1]:
        raise Gate1Card7Error("ERR_CMSCAN_STDOUT_MISSING_TERMINAL_OK")
    exec_q: Dict[str, int] = {}
    for ln in stdout_ne:
        m = _RE_CMSCAN_QUERY.match(ln)
        if m:
            qid, ql = m.group(1), int(m.group(2))
            if qid in exec_q:
                raise Gate1Card7Error(f"ERR_CMSCAN_DUP_QUERY:{qid}")
            exec_q[qid] = ql
    if exec_q != expected_query_lens:
        raise Gate1Card7Error(f"ERR_CMSCAN_QUERY_COVERAGE_MISMATCH:{exec_q}!={expected_query_lens}")

    tbl_ne = [ln.strip() for ln in tbl_text.splitlines() if ln.strip()]
    if [i for i, ln in enumerate(tbl_ne) if ln == "# [ok]"] != [len(tbl_ne) - 1]:
        raise Gate1Card7Error("ERR_CMSCAN_TBLOUT_MISSING_TERMINAL_OK")

    hits_by_q: Dict[str, Dict[str, float]] = {q: {} for q in expected_query_lens}
    for s in tbl_ne[:-1]:
        if s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) < 18:
            raise Gate1Card7Error("ERR_CMSCAN_TBLOUT_MALFORMED_ROW")
        acc, qname, inc = toks[1], toks[2], toks[16]
        if not _RE_RFAM_ACC.fullmatch(acc) or inc not in ("!", "?"):
            raise Gate1Card7Error(f"ERR_CMSCAN_BAD_ROW_TOKENS:{acc}/{inc}")
        sc_f, ev_f = float(toks[14]), float(toks[15])
        if (not math.isfinite(sc_f)) or (not math.isfinite(ev_f)) or ev_f < 0.0:
            raise Gate1Card7Error("ERR_CMSCAN_NONFINITE_SCORE_OR_EVALUE")
        if qname not in expected_query_lens:
            raise Gate1Card7Error(f"ERR_CMSCAN_UNEXPECTED_QUERY_ID:{qname}")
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
        }
        for q in expected_query_lens
    }


def annotate_separate_rna_homology(
    track1_rnas_by_pdb: Dict[str, str],
    exposed80_rnas_by_pdb: Dict[str, List[str]],
    *,
    run_cmscan: bool = False,
    cmscan_bin: Path = PINNED_CMSCAN_BIN,
    cmscan_sha: str = PINNED_CMSCAN_SHA256,
    rfam_ledger_path: Path = PINNED_RFAM_LEDGER,
    rfam_ledger_sha: str = PINNED_RFAM_LEDGER_SHA256,
) -> Dict[str, Any]:
    rfam_hits_by_uid: Dict[str, Dict[str, Any]] = {}
    uid_by_label: Dict[str, str] = {}
    cmscan_audit: Dict[str, Any] = {"status": "SKIPPED_MOCK_OR_EMPTY"}

    if run_cmscan and track1_rnas_by_pdb:
        if sha256_file(cmscan_bin) != cmscan_sha.lower():
            raise Gate1Card7Error("ERR_CMSCAN_SHA_MISMATCH")
        if sha256_file(rfam_ledger_path) != rfam_ledger_sha.lower():
            raise Gate1Card7Error("ERR_RFAM_LEDGER_SHA_MISMATCH")
        rfam_led = json.loads(rfam_ledger_path.read_text(encoding="utf-8"))
        rfam_dir = Path(rfam_led["frozen_dir"])
        led_files = rfam_led["files"]
        verified_cm_shas: Dict[str, str] = {}
        for req_f in REQUIRED_RFAM_CM_FILES:
            fp = rfam_dir / req_f
            if not fp.is_file():
                raise Gate1Card7Error(f"ERR_MISSING_RFAM_FILE_{req_f}")
            exp_sz = int(led_files[req_f]["bytes"])
            exp_sh = str(led_files[req_f]["sha256"]).lower()
            if fp.stat().st_size != exp_sz or sha256_file(fp) != exp_sh:
                raise Gate1Card7Error(f"ERR_RFAM_FILE_INTEGRITY_MISMATCH_{req_f}")
            verified_cm_shas[req_f] = exp_sh

        unique_seq: Dict[str, str] = {}
        unique_len: Dict[str, int] = {}
        for p, s in sorted(track1_rnas_by_pdb.items()):
            uid = "RSEQ_" + hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
            unique_seq[uid] = s; unique_len[uid] = len(s); uid_by_label[f"T1_{p}"] = uid
        for ep, slist in sorted(exposed80_rnas_by_pdb.items()):
            for idx, s in enumerate(slist):
                if len(s) >= 10:
                    uid = "RSEQ_" + hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
                    unique_seq[uid] = s; unique_len[uid] = len(s); uid_by_label[f"EXP_{ep}_{idx}"] = uid

        with tempfile.TemporaryDirectory(prefix="c7_g1v3_cmscan_") as td_s:
            td = Path(td_s)
            fa = td / "unique_rnas.fa"
            fa_txt = "".join(f">{u}\n{unique_seq[u]}\n" for u in sorted(unique_seq.keys()))
            fa.write_text(fa_txt, encoding="utf-8")
            tbl = td / "cmscan.tblout"
            cmd = [
                str(cmscan_bin), "--rfam", "--nohmmonly", "--cpu", "1",
                "-E", "1e-5", "--incE", "1e-5", "--tblout", str(tbl),
                str(rfam_dir / "Rfam.cm"), str(fa),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            tbl_txt = tbl.read_text(encoding="utf-8") if tbl.is_file() else ""
            rfam_hits_by_uid = parse_cmscan_rfam_strict(
                tbl_txt, proc.stdout, unique_len, cmscan_exit_code=proc.returncode,
            )
            tbl_data_rows = "\n".join(ln for ln in tbl_txt.splitlines() if ln.strip() and not ln.startswith("#"))
            cmscan_audit = {
                "status": "COMPLETED_PINNED_RFAM_14_9",
                "frozen_dir": str(rfam_dir),
                "verified_cm_files_sha256": verified_cm_shas,
                "n_unique_rnas_queried": len(unique_seq),
                "n_hit_nonempty": sum(1 for v in rfam_hits_by_uid.values() if v["status"] == "RFAM_HIT_NONEMPTY"),
                "n_confirmed_zero_hits": sum(1 for v in rfam_hits_by_uid.values() if v["status"] == "RFAM_CONFIRMED_ZERO_HITS"),
                "query_fa_sha256": sha256_bytes(fa_txt.encode("utf-8")),
                "tblout_data_rows_sha256": sha256_bytes(tbl_data_rows.encode("utf-8")),
                "tblout_raw_sha256": sha256_bytes(tbl_txt.encode("utf-8")),
            }

    exp_rfams: Dict[str, Set[str]] = defaultdict(set)
    for lbl, uid in uid_by_label.items():
        if lbl.startswith("EXP_") and uid in rfam_hits_by_uid:
            ep = lbl.split("_")[1]
            exp_rfams[ep].update(rfam_hits_by_uid[uid]["rfam_accessions"])

    annotations: Dict[str, Dict[str, Any]] = {}
    t1_pids = sorted(track1_rnas_by_pdb.keys())
    for p1 in t1_pids:
        s1 = track1_rnas_by_pdb[p1]
        u1 = uid_by_label.get(f"T1_{p1}")
        r1_rfams = list(rfam_hits_by_uid[u1]["rfam_accessions"]) if (u1 and u1 in rfam_hits_by_uid) else []
        t1_seq_peers: List[str] = []
        t1_rfam_peers: List[str] = []
        for p2 in t1_pids:
            if p2 == p1:
                continue
            m_cnt, max_l = _rna_global_align_ident_frac(s1, track1_rnas_by_pdb[p2])
            if max_l > 0 and (m_cnt * CARD7_RNA_MIN_IDENT_DEN >= max_l * CARD7_RNA_MIN_IDENT_NUM):
                t1_seq_peers.append(p2)
            u2 = uid_by_label.get(f"T1_{p2}")
            r2_rfams = set(rfam_hits_by_uid[u2]["rfam_accessions"]) if (u2 and u2 in rfam_hits_by_uid) else set()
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
            "rfam_query_status": rfam_hits_by_uid[u1]["status"] if (u1 and u1 in rfam_hits_by_uid) else "NOT_QUERIED",
            "track1_rna_seq70_peers": sorted(set(t1_seq_peers)),
            "track1_rna_rfam_peers": sorted(set(t1_rfam_peers)),
            "exposed80_rna_seq70_hits": sorted(set(exp_seq_hits)),
            "exposed80_rna_rfam_hits": sorted(set(exp_rfam_hits)),
            "note": "SEPARATE_RNA_ANNOTATION_ONLY_NOT_MERGED_INTO_PROTEIN_GRAPH",
        }
    return {"cmscan_audit": cmscan_audit, "by_pdb_id": annotations}


def _extract_mw_kda(obj: Any) -> Tuple[Optional[float], Optional[str]]:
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


def _parse_spacing_angstrom(axis_obj: Any) -> Tuple[Optional[Fraction], Optional[str]]:
    """Explicit unit-aware EMDB spacing parser (`Å -> *1`, `nm -> *10`; missing/unknown unit REJECTED!)."""
    if not isinstance(axis_obj, dict):
        return None, "MISSING_UNIT_OBJ"
    val = parse_exact_positive_fraction(axis_obj.get("valueOf_"))
    if val is None:
        return None, "BAD_VALUE"
    unit = str(axis_obj.get("units") or "").strip().lower()
    if unit in _ALLOWED_ANGSTROM_UNITS:
        return val, None
    if unit in _ALLOWED_NM_UNITS:
        return val * Fraction(10, 1), None
    return None, f"BAD_SPACING_UNIT:{unit or 'MISSING'}"


def _extract_positive_int_copy(val: Any) -> Optional[int]:
    if isinstance(val, dict):
        val = val.get("valueOf_")
    if val is None or isinstance(val, bool) or not isinstance(val, int) or val < 1:
        return None
    return int(val)


_EMDB_PROT_VOCAB = frozenset({
    "protein", "proteins", "peptide", "peptides", "protein_or_peptide",
    "polypeptide", "polypeptide(l)", "polypeptide_l", "l_polypeptide",
    "protein_subunit",
})
_EMDB_RNA_VOCAB = frozenset({
    "rna", "polyribonucleotide", "ribonucleic_acid",
    "mrna", "trna", "rrna", "ncrna", "snrna", "snorna", "sirna", "mirna", "sgrna", "grna", "lncrna",
})
_EMDB_DNA_VOCAB = frozenset({
    "dna", "polydeoxyribonucleotide", "deoxyribonucleic_acid", "dsdna", "ssdna",
})
_EMDB_OTHER_VOCAB = frozenset({
    "polypeptide(d)", "polypeptide_d", "d_polypeptide",
    "dna_rna_hybrid", "dna_rna", "rna_dna_hybrid", "peptide_nucleic_acid", "pna",
    "ligand", "small_molecule", "carbohydrate", "polysaccharide", "oligosaccharide",
    "lipid", "complex", "supramolecule", "ribosome", "virus", "other", "chimera",
})


def _extract_structured_type_token(val: Any) -> Optional[str]:
    """
    Unified parser for BOTH outer macromolecule type fields AND nested `sequence.*` type fields
    (`§319.3 #1`): unwraps `{"valueOf_": str}` or plain `str`, rejecting malformed/non-string/empty!
    """
    if isinstance(val, dict):
        if "valueOf_" not in val:
            return None
        val = val["valueOf_"]
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    return re.sub(r"[\s\-/]+", "_", s.lower()).strip("_")


def _classify_emdb_macromol_kind(item: Dict[str, Any], container_key: str) -> Tuple[Optional[str], List[str]]:
    """
    Classifies an EMDB macromolecule strictly via unified outer + nested type parsing and closed
    normalized vocabulary (`§315.3 #3` & `§319.3 #1–#2`):
      - Rejects ANY present-but-unparseable outer or nested `sequence` type value;
      - Rejects explicit D-polypeptide (`polypeptide(D)` / `polypeptide_d` / `d_polypeptide`) and
        L/D conflicts BEFORE collapsing to `PROT`;
      - Returns `(kind, observed_tokens)` for persistent audit inside passing QC records (`§319.3 #3`).
    """
    candidates: List[str] = []
    ck = re.sub(r"[\s\-/]+", "_", container_key.strip().lower()).strip("_")
    if ck not in ("macromolecule", "macromolecules", "items"):
        candidates.append(ck)

    for field in ("instance_type", "macromolecule_type", "molecule_type", "entity_type", "type", "sequence_type"):
        if field in item:
            tok = _extract_structured_type_token(item[field])
            if tok is None:
                return None, []
            candidates.append(tok)

    if "sequence" in item and item["sequence"] is not None:
        seq_blk = item["sequence"]
        if not isinstance(seq_blk, dict):
            return None, []
        for sf in ("type", "polymer_type", "molecule_type"):
            if sf in seq_blk:
                tok = _extract_structured_type_token(seq_blk[sf])
                if tok is None:
                    return None, []
                candidates.append(tok)

    if not candidates:
        return None, []
    kinds: Set[str] = set()
    for norm in candidates:
        if norm in _EMDB_PROT_VOCAB:
            kinds.add("PROT")
        elif norm in _EMDB_RNA_VOCAB:
            kinds.add("RNA")
        elif norm in _EMDB_DNA_VOCAB:
            kinds.add("DNA")
        elif norm in _EMDB_OTHER_VOCAB:
            kinds.add("OTHER")
        else:
            return None, candidates
    if len(kinds) != 1:
        return "OTHER", candidates
    return next(iter(kinds)), candidates


def verify_emdb_sample_1p1r_stoichiometry(sample: Dict[str, Any]) -> Tuple[bool, str, List[Dict[str, Any]]]:
    """
    Strictly verifies EMDB imaged-sample macromolecule & supramolecule composition confirms `1P + 1R`
    (`§311.3 #4`, `§315.3 #3`, `§319.3 #1–#3`) and returns full per-item type audit evidence!
    """
    supras = (sample.get("supramolecule_list") or {}).get("supramolecule")
    if supras is not None:
        if not isinstance(supras, list):
            return False, "EMDB_QC_MALFORMED_SUPRAMOLECULE_LIST", []
        for sup in supras:
            if not isinstance(sup, dict):
                return False, "EMDB_QC_MALFORMED_SUPRAMOLECULE_ITEM", []
            if "number_of_copies" in sup:
                nc = _extract_positive_int_copy(sup["number_of_copies"])
                if nc != 1:
                    return False, f"EMDB_QC_SAMPLE_SUPRAMOL_COPY_CONFLICT:{sup['number_of_copies']!r}", []

    ml = sample.get("macromolecule_list")
    if not isinstance(ml, dict) or len(ml) == 0:
        return False, "EMDB_QC_UNCERTAIN_MISSING_MACROMOLECULE_LIST", []

    prot_copies = 0
    rna_copies = 0
    other_copies = 0
    n_items = 0
    type_audit: List[Dict[str, Any]] = []
    for key, val in sorted(ml.items()):
        if not isinstance(val, list):
            return False, f"EMDB_QC_MALFORMED_MACROMOL_KEY:{key}", []
        for item in val:
            if not isinstance(item, dict):
                return False, f"EMDB_QC_MALFORMED_MACROMOL_ITEM:{key}", []
            n_items += 1
            nc = _extract_positive_int_copy(item.get("number_of_copies"))
            if nc is None:
                return False, f"EMDB_QC_UNCERTAIN_MACROMOL_COPY:{item.get('number_of_copies')!r}", []
            kind, obs_toks = _classify_emdb_macromol_kind(item, key)
            type_audit.append({
                "container_key": key,
                "number_of_copies": nc,
                "resolved_kind": kind or "UNCERTAIN",
                "observed_type_tokens": obs_toks,
            })
            if kind == "PROT":
                prot_copies += nc
            elif kind == "RNA":
                rna_copies += nc
            elif kind in ("DNA", "OTHER"):
                other_copies += nc
            else:
                return False, f"EMDB_QC_UNCERTAIN_MACROMOL_TYPE:{key}", type_audit

    if n_items == 0:
        return False, "EMDB_QC_UNCERTAIN_EMPTY_MACROMOLECULE_LIST", []
    if other_copies > 0 or prot_copies != 1 or rna_copies != 1:
        return False, f"EMDB_QC_SAMPLE_STOICH_NOT_1P1R:{prot_copies}P_{rna_copies}R_{other_copies}OTHER", type_audit
    return True, "OK_1P1R", type_audit


def evaluate_emdb_entry_qc(
    emdb_id: str,
    ed: Dict[str, Any],
    *,
    expected_pdb_id: str,
    expected_ba1_mw_kda: float,
) -> Dict[str, Any]:
    """Airtight Pre-Lock v1.3 §2.4 EMDB QC closing 100% of Codex #1 `§311.3 #4` findings!"""
    if not isinstance(ed, dict):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MALFORMED_JSON"}
    emdb_num = parse_emdb_numeric_id(emdb_id)
    if emdb_num is None:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_INVALID_EMDB_ID"}

    resp_id = str(ed.get("emdb_id") or "").strip().upper()
    if resp_id != emdb_id.upper():
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_RESPONSE_ID_MISMATCH:{resp_id}"}

    # Official primary map file ownership binding (`emd_{num}.map.gz`)!
    map_blk = ed.get("map") or {}
    prim_map_file = str(map_blk.get("file") or "").strip()
    if prim_map_file.lower() != f"emd_{emdb_num}.map.gz":
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_PRIMARY_MAP_FILE_MISMATCH:{prim_map_file}"}

    # Official half-map pair strictly `emd_{num}_half_map_[12].map.gz` (Pre-Lock v1.3 §2.4!)
    hlist = ((ed.get("interpretation") or {}).get("half_map_list") or {}).get("half_map") or []
    if not isinstance(hlist, list) or len(hlist) != 2:
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_HALF_MAP_COUNT_NE_2:{len(hlist) if isinstance(hlist, list) else 'bad'}"}
    pat_hm = re.compile(rf"^emd_{emdb_num}_half_map_([12])\.map\.gz$", re.IGNORECASE)
    h_files: List[str] = []
    h_indices: Set[str] = set()
    h_details: List[str] = []
    for h in hlist:
        if not isinstance(h, dict):
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_HALF_MAP_MALFORMED_ITEM"}
        fn = str(h.get("file") or "").strip()
        m = pat_hm.fullmatch(fn)
        if not m:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_HALF_MAP_NOT_OFFICIAL_MAP_GZ_PAIR:{fn}"}
        h_files.append(fn)
        h_indices.add(m.group(1))
        h_details.append(str(h.get("annotation_details") or ""))
    if h_indices != {"1", "2"}:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_HALF_MAP_PAIR_NOT_1_AND_2"}

    # Inspect ALL structure_determination / image_processing / final_reconstruction entries!
    sd_list = (ed.get("structure_determination_list") or {}).get("structure_determination") or []
    if not isinstance(sd_list, list) or len(sd_list) == 0:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_NO_STRUCT_DET"}

    res_fracs: List[Fraction] = []
    res_methods: List[str] = []
    all_fr_details: List[str] = []
    for sd in sd_list:
        if not isinstance(sd, dict):
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MALFORMED_STRUCT_DET"}
        method = str(sd.get("method") or "").strip()
        if method.lower() != "singleparticle":
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_NON_SINGLE_PARTICLE:{method}"}
        ip_list = sd.get("image_processing") or []
        if not isinstance(ip_list, list) or len(ip_list) == 0:
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_NO_IMAGE_PROC"}
        for ip in ip_list:
            fr = (ip or {}).get("final_reconstruction") or {}
            res_obj = fr.get("resolution")
            if not isinstance(res_obj, dict):
                return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_RESOLUTION_MISSING_UNIT_OBJ"}
            res_unit = str(res_obj.get("units") or "").strip().lower()
            if res_unit not in _ALLOWED_ANGSTROM_UNITS:
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_BAD_RESOLUTION_UNIT:{res_unit}"}
            res_frac = parse_exact_positive_fraction(res_obj)
            res_method = str(fr.get("resolution_method") or "").strip()
            if res_frac is None or not _RE_STRICT_FSC0143_METHOD.fullmatch(res_method):
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_UNCERTAIN_OR_NON_FSC0143_METHOD:{res_method}"}
            if res_frac > CARD7_MAX_FSC0143_RES_A:
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_RESOLUTION_GT_4_5A:{float(res_frac):.3f}"}
            sym = fr.get("applied_symmetry") or {}
            pg = str(sym.get("point_group") or "").strip().upper()
            if pg != "C1" or sym.get("helical_parameters") is not None:
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_NON_C1_OR_HELICAL_SYMMETRY:{pg or 'MISSING'}"}
            res_fracs.append(res_frac)
            res_methods.append(res_method)
            all_fr_details.append(str(fr.get("details") or ""))

    if len(set(res_fracs)) > 1:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_CONFLICTING_MULTI_RECONSTRUCTION_RESOLUTIONS"}
    res_frac_final = res_fracs[0]

    # Focused / subtracted / composite map check across title, map details, ALL half-map & rec details!
    title_txt = str((ed.get("admin") or {}).get("title") or "")
    map_det = str(map_blk.get("annotation_details") or "")
    for txt in [title_txt, map_det, *h_details, *all_fr_details]:
        if FOCUSED_MAP_RE.search(txt):
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_FOCUSED_SUBTRACTED_OR_COMPOSITE_MAP"}

    # Explicit unit-aware map spacing (`Å` vs `nm`) & physical box volume check!
    sp = map_blk.get("spacing") or {}
    sp_fracs: List[Fraction] = []
    for ax in ("x", "y", "z"):
        f_ax, err_ax = _parse_spacing_angstrom(sp.get(ax))
        if err_ax is not None or f_ax is None:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_SPACING_{ax.upper()}_{err_ax}"}
        if f_ax > CARD7_MAX_EVAL_VOXEL_A:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_MAP_VOXEL_GT_3A:{ax}={float(f_ax):.3f}A"}
        sp_fracs.append(f_ax)

    dims = map_blk.get("dimensions") or {}
    try:
        dim_vals = [strict_nonneg_int(dims.get(ax), f"dim_{ax}") for ax in ("col", "row", "sec")]
        if any(v < 16 for v in dim_vals):
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MAP_DIM_TOO_SMALL"}
    except Gate1Card7Error:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_MAP_DIMENSIONS"}
    box_edges_A = [dim_vals[i] * float(sp_fracs[i]) for i in range(3)]
    box_vol_A3 = box_edges_A[0] * box_edges_A[1] * box_edges_A[2]
    est_mol_vol_A3 = expected_ba1_mw_kda * 1210.0
    if min(box_edges_A) < CARD7_MIN_BOX_EDGE_A or box_vol_A3 < (4.0 * est_mol_vol_A3):
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_BOX_VOLUME_TOO_SMALL:edges={[round(x,1) for x in box_edges_A]}"}

    xref_pdbs = [
        str((x or {}).get("pdb_id") or "").upper()
        for x in (((ed.get("crossreferences") or {}).get("pdb_list") or {}).get("pdb_reference") or [])
    ]
    if expected_pdb_id.upper() not in xref_pdbs:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_PDB_CROSSREF_MISMATCH"}

    sample = ed.get("sample") or {}
    stoich_ok, stoich_reason, sample_type_audit = verify_emdb_sample_1p1r_stoichiometry(sample)
    if not stoich_ok:
        return {"ok": False, "emdb_id": emdb_id, "reason": stoich_reason, "verified_sample_macromol_types": sample_type_audit}

    mw_blk = sample.get("molecular_weight")
    if not isinstance(mw_blk, dict):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_MISSING_SAMPLE_MW"}
    has_th = "theoretical" in mw_blk
    has_ex = "experimental" in mw_blk
    if not has_th and not has_ex:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_MISSING_SAMPLE_MW"}
    mw_th: Optional[float] = None
    mw_ex: Optional[float] = None
    if has_th:
        mw_th, u_th = _extract_mw_kda(mw_blk["theoretical"])
        if mw_th is None:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_INVALID_EXPLICIT_THEORETICAL_MW:{u_th or mw_blk['theoretical']!r}"}
    if has_ex:
        mw_ex, u_ex = _extract_mw_kda(mw_blk["experimental"])
        if mw_ex is None:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_INVALID_EXPLICIT_EXPERIMENTAL_MW:{u_ex or mw_blk['experimental']!r}"}
    if mw_th is not None and mw_ex is not None:
        if (mw_ex / mw_th) < float(CARD7_MW_RATIO_MIN) or (mw_ex / mw_th) > float(CARD7_MW_RATIO_MAX):
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_THEORETICAL_VS_EXPERIMENTAL_MW_CONFLICT:{mw_th:.2f}_vs_{mw_ex:.2f}"}
    for lbl_mw, mw_v in [("theoretical", mw_th), ("experimental", mw_ex)]:
        if mw_v is not None:
            r_mw = mw_v / expected_ba1_mw_kda
            if r_mw < float(CARD7_MW_RATIO_MIN) or r_mw > float(CARD7_MW_RATIO_MAX):
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_SAMPLE_{lbl_mw.upper()}_MW_INCONSISTENT:ratio={r_mw:.3f}"}

    emdb_mw_primary = mw_th if mw_th is not None else float(mw_ex)  # type: ignore[arg-type]
    return {
        "ok": True,
        "emdb_id": emdb_id.upper(),
        "emdb_num": emdb_num,
        "primary_map_file": prim_map_file,
        "resolution_fsc0143_exact": str(res_frac_final),
        "resolution_fsc0143_A": round(float(res_frac_final), 4),
        "resolution_method": res_methods[0],
        "half_map_files": sorted(h_files),
        "point_group": "C1",
        "emdb_sample_mw_kda": round(emdb_mw_primary, 4),
        "mw_ratio_emdb_over_ba1": round(emdb_mw_primary / expected_ba1_mw_kda, 4),
        "spacing_xyz_A": [round(float(x), 4) for x in sp_fracs],
        "dimensions_crs": dim_vals,
        "box_edges_A": [round(x, 2) for x in box_edges_A],
        "verified_sample_macromol_types": sample_type_audit,
    }


def run_gate1_pipeline(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    *,
    historical_ledger: Dict[str, Any],
    ncbi_parents: Dict[int, int],
    localrel_mod: Any,
    sample_dict_to_features_cls: Any,
    snapshot_date: Optional[date] = None,
    rows_per_page: int = 500,
    run_cmscan: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    snap_d = snapshot_date if snapshot_date is not None else datetime.now(timezone.utc).date()
    window_ids, search_meta = fetch_exhaustive_rcsb_rnp_ids(transport, snapshot_date=snap_d, rows_per_page=rows_per_page)
    exp_canon_80 = sorted(historical_ledger["canonical_80"])
    exp_aliases_by_canon: Dict[str, List[str]] = historical_ledger.get("aliases_by_canonical") or {}

    all_fetch_ids = sorted(set(window_ids) | set(exp_canon_80))
    gql_by_pdb = fetch_reconciled_graphql_entries(transport, all_fetch_ids, batch_size=50, allow_missing_ids=set())

    parsed_by_pdb: Dict[str, Dict[str, Any]] = {}
    for pid in sorted(gql_by_pdb.keys()):
        parsed_by_pdb[pid] = parse_and_screen_entry_metadata(gql_by_pdb[pid], ncbi_parents, snapshot_date=snap_d)

    # STRICT PRE-GRAPH CHECK A (§311.3 #3): Every window node MUST have valid date inside [2021-10-01, snap_d]!
    bad_win_dates: List[str] = []
    for wid in window_ids:
        rd = parsed_by_pdb[wid]["release_date_obj"]
        if rd is None or rd < CARD7_WINDOW_START_DATE or rd > snap_d:
            bad_win_dates.append(f"{wid}:{parsed_by_pdb[wid]['release_date'] or 'INVALID'}")
    if bad_win_dates:
        raise Gate1Card7Error(f"ERR_WINDOW_ENTRY_DATE_OUT_OF_SNAPSHOT_BOUNDS: {bad_win_dates[:10]} (n={len(bad_win_dates)})")

    # STRICT PRE-GRAPH CHECK B (§311.3 #1): EVERY historical-80 AND window bridge node MUST have 100% complete per-entity protein data!
    prot_violations: List[str] = []
    hist_80_accounting: List[Dict[str, Any]] = []
    for pid in sorted(parsed_by_pdb.keys()):
        rec = parsed_by_pdb[pid]
        if not rec["graph_prot_complete"]:
            prot_violations.append(f"{pid}:{','.join(rec['graph_prot_issues'])}")
    _BLOSUM_POS_AA_CHK = CANONICAL_AA_20 | {"B", "Z"}
    for hid in exp_canon_80:
        rec_h = parsed_by_pdb[hid]
        if rec_h["n_ent_prot_d"] != 0 or len(rec_h["prot_seqs_by_eid"]) == 0:
            prot_violations.append(f"{hid}:HIST80_NON_L_OR_ZERO_L_PROT:l={len(rec_h['prot_seqs_by_eid'])},d={rec_h['n_ent_prot_d']}")
        for h_eid, h_seq in sorted(rec_h["prot_seqs_by_eid"].items()):
            if not any(ch in _BLOSUM_POS_AA_CHK for ch in h_seq):
                prot_violations.append(f"{hid}:HIST80_ALL_XUO_PROT_ENTITY_{h_eid}")
        hist_80_accounting.append({
            "canonical_pdb_id": hid,
            "known_aliases": exp_aliases_by_canon.get(hid, []),
            "live_obs_spr_edges": rec_h["obs_spr_edges"],
            "n_prot_entities_in_graph": len(rec_h["prot_seqs_by_eid"]),
            "n_prot_d_entities": rec_h["n_ent_prot_d"],
            "entity_to_prot_seq_sha256": rec_h["entity_to_prot_seq_sha256"],
            "graph_prot_complete": rec_h["graph_prot_complete"],
        })
    if prot_violations:
        # ZERO truncation so any unseen live schema issue is disclosed in full!
        raise Gate1Card7Error(f"ERR_GRAPH_PROTEIN_COMPLETENESS_VIOLATION (n={len(prot_violations)}): {prot_violations}")

    # BUILD UNIFIED FULL-FRAME PROTEIN HOMOLOGY GRAPH + BIDIRECTIONAL ALIAS CLOSURE BEFORE FILTERING!
    graph = build_unified_protein_homology_graph(parsed_by_pdb, set(exp_canon_80), exp_aliases_by_canon)
    quarantined_set = set(graph["quarantined_unannotated_protein_pdbs"])

    funnel = defaultdict(int)
    funnel["full_window_rcsb_cryoem_rnp_entries"] = len(window_ids)
    funnel["unified_graph_total_nodes_with_hist80"] = graph["n_graph_nodes"]
    funnel["unified_graph_total_components"] = graph["n_components"]
    funnel["unified_graph_exposed80_components"] = graph["n_exposed80_components"]

    track1_verified_entries: List[Dict[str, Any]] = []
    per_entry_dispositions: Dict[str, Dict[str, Any]] = {}
    per_entry_emdb_audit: Dict[str, Dict[str, Any]] = {}
    descriptive_non_track1_strata = defaultdict(int)
    emdb_cache: Dict[str, Dict[str, Any]] = {}

    for pid in window_ids:
        rec = parsed_by_pdb[pid]
        cid = graph["pdb_to_comp_id"][pid]
        comp = graph["components"][cid]

        if comp["is_exposed80_component"]:
            funnel["drop_unified_graph_exposed80_component"] += 1
            per_entry_dispositions[pid] = {"status": "EXCLUDED_UNIFIED_GRAPH_EXPOSED80_COMPONENT", "component_id": cid, "exposed80_hits": comp["exposed80_hits"]}
            continue
        if pid in quarantined_set:
            funnel["drop_quarantined_unannotated_protein"] += 1
            per_entry_dispositions[pid] = {"status": "QUARANTINED_UNANNOTATED_PROTEIN", "component_id": cid}
            continue

        st = rec["pre_emdb_status"]
        if not rec["post_2025_07_01"]:
            if st == "PASS_PRE_TOKENIZATION_AND_EMDB":
                descriptive_non_track1_strata["pre_2025_07_01_unexposed_1p1r_le1024_canonical_NEVER_POOLED"] += 1
            funnel["drop_pre_2025_07_01_window_bridge_only"] += 1
            per_entry_dispositions[pid] = {"status": "EXCLUDED_PRE_2025_07_01_BRIDGE_ONLY", "component_id": cid, "pre_emdb_status": st}
            continue

        funnel["post_2025_07_01_unexposed_annotated_entries"] += 1
        if st != "PASS_PRE_TOKENIZATION_AND_EMDB":
            funnel[f"drop_post2025_{st}"] += 1
            if st == "EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3":
                descriptive_non_track1_strata["post_2025_07_01_unexposed_1p1r_excluded_for_ba1_nonpoly_NEVER_DROPPED"] += 1
            per_entry_dispositions[pid] = {"status": st, "component_id": cid, "malformed_emdb_ids": rec["malformed_emdb_ids"]}
            continue

        tok_chk = verify_protenix_tokenization_and_localrel_v3(
            rec["ba1_prot_seq"], rec["ba1_rna_seq"],
            localrel_mod=localrel_mod, sample_dict_to_features_cls=sample_dict_to_features_cls,
        )
        if not tok_chk["ok"]:
            funnel[f"drop_post2025_{tok_chk['reason']}"] += 1
            per_entry_dispositions[pid] = {"status": tok_chk["reason"], "component_id": cid, "n_tokens": tok_chk["n_tokens"]}
            continue
        funnel["post_2025_07_01_pass_protenix_tok_and_localrel_v3"] += 1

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

        per_entry_emdb_audit[pid] = {
            "raw_emdb_ids": rec["raw_emdb_ids"],
            "linked_emdb_ids": rec["emdb_ids"],
            "passed": passing_emdbs,
            "failed": failed_emdbs,
        }
        if not passing_emdbs:
            funnel["drop_post2025_failed_all_linked_emdb_qc"] += 1
            per_entry_dispositions[pid] = {"status": "EXCLUDED_FAILED_ALL_LINKED_EMDB_QC", "component_id": cid}
            continue

        passing_emdbs.sort(key=lambda q: (Fraction(q["resolution_fsc0143_exact"]), int(q["emdb_num"])))
        best_emdb = passing_emdbs[0]
        funnel["post_2025_07_01_pass_all_track1_gates"] += 1
        per_entry_dispositions[pid] = {"status": "PASS_TRACK1_ELIGIBLE_CANDIDATE", "component_id": cid, "best_emdb_id": best_emdb["emdb_id"]}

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

    if g_families >= CARD7_MIN_CONFIRMATORY_G:
        confirmatory_status = "ELIGIBLE_G_GE_6"
        confirmatory_allowed = True
    elif g_families > 0:
        confirmatory_status = "CONFIRMATORY_SUSPENDED_G_LT_6_DESCRIPTIVE_ONLY"
        confirmatory_allowed = False
    else:
        confirmatory_status = "EMPTY_ESTIMAND"
        confirmatory_allowed = False

    t1_rnas = {r["pdb_id"]: parsed_by_pdb[r["pdb_id"]]["ba1_rna_seq"] for r in enrolled_reps}
    exp80_rnas = {
        pid: list(parsed_by_pdb[pid]["rna_seqs_by_eid"].values())
        for pid in exp_canon_80
        if pid in parsed_by_pdb
    }
    rna_ann = annotate_separate_rna_homology(t1_rnas, exp80_rnas, run_cmscan=run_cmscan)

    return {
        "schema": "phase6_card7_stage3_gate1_cohort_screen_v7",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot_date_utc": snap_d.isoformat(),
        "wall_s": round(time.perf_counter() - t0, 3),
        "rcsb_search_meta": search_meta,
        "historical_80_graph_accounting": {
            "n_canonical_historical_ids": len(exp_canon_80),
            "all_resolved_with_complete_per_entity_prot_graph_evidence": True,
            "per_id": hist_80_accounting,
        },
        "background_polypeptide_d_graph_role_policy": POLYPEPTIDE_D_GRAPH_ROLE_DISCLOSURE,
        "background_polypeptide_d_audit": [
            {
                "pdb_id": p,
                "release_date": parsed_by_pdb[p]["release_date"],
                "n_ent_prot_l": parsed_by_pdb[p]["n_ent_prot_l"],
                "n_ent_prot_d": parsed_by_pdb[p]["n_ent_prot_d"],
                "declared_ei_p": parsed_by_pdb[p]["declared_ei_p"],
                "prot_d_entities": parsed_by_pdb[p]["prot_d_entities_by_eid"],
                "disposition": per_entry_dispositions.get(p, {}).get("status"),
            }
            for p in sorted(parsed_by_pdb.keys())
            if parsed_by_pdb[p]["n_ent_prot_d"] > 0
        ],
        "unified_protein_graph_full_evidence": graph,
        "per_entry_dispositions": per_entry_dispositions,
        "per_entry_emdb_audit": per_entry_emdb_audit,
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
            "1_release_window": f"Track-1 strictly release_date >= {CARD7_TRACK1_MIN_DATE} and <= {snap_d.isoformat()}; full-frame homology bridges strictly reconciled inside [{CARD7_WINDOW_START_DATE.isoformat()}, {snap_d.isoformat()}]",
            "2_protenix_v2_cutoff_provenance": "Raw protenix-v2.pt (8f931f97) declared training cutoff 2025-06-30",
            "3_local_historical_80_exposure_ledger": "Exact 80-ID union (exposed56=56 U card5_12=12 U card6_12=12) + bidirectional transitive obs_spr alias closure; 100% per-entity protein completeness verified; designated historical ledger scope ONLY",
            "4_contemporary_msa_db_cutoff": "Contemporary ColabFold protein MSA DB cutoff is UNKNOWN -> Track-1 is strictly a conditional post-release cohort",
        },
    }


def _load_localrel_v3() -> Any:
    if sha256_file(PINNED_LOCALREL_V3_PY) != PINNED_LOCALREL_V3_SHA256:
        raise Gate1Card7Error("ERR_LOCALREL_V3_SHA_MISMATCH")
    spec = importlib.util.spec_from_file_location("localrel_v3_card7_g1v3", str(PINNED_LOCALREL_V3_PY))
    if spec is None or spec.loader is None:
        raise Gate1Card7Error("ERR_LOCALREL_V3_IMPORT")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["localrel_v3_card7_g1v3"] = mod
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
        snapshot_date=datetime.now(timezone.utc).date(),
        rows_per_page=500,
        run_cmscan=True,
    )
    out_p = out_dir / "card7_stage3_gate1_cohort_screen_v7_nobody.json"
    out_p.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"CARD7_STAGE3_GATE1_V7_LIVE_DONE G={rep['track1_summary']['G_families_enrolled']} status={rep['track1_summary']['confirmatory_status']} sha256={sha256_file(out_p)}")


if __name__ == "__main__":
    main()
