#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A V1.9`) Metadata-Only Real-Evidence Census Engine,
Unified Canonical Mapping & Alias-Conflict Guard, Itemized Framework/Auxiliary Conservation,
Strict Boolean Protein-Graph Gate, Rfam Status/Family Cross-Reconciliation, Exact `#7B` `R1–R4`,
Live-Verified Multi-Endpoint SASBDB Retrieval, & Hardened Clash Firewall (`card8_gate0a_census_v1_9.py`).

Closes 100% of Codex #1 (§393.4) and Codex #2 (§231 #3):
  1. **Single-Pass Canonical Key Normalization & Alias Collision Rejection (`#1 §393.4`, `#2 #3`)**:
     - `canonicalize_entry_keyed_map` normalizes keys via `.strip().upper()` ONCE and hard-rejects
       alias collisions (two distinct raw keys normalizing to the same canonical key, e.g. `"1abc"`
       and `"1ABC"`, raising `ERR_ALIAS_KEY_COLLISION`).
     - Applied uniformly inside `compute_exact_card7b_r1_to_r4_exposure`, `build_conflict_feature_groups_and_edges`,
       `derive_retrieval_completeness_strict`, AND `run_gate0a_census_core` so de-exposure, S/P conflict
       graph, and Rfam conflict graph ALWAYS consume the EXACT SAME canonicalized mappings!
  2. **Strict Boolean `protein_graph_complete` (NO Default `True`, NO `bool("false")`!) (`#2 #3`)**:
     - Defaults to `None` (conservatively treated as UNPROVEN `False` -> `EXPOSURE_UNKNOWN`), and
       hard-rejects any non-`bool` value (e.g. string `"false"`, `1`, `0`) with `ERR_PROTEIN_GRAPH_COMPLETE_NOT_BOOL`!
  3. **Full Rfam Status vs. Family List vs. Unscreened Short-RNA Cross-Reconciliation (`#1 §393.4`, `#2 #3`)**:
     - `RFAM_HIT` without non-empty family members -> contradiction -> `conflict_graph_complete = False` + worklist!
     - `RFAM_NO_HIT` with non-empty family members -> contradiction -> `conflict_graph_complete = False` + worklist!
     - Explicit `RFAM_HIT`/`RFAM_NO_HIT` conflicting with `unscreened_short_rna_entries` -> contradiction ->
       `conflict_graph_complete = False` + worklist (explicit status NEVER overrides listed unscreened short RNA!).
  4. **Strict Framework & Auxiliary Coverage Conservation (`#1 §393.4`, `#2 #3`)**:
     - Framework sources (`RCSB_SEARCH`, `RCSB_GRAPHQL`): `COMPLETE_ZERO` with `>0` input entries OR
       `COMPLETE_HITS` with `0` input entries -> framework contradiction -> `frame_complete = False`
       -> `STOP_COVERAGE_INCOMPLETE_FRAME` (NEVER `EMPTY` and NEVER `ELIGIBLE`!).
     - Optional `source_accounting` reconciles raw count, unique key count (`<= raw`), unique key set,
       and zero/non-zero status per source.
     - Per-entry completeness (`per_entry_modality_complete`) strictly rejects non-list `incomplete_sources`
       and catches contradictions where `localization_complete == True` (or `scattering_complete == True`)
       while `*_incomplete_sources` is non-empty (EVEN on zero-entry cohorts!) -> degrades auxiliary
       completeness to `False` -> `STOP_COVERAGE_INCOMPLETE_AUXILIARY` (NEVER `EMPTY` or `ELIGIBLE`!).
  5. **Pair-Level E2 Worklist & Conditional Observed-Count Disclosure (`#1 §393.5`, `#2 #2, #3`)**:
     - Emits worklist items for unverified E2 candidate `(loc_key, scat_key)` pairs, invalid/unsubstantiated
       E2 rulings, Rfam contradictions, and coverage reconciliation contradictions.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import socket
import ssl
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from card8_gate0a_registry_v1_9 import (
    ALLOWED_GRAPH_RULES,
    ALLOWED_METHODS,
    EXACT_FEASIBILITY_STEP_CAP,
    Gate0ARegistryError,
    build_cartesian_registry,
    canonical_json_bytes,
    route_gate0a_question,
    sha256_canonical,
    solve_four_denominators_for_question,
)

# ============================================================================

PRELOCK_V1_0_SHA256: str = "220ebe67feb9fc86a4a3ea7b2ce9b7f4846a3993162a5206e64b5d0bf2b11f3c"
STAGE2_REPORT_V1_0_SHA256: str = "9b953ce896e428815c91a4cfb93429565ee39d13605be469bd3910bf647b0f88"

WINDOW_START_DATE: str = "2025-07-01"
MAX_EXACT_BA1_TOKENS: int = 1024
PRIOR_METADATA_ENCOUNTERS: Tuple[str, ...] = ("9U47",)

EXPECTED_HTTP_PROXY: str = "http://127.0.0.1:7890"
ALLOWED_NO_PROXY_TOKENS = frozenset({"localhost", "127.0.0.1", "::1"})

RCSB_SEARCH_URL: str = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_GRAPHQL_URL: str = "https://data.rcsb.org/graphql"
SASBDB_RNA_CODES_URL: str = "https://www.sasbdb.org/rest-api/entry/codes/molecular_type/rna.json/"
SASBDB_SUMMARY_URL_PREFIX: str = "https://www.sasbdb.org/rest-api/entry/summary/"
BMRB_PDB_MAP_URL: str = "https://api.bmrb.io/v2/mappings/pdb/bmrb?match_type=exact"
EPMC_SEARCH_BASE_URL: str = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

SASBDB_CODE_RE = re.compile(r"^SASD[A-Z0-9]{2,16}$", re.ASCII)
SASBDB_SUMMARY_PATH_RE = re.compile(r"^/rest-api/entry/summary/SASD[A-Z0-9]{2,16}\.json/$", re.ASCII)
SASBDB_PDB_ID_RE = re.compile(r"^[0-9][A-Z0-9]{3}$", re.ASCII)
SASBDB_UNIPROT_RE = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$", re.ASCII)
SASBDB_PMID_RE = re.compile(r"^[1-9][0-9]*$", re.ASCII)

SASBDB_RETRIEVAL_SCOPE: str = "RNA_MOLECULAR_TYPE_UNION_RCSB_RELATED"
SASBDB_SCOPE_DISCLOSURE: Dict[str, Any] = {
    "scope": SASBDB_RETRIEVAL_SCOPE,
    "endpoints_used": [
        "GET https://www.sasbdb.org/rest-api/entry/codes/molecular_type/rna.json/",
        "GET https://www.sasbdb.org/rest-api/entry/summary/{code}.json/",
    ],
    "exhaustive_all_sasbdb_claimed": False,
    "reason_bulk_all_summary_retired": "Live V1.3 Request #1 (GET /rest-api/entry/summary/all.json) returned HTTP 404; AGY-disclosed auxiliary engineering HEAD probes observed 404 on summary/all* variants and 200 OK status on /codes/molecular_type/rna.json/ and /summary/{code}.json/ (HEAD status does not prove GET JSON body contract).",
    "zero_404_as_empty_heuristic": True,
    "residual_blind_spot_note": "When complete without error or truncation, automated SASBDB lookup covers strictly the retrieved, schema-verified union A (molecular_type=rna codes returned by the endpoint) union B (valid deduplicated SASBDB codes listed in RCSB pdbx_database_related for evaluated in-frame entries), complemented by in-frame EuropePMC SAXS/SANS/SASBDB screening. Does NOT exhaustively scan non-RNA protein-only SASBDB entries outside A union B; automated ABSENT scattering counts and E2 G-bounds/routing are strictly conditioned on this declared scope and verified-complete retrieval.",
}

ALLOWED_METADATA_ENDPOINTS: Tuple[Tuple[str, str, str], ...] = (
    ("POST", "search.rcsb.org", "/rcsbsearch/v2/query"),
    ("POST", "data.rcsb.org", "/graphql"),
    ("GET", "www.sasbdb.org", "/rest-api/entry/codes/molecular_type/rna.json/"),
    ("GET", "api.bmrb.io", "/v2/mappings/pdb/bmrb"),
    ("GET", "www.ebi.ac.uk", "/europepmc/webservices/rest/search"),
)

FORBIDDEN_RAW_DATA_EXTENSIONS: Tuple[str, ...] = (
    ".cif", ".cif.gz", ".pdb", ".pdb.gz", ".bcif", ".bcif.gz", ".ent", ".ent.gz",
    ".map", ".map.gz", ".mrc", ".mrc.gz", ".ccp4", ".dat", ".sub", ".out",
    ".h5", ".hdf5", ".pt", ".pth", ".npz", ".npy", ".a3m", ".sto", ".fasta", ".fa",
)

EXPECTED_FRAME_SOURCES: Tuple[str, ...] = ("RCSB_SEARCH", "RCSB_GRAPHQL")
EXPECTED_LOC_AUX_SOURCES: Tuple[str, ...] = ("BMRB", "EuropePMC")
EXPECTED_SCAT_AUX_SOURCES: Tuple[str, ...] = ("SASBDB", "EuropePMC")
COMPLETE_SOURCE_STATUSES = frozenset({"COMPLETE", "COMPLETE_ZERO", "COMPLETE_HITS"})
ALLOWED_SOURCE_STATUSES = COMPLETE_SOURCE_STATUSES | frozenset({"TRUNCATED_PAGE_CAP", "NOT_QUERIED", "FAILED"})
ALLOWED_RFAM_STATUSES = frozenset({"RFAM_HIT", "RFAM_NO_HIT", "RFAM_UNSCREENED_TOO_SHORT_LT_10NT", "RFAM_NOT_RUN_OR_FAILED"})

TRANSIENT_HTTP_RETRY_CODES = frozenset({429, 500, 502, 503, 504})
MAX_HTTP_RESPONSE_BYTES: int = 64 * 1024 * 1024
MAX_HTTP_ATTEMPTS: int = 3
MAX_RETRY_AFTER_S: float = 15.0
DEFAULT_MAX_TOTAL_REQUESTS: int = 6000
DEFAULT_MAX_WORKLIST_ITEMS: int = 2000

CANONICAL_AA_20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
CANONICAL_RNA_4 = frozenset("ACGU")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$", re.ASCII)
ISO_TZ_TIMESTAMP_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?([Zz]|[+-]\d{2}:\d{2})$",
    re.ASCII,
)

ADJUDICATION_MANIFEST_SCHEMA: str = "phase7_card8_gate0a_adjudication_manifest_v1_9"
HISTORICAL_80_MANIFEST_SCHEMA: str = "phase7_card8_gate0a_historical80_manifest_v1_0"
LOCAL_ASSETS_MANIFEST_SCHEMA: str = "phase7_card8_gate0a_local_assets_manifest_v1_0"

# Post-exposure operational observability rule (`Gate 0A V1.9`, NOT backdated to Pre-Lock v1.0):
# Positive-evidence frozen methodology & controlled-vocabulary reconciliation (`Codex #1 §433.3 / §439.3`,
# `Codex #2 §265 III / §267 / §269`, schema presence on 1B7F live-verified in `endpoint_probe_v8` / `Codex #1 §437`):
EXPERIMENTAL_METHODOLOGY: str = "experimental"
CONFIRMED_OUTSIDE_SINGLE_METHOD_METHODOLOGIES: FrozenSet[str] = frozenset({"integrative", "computational"})
ALLOWED_STRUCTURE_METHODOLOGIES: FrozenSet[str] = frozenset({EXPERIMENTAL_METHODOLOGY}) | CONFIRMED_OUTSIDE_SINGLE_METHOD_METHODOLOGIES
# Official wwPDB PDBx/mmCIF `_exptl.method` controlled vocabulary -> canonical coarse group (NO loose substrings, NO placeholder pass-through!):
VALID_EXPERIMENTAL_EXPTL_METHODS_TO_GROUP: Dict[str, str] = {
    "X-RAY DIFFRACTION": "x-ray",
    "ELECTRON MICROSCOPY": "em",
    "ELECTRON CRYSTALLOGRAPHY": "em",
    "SOLUTION NMR": "nmr",
    "SOLID-STATE NMR": "nmr",
    "NEUTRON DIFFRACTION": "neutron",
    "FIBER DIFFRACTION": "other",
    "POWDER DIFFRACTION": "other",
    "SOLUTION SCATTERING": "other",
    "INFRARED SPECTROSCOPY": "other",
    "EPR": "other",
    "FLUORESCENCE TRANSFER": "other",
}
# Official RCSB `rcsb_entry_info.experimental_method` short labels + full PDBx/mmCIF names -> canonical group
# (unrecognized values ALWAYS fail closed, NEVER default-allowed!):
ENTRY_INFO_EXPERIMENTAL_METHOD_CANON_MAP: Dict[str, str] = {
    "x-ray": "x-ray",
    "x-ray diffraction": "x-ray",
    "em": "em",
    "electron microscopy": "em",
    "electron crystallography": "em",
    "nmr": "nmr",
    "solution nmr": "nmr",
    "solid-state nmr": "nmr",
    "neutron": "neutron",
    "neutron diffraction": "neutron",
    "multiple methods": "multiple_methods",
    "other": "other",
    "fiber diffraction": "other",
    "powder diffraction": "other",
    "solution scattering": "other",
    "infrared spectroscopy": "other",
    "epr": "other",
    "fluorescence transfer": "other",
    "integrative": "integrative",
    "computational": "computational",
    "na": "na",
}
EXPERIMENTAL_METHOD_COMPAT_FOR_OUTSIDE: Dict[str, FrozenSet[str]] = {
    "integrative": frozenset({"integrative", "na"}),
    "computational": frozenset({"computational", "na"}),
}
EXPERIMENTAL_METHOD_FORBIDDEN_FOR_EXPERIMENTAL: FrozenSet[str] = frozenset({"integrative", "computational", "na"})


def parse_release_date_to_utc_iso_strict(raw_val: Any) -> Optional[str]:
    """
    Strict full-string release-date / RFC-3339 timestamp parser (`Codex #1 §439.3 #1`, `Codex #2 §269 #3`):
      - NEVER slices `[:10]` prefixes!
      - Accepts ONLY:
        (1) exact `YYYY-MM-DD` valid calendar date; OR
        (2) exact `YYYY-MM-DDTHH:MM:SS(.frac)?(Z|±HH:MM)` with valid calendar day, valid clock
            `00..23:00..59:00..59`, and valid explicit UTC/offset timezone (`±00:00..±23:59`),
            converting the instant to UTC BEFORE extracting the UTC calendar date `YYYY-MM-DD`!
      - Rejects trailing garbage (`2025-07-01bad`), bad clocks (`T24:70:00Z`, `T25:00:00Z`),
        invalid calendar dates (`2026-02-29`), and naive timestamps without timezone!
    """
    if not isinstance(raw_val, str):
        return None
    s = raw_val.strip()
    if not s:
        return None
    if ISO_DATE_RE.fullmatch(s):
        try:
            return date.fromisoformat(s).isoformat()
        except ValueError:
            return None
    m = ISO_TZ_TIMESTAMP_RE.fullmatch(s)
    if not m:
        return None
    d_part, hh_s, mm_s, ss_s, _frac_s, tz_s = m.groups()
    try:
        d_obj = date.fromisoformat(d_part)
    except ValueError:
        return None
    hh, mm, ss = int(hh_s), int(mm_s), int(ss_s)
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return None
    if tz_s in ("Z", "z"):
        tz = timezone.utc
    else:
        sign = 1 if tz_s[0] == "+" else -1
        oh, om = int(tz_s[1:3]), int(tz_s[4:6])
        if not (0 <= oh <= 23 and 0 <= om <= 59):
            return None
        tz = timezone(timedelta(minutes=sign * (oh * 60 + om)))
    dt_utc = datetime(d_obj.year, d_obj.month, d_obj.day, hh, mm, ss, tzinfo=tz).astimezone(timezone.utc)
    return dt_utc.date().isoformat()

API_SCHEMA_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "RCSB_SEARCH_V2": {
        "endpoint": RCSB_SEARCH_URL, "method": "POST", "schema_version": "rcsbsearch_v2_card5_live_2027_01",
        "required_top_keys": ["total_count"], "valid_zero_shape": {"total_count": 0, "result_set": []},
        "date_filter": "two_node_greater_or_equal_and_less_half_open_utc",
        "sort_key": "rcsb_id:asc", "pagination": "start+rows_zero_drift_exact_raw_and_unique_count",
    },
    "RCSB_GRAPHQL_V1": {
        "endpoint": RCSB_GRAPHQL_URL, "method": "POST", "schema_version": "rcsb_graphql_v1_probe_v6_and_probe_v8_1b7f_2027_01",
        "reject_nonempty_or_malformed_errors": True, "require_exact_id_set_match_before_parse": True,
        "required_entry_subtrees": ["rcsb_id", "rcsb_accession_info", "rcsb_entry_info", "exptl"],
        "outside_single_method_positive_enum": sorted(CONFIRMED_OUTSIDE_SINGLE_METHOD_METHODOLOGIES),
    },
    "SASBDB_REST_SUMMARY": {
        "endpoint": SASBDB_RNA_CODES_URL, "summary_prefix": SASBDB_SUMMARY_URL_PREFIX,
        "method": "GET", "schema_version": "sasbdb_rna_codes_plus_per_code_summary_2027_01",
        "retrieval_scope": SASBDB_RETRIEVAL_SCOPE,
        "code_list_top_type": "list_of_str_or_code_objects", "summary_top_type": "dict_with_exact_code_echo",
        "join_keys": ["pdb_ids", "uniprot_ids", "dois", "pmids"],
    },
    "BMRB_PDB_MAP_V2": {
        "endpoint": BMRB_PDB_MAP_URL, "method": "GET", "schema_version": "bmrb_v2_pdb_exact_2027_01",
        "top_type": "list_of_objects", "paginated": False, "cardinality": "1_pdb_to_many_bmrb",
        "accepted_row_shapes": ["pdb_id+bmrb_ids(list[str|int])", "pdb_id+bmrb_id(str|int)", "bmrb_id+pdb_ids(list[str])"],
    },
    "EUROPEPMC_REST_SEARCH": {
        "endpoint": EPMC_SEARCH_BASE_URL, "method": "GET", "schema_version": "epmc_rest_core_cursor_2026_12",
        "required_top_keys": ["hitCount", "resultList"], "pagination": "cursorMark_zero_drift_exhaustion_or_cap",
        "stable_record_key": "id_or_pmid_or_doi",
    },
}

LOC_MENTION_PATTERNS = (
    re.compile(r"\b(?:XL-MS|cross-?link(?:ing|ed)?\s+mass\s+spectrometry|UV\s+cross-?link|CLIR-MS|eCLIP|iCLIP|PAR-CLIP|RBDmap|chemical\s+shift\s+perturbation|NMR\s+CSP|site-?directed\s+mutagenesis)\b", re.IGNORECASE),
)
SCAT_MENTION_PATTERNS = (
    re.compile(r"\b(?:SAXS|SANS|small-?angle\s+(?:X-ray|neutron)\s+scattering|SASBDB)\b", re.IGNORECASE),
)


class Gate0ATransportError(RuntimeError):
    """Hard transport / firewall / API contract error."""


class Gate0AInputError(RuntimeError):
    """Hard input / snapshot / manifest / schema validation error."""


def strict_json_loads_no_dup(raw: bytes) -> Any:
    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise Gate0ATransportError(f"ERR_JSON_DUPLICATE_KEY:{k!r}")
            out[k] = v
        return out

    def _reject_const(s: str) -> Any:
        raise Gate0ATransportError(f"ERR_JSON_NONFINITE_CONST:{s!r}")

    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise Gate0ATransportError(f"ERR_INVALID_UTF8_JSON:{exc}") from exc
    return json.loads(text, object_pairs_hook=_no_dup, parse_constant=_reject_const)


def validate_snapshot_date_strict(
    snapshot_date_iso: str,
    *,
    authorized_capture_date_iso: Optional[str] = None,
) -> date:
    if not isinstance(snapshot_date_iso, str) or not ISO_DATE_RE.fullmatch(snapshot_date_iso):
        raise Gate0AInputError(f"ERR_INVALID_SNAPSHOT_DATE_FORMAT:{snapshot_date_iso!r}")
    try:
        d_snap = date.fromisoformat(snapshot_date_iso)
    except ValueError as exc:
        raise Gate0AInputError(f"ERR_INVALID_SNAPSHOT_DATE_CALENDAR:{snapshot_date_iso!r}") from exc
    d_start = date.fromisoformat(WINDOW_START_DATE)
    if d_snap < d_start:
        raise Gate0AInputError(f"ERR_SNAPSHOT_BEFORE_WINDOW_START:{snapshot_date_iso}<{WINDOW_START_DATE}")
    if authorized_capture_date_iso is not None:
        if not isinstance(authorized_capture_date_iso, str) or not ISO_DATE_RE.fullmatch(authorized_capture_date_iso):
            raise Gate0AInputError(f"ERR_INVALID_AUTHORIZED_CAPTURE_DATE:{authorized_capture_date_iso!r}")
        d_cap = date.fromisoformat(authorized_capture_date_iso)
        if d_snap > d_cap:
            raise Gate0AInputError(f"ERR_SNAPSHOT_AFTER_AUTHORIZED_CAPTURE:{snapshot_date_iso}>{authorized_capture_date_iso}")
    return d_snap


# ============================================================================
# Hardened Clash Proxy, Endpoint+Method Whitelist, & Parse-Safe Audit Transport
# ============================================================================

def validate_metadata_only_request(url: str, *, method: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise Gate0ATransportError(f"ERR_EMPTY_URL:{url!r}")
    m_up = str(method or "").strip().upper()
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https":
        raise Gate0ATransportError(f"ERR_NON_HTTPS_URL_FORBIDDEN:{url}")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    path_lower = path.lower()
    for ext in FORBIDDEN_RAW_DATA_EXTENSIONS:
        if path_lower.endswith(ext):
            raise Gate0ATransportError(f"ERR_RAW_DATA_DOWNLOAD_FORBIDDEN:{url}:ext={ext}")
    is_sasbdb_summary = (m_up == "GET" and host == "www.sasbdb.org" and bool(SASBDB_SUMMARY_PATH_RE.fullmatch(path)) and not parsed.query)
    if (m_up, host, path) not in ALLOWED_METADATA_ENDPOINTS and not is_sasbdb_summary:
        raise Gate0ATransportError(f"ERR_ENDPOINT_OR_METHOD_NOT_ALLOWLISTED:method={m_up},host={host},path={path}")
    return url.strip()


def verify_clash_proxy_env(env_map: Optional[Dict[str, str]] = None, *, probe_tcp: bool = True) -> Dict[str, str]:
    e = dict(os.environ if env_map is None else env_map)
    snap: Dict[str, str] = {}
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        if k not in e or e[k].strip() != EXPECTED_HTTP_PROXY:
            raise Gate0ATransportError(f"ERR_CLASH_PROXY_ENV_INVALID:{k}={e.get(k)!r}:expected={EXPECTED_HTTP_PROXY!r}")
        snap[k] = e[k].strip()
    for k in ("no_proxy", "NO_PROXY"):
        if k not in e:
            raise Gate0ATransportError(f"ERR_NO_PROXY_MISSING:{k}")
        toks = [t.strip() for t in e[k].split(",") if t.strip()]
        if not toks or not set(toks).issubset(ALLOWED_NO_PROXY_TOKENS):
            raise Gate0ATransportError(f"ERR_NO_PROXY_EXPANDED:{k}={e[k]!r}:allowed={sorted(ALLOWED_NO_PROXY_TOKENS)}")
        snap[k] = e[k].strip()
    if probe_tcp:
        try:
            with socket.create_connection(("127.0.0.1", 7890), timeout=3.0):
                pass
        except OSError as exc:
            raise Gate0ATransportError(f"ERR_CLASH_PROXY_UNREACHABLE_127_0_0_1_7890:{exc}") from exc
    return snap


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise Gate0ATransportError(f"ERR_HTTP_REDIRECT_FORBIDDEN:code={code},newurl={newurl}")


def _is_local_proxy_conn_error(exc: BaseException) -> bool:
    """Detect fixed local Clash proxy connection refusal/unreachability across urllib/OSError chains (`#1 §409.2`)."""
    stack: List[Any] = [exc]
    seen: Set[int] = set()
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, ConnectionRefusedError):
            return True
        if isinstance(cur, OSError) and getattr(cur, "errno", None) in (
            errno.ECONNREFUSED, errno.EHOSTUNREACH, errno.ENETUNREACH,
        ):
            return True
        if isinstance(cur, BaseException):
            for nxt in (getattr(cur, "reason", None), cur.__cause__, cur.__context__):
                if nxt is not None:
                    stack.append(nxt)
            for arg in getattr(cur, "args", ()):
                if isinstance(arg, BaseException):
                    stack.append(arg)
    return False


def _is_explicit_timeout_exc(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout)):
        return True
    return False


def _parse_retry_after_capped(headers: Any, default_s: float) -> float:
    ra = headers.get("Retry-After") if headers is not None else None
    if ra is not None:
        try:
            val = float(str(ra).strip())
            if val >= 0.0:
                return min(val, MAX_RETRY_AFTER_S)
        except ValueError:
            pass
    return min(default_s, MAX_RETRY_AFTER_S)


def make_clash_metadata_transport(
    *,
    audit_log: List[Dict[str, Any]],
    timeout_s: float = 30.0,
    max_total_requests: int = DEFAULT_MAX_TOTAL_REQUESTS,
    max_total_wall_s: Optional[float] = None,
    deadline_mono: Optional[float] = None,
    min_interval_per_host_s: float = 0.0,
    proxy_check_fn: Callable[..., Dict[str, str]] = verify_clash_proxy_env,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    opener_open_fn: Optional[Callable[..., Any]] = None,
) -> Callable[..., Any]:
    """
    Hardened Clash transport (`Codex #1 §391.6`):
      - Mandatory `audit_log` list and `batch_key` per call;
      - Preserves received `raw_bytes`, `raw_sha256`, and `body_read_status`
        (`READ_NONEMPTY` / `READ_EMPTY` / `NOT_READ`) EVEN when JSON parsing fails!
    """
    if not isinstance(audit_log, list):
        raise Gate0ATransportError("ERR_TRANSPORT_AUDIT_LOG_REQUIRED")
    if max_total_wall_s is not None and (not isinstance(max_total_wall_s, (int, float)) or isinstance(max_total_wall_s, bool) or max_total_wall_s <= 0):
        raise Gate0ATransportError(f"ERR_BAD_MAX_TOTAL_WALL_S:{max_total_wall_s!r}")
    if deadline_mono is not None and (not isinstance(deadline_mono, (int, float)) or isinstance(deadline_mono, bool)):
        raise Gate0ATransportError(f"ERR_BAD_DEADLINE_MONO:{deadline_mono!r}")
    # Capture single absolute deadline BEFORE proxy_check_fn so pre-check time counts against budget (`#1 §407.2 #2`)!
    eff_deadline = float(deadline_mono) if deadline_mono is not None else ((float(clock_fn()) + float(max_total_wall_s)) if max_total_wall_s is not None else None)
    state: Dict[str, Any] = {"total_requests": 0, "last_host_ts": {}, "proxy_failed_error": None, "wall_exceeded_error": None}
    try:
        proxy_check_fn(probe_tcp=True)
    except Exception as pexc:
        state["proxy_failed_error"] = f"ERR_CLASH_PROXY_FAILED_HARD_STOP:{pexc}"
        raise Gate0ATransportError(state["proxy_failed_error"]) from pexc
    if eff_deadline is not None and float(clock_fn()) >= eff_deadline:
        state["wall_exceeded_error"] = "ERR_WALL_TIME_BUDGET_EXCEEDED_DURING_INIT"
        raise Gate0ATransportError(state["wall_exceeded_error"])

    if opener_open_fn is None:
        ctx = ssl.create_default_context()
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": EXPECTED_HTTP_PROXY, "https": EXPECTED_HTTP_PROXY}),
            urllib.request.HTTPSHandler(context=ctx),
            _NoRedirectHandler(),
        )
        open_call = opener.open
    else:
        open_call = opener_open_fn
    deadline_mono = eff_deadline

    def _remaining_wall_s() -> Optional[float]:
        if deadline_mono is None:
            return None
        rem = deadline_mono - float(clock_fn())
        if rem <= 0.0:
            state["wall_exceeded_error"] = f"ERR_WALL_TIME_BUDGET_EXCEEDED:rem={rem}"
            raise Gate0ATransportError(state["wall_exceeded_error"])
        return rem

    def _bounded_sleep(dt: float) -> None:
        if dt <= 0.0:
            return
        rem = _remaining_wall_s()
        if rem is not None and dt >= rem:
            state["wall_exceeded_error"] = f"ERR_WALL_TIME_BUDGET_EXCEEDED_BEFORE_SLEEP:need={dt},rem={rem}"
            raise Gate0ATransportError(state["wall_exceeded_error"])
        sleep_fn(dt)

    def _fetch_json(url: str, post_payload: Optional[Dict[str, Any]] = None, *, batch_key: str = "single") -> Any:
        if state["proxy_failed_error"] is not None:
            raise Gate0ATransportError(state["proxy_failed_error"])
        if state["wall_exceeded_error"] is not None:
            raise Gate0ATransportError(state["wall_exceeded_error"])
        if not isinstance(batch_key, str) or not batch_key.strip():
            raise Gate0ATransportError("ERR_TRANSPORT_BATCH_KEY_REQUIRED")
        method = "POST" if post_payload is not None else "GET"
        clean_url = validate_metadata_only_request(url, method=method)
        host = (urllib.parse.urlparse(clean_url).hostname or "").lower()
        data = canonical_json_bytes(post_payload) if post_payload is not None else None
        req_body_sha = hashlib.sha256(data).hexdigest() if data is not None else None
        headers = {"Accept": "application/json", "User-Agent": "TFG-RNP-Card8-Gate0A-MetadataCensus/3.0"}
        if data is not None:
            headers["Content-Type"] = "application/json"

        last_err: Optional[Exception] = None
        for attempt in range(1, MAX_HTTP_ATTEMPTS + 1):
            rem_wall = _remaining_wall_s()
            if state["total_requests"] >= max_total_requests:
                raise Gate0ATransportError(f"ERR_HTTP_TOTAL_REQUEST_BUDGET_EXCEEDED:{max_total_requests}")
            if min_interval_per_host_s > 0.0:
                prev = state["last_host_ts"].get(host)
                now = float(clock_fn())
                if prev is not None and (now - prev) < min_interval_per_host_s:
                    _bounded_sleep(min_interval_per_host_s - (now - prev))
                state["last_host_ts"][host] = float(clock_fn())

            if attempt > 1:
                try:
                    proxy_check_fn(probe_tcp=True)
                except Exception as pexc:
                    state["proxy_failed_error"] = f"ERR_CLASH_PROXY_FAILED_HARD_STOP:{pexc}"
                    raise Gate0ATransportError(state["proxy_failed_error"]) from pexc
            rem_wall = _remaining_wall_s()
            if state["total_requests"] >= max_total_requests:
                raise Gate0ATransportError(f"ERR_HTTP_TOTAL_REQUEST_BUDGET_EXCEEDED:{max_total_requests}")
            state["total_requests"] += 1

            eff_timeout = min(timeout_s, rem_wall) if rem_wall is not None else timeout_s
            req = urllib.request.Request(clean_url, data=data, headers=headers, method=method)
            utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            # Per-attempt fresh observation state (`#1 §429.2`): preserve HTTP status & measurable partial prefix on read failure!
            obs_status: Optional[int] = None
            obs_got_headers: bool = False
            try:
                with open_call(req, timeout=eff_timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    obs_status = status
                    obs_got_headers = True
                    raw_ctype = str(resp.headers.get("Content-Type", ""))
                    media_type = raw_ctype.split(";")[0].strip().lower()
                    raw = resp.read(MAX_HTTP_RESPONSE_BYTES + 1)
                    body_status = "READ_NONEMPTY" if len(raw) > 0 else "READ_EMPTY"
                    truncated = len(raw) > MAX_HTTP_RESPONSE_BYTES
                    raw_sha = hashlib.sha256(raw).hexdigest()
                    if status != 200:
                        audit_log.append({
                            "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                            "utc": utc_now, "req_body_sha256": req_body_sha, "status": status,
                            "error_class": "NON_200_STATUS", "retry_reason": None,
                            "body_read_status": body_status, "raw_bytes": len(raw), "raw_sha256": raw_sha,
                            "truncated": truncated, "parsed_ok": False,
                        })
                        raise Gate0ATransportError(f"ERR_HTTP_STATUS_NOT_200:{status}:{clean_url}")
                    if media_type != "application/json":
                        audit_log.append({
                            "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                            "utc": utc_now, "req_body_sha256": req_body_sha, "status": status,
                            "error_class": "NON_JSON_MEDIA_TYPE", "retry_reason": None,
                            "body_read_status": body_status, "raw_bytes": len(raw), "raw_sha256": raw_sha,
                            "truncated": truncated, "parsed_ok": False,
                        })
                        raise Gate0ATransportError(f"ERR_NON_JSON_CONTENT_TYPE:{raw_ctype!r}:{clean_url}")
                    if truncated:
                        audit_log.append({
                            "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                            "utc": utc_now, "req_body_sha256": req_body_sha, "status": status,
                            "error_class": "RESPONSE_TRUNCATED_OVER_MAX_BYTES", "retry_reason": None,
                            "body_read_status": body_status, "raw_bytes": len(raw), "raw_sha256": raw_sha,
                            "truncated": True, "parsed_ok": False,
                        })
                        raise Gate0ATransportError(f"ERR_HTTP_RESPONSE_EXCEEDS_MAX_BYTES:{clean_url}")
                    try:
                        parsed = strict_json_loads_no_dup(raw)
                    except Exception as parse_exc:
                        # Preserve received response bytes & SHA-256 even on JSON parse failure!
                        audit_log.append({
                            "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                            "utc": utc_now, "req_body_sha256": req_body_sha, "status": status,
                            "error_class": f"JSON_PARSE_ERROR:{type(parse_exc).__name__}", "retry_reason": None,
                            "body_read_status": body_status, "raw_bytes": len(raw), "raw_sha256": raw_sha,
                            "truncated": False, "parsed_ok": False,
                        })
                        raise Gate0ATransportError(f"ERR_JSON_PARSE_FAILED:{clean_url}:{parse_exc}") from parse_exc
                    p_count = len(parsed) if isinstance(parsed, (list, dict)) else 1
                    over_deadline = (deadline_mono is not None and float(clock_fn()) > deadline_mono)
                    audit_log.append({
                        "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                        "utc": utc_now, "req_body_sha256": req_body_sha, "status": status,
                        "error_class": ("WALL_TIME_EXCEEDED_AFTER_RESPONSE" if over_deadline else None), "retry_reason": None,
                        "body_read_status": body_status, "raw_bytes": len(raw), "raw_sha256": raw_sha,
                        "truncated": False, "parsed_ok": True, "parsed_top_len": p_count,
                    })
                    if over_deadline:
                        state["wall_exceeded_error"] = "ERR_WALL_TIME_BUDGET_EXCEEDED_AFTER_RESPONSE"
                        raise Gate0ATransportError(state["wall_exceeded_error"])
                    return parsed
            except urllib.error.HTTPError as he:
                last_err = he
                retryable = (he.code in TRANSIENT_HTTP_RETRY_CODES) and (attempt < MAX_HTTP_ATTEMPTS)
                audit_log.append({
                    "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                    "utc": utc_now, "req_body_sha256": req_body_sha, "status": he.code,
                    "error_class": "HTTP_ERROR", "retry_reason": (f"TRANSIENT_HTTP_{he.code}" if retryable else None),
                    "body_read_status": "NOT_READ", "raw_bytes": 0, "raw_sha256": None, "truncated": False, "parsed_ok": False,
                })
                if retryable:
                    _bounded_sleep(_parse_retry_after_capped(getattr(he, "headers", None), float(attempt)))
                    continue
                if deadline_mono is not None and float(clock_fn()) > deadline_mono:
                    state["wall_exceeded_error"] = "ERR_WALL_TIME_BUDGET_EXCEEDED_AFTER_HTTP_ERROR"
                raise Gate0ATransportError(f"ERR_HTTP_ERROR:code={he.code},url={clean_url}") from he
            except Exception as exc:
                if isinstance(exc, Gate0ATransportError):
                    raise
                last_err = exc
                is_proxy_refused = _is_local_proxy_conn_error(exc)
                is_to = (not is_proxy_refused) and _is_explicit_timeout_exc(exc)
                retryable = is_to and (attempt < MAX_HTTP_ATTEMPTS)
                raw_partial = getattr(exc, "partial", None)
                if raw_partial is None:
                    raw_partial = getattr(getattr(exc, "reason", None), "partial", None)
                if obs_got_headers and isinstance(raw_partial, (bytes, bytearray)) and len(raw_partial) > 0:
                    p_bytes = bytes(raw_partial)
                    p_len = len(p_bytes)
                    p_sha: Optional[str] = hashlib.sha256(p_bytes).hexdigest()
                    b_stat = "PARTIAL_READ_INTERRUPTED"
                elif obs_got_headers:
                    p_len = 0
                    p_sha = None
                    b_stat = "HEADERS_RECEIVED_READ_INTERRUPTED"
                else:
                    p_len = 0
                    p_sha = None
                    b_stat = "NOT_READ"
                err_cls = (
                    "PROXY_CONNECTION_REFUSED" if is_proxy_refused
                    else ("TIMEOUT_DURING_READ" if (is_to and obs_got_headers)
                          else ("TIMEOUT" if is_to
                                else (f"READ_ERROR:{type(exc).__name__}" if obs_got_headers else type(exc).__name__)))
                )
                audit_log.append({
                    "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                    "utc": utc_now, "req_body_sha256": req_body_sha, "status": obs_status,
                    "error_class": err_cls,
                    "retry_reason": ("EXPLICIT_TIMEOUT" if retryable else None),
                    "body_read_status": b_stat, "raw_bytes": p_len, "raw_sha256": p_sha,
                    "truncated": False, "parsed_ok": False,
                })
                if is_proxy_refused:
                    state["proxy_failed_error"] = f"ERR_CLASH_PROXY_CONNECTION_REFUSED:{type(exc).__name__}:{exc}"
                    raise Gate0ATransportError(state["proxy_failed_error"]) from exc
                if retryable:
                    _bounded_sleep(float(attempt))
                    continue
                # Ambiguous / exhausted non-HTTP transport failure: confirm local Clash proxy before any next source (`#1 §409.2 #4`)!
                try:
                    proxy_check_fn(probe_tcp=True)
                except Exception as pexc:
                    state["proxy_failed_error"] = f"ERR_CLASH_PROXY_FAILED_HARD_STOP:{pexc}"
                    raise Gate0ATransportError(state["proxy_failed_error"]) from pexc
                if deadline_mono is not None and float(clock_fn()) > deadline_mono:
                    state["wall_exceeded_error"] = "ERR_WALL_TIME_BUDGET_EXCEEDED_AFTER_TRANSPORT_ERROR"
                raise Gate0ATransportError(f"ERR_NON_RETRYABLE_TRANSPORT:{type(exc).__name__}:{clean_url}:{exc}") from exc
        raise Gate0ATransportError(f"ERR_HTTP_EXHAUSTED:{clean_url}:{last_err}")

    _fetch_json.transport_state = state  # type: ignore[attr-defined]
    return _fetch_json


# ============================================================================
# Taxonomy, BA1 Operator Parser, & Eligibility Frame (`§391.4.4`)
# ============================================================================

def parse_ncbi_nodes_lines(lines: Iterable[str]) -> Dict[int, int]:
    parents: Dict[int, int] = {}
    for line in lines:
        parts = line.split("\t|\t")
        if len(parts) >= 2:
            parents[int(parts[0].strip())] = int(parts[1].strip())
    return parents


def validate_taxid_lineage(tid: Any, parents: Dict[int, int]) -> Tuple[str, Optional[bool]]:
    if not isinstance(tid, int) or isinstance(tid, bool) or tid <= 0:
        return "INVALID_TAXID_TYPE_OR_VALUE", None
    if tid not in parents:
        return "UNKNOWN_TAXID_NOT_IN_NODES_DMP", None
    cur = tid
    seen: Set[int] = set()
    viral = False
    while True:
        if cur == 10239:
            viral = True
        if cur == 1:
            if parents.get(1) != 1:
                return "MALFORMED_NCBI_ROOT", None
            return "OK", viral
        if cur in seen:
            return "NCBI_PARENT_CHAIN_CYCLE", None
        seen.add(cur)
        nxt = parents.get(cur)
        if nxt is None:
            return "NCBI_BROKEN_PARENT_CHAIN", None
        if nxt == cur:
            return "NCBI_NONROOT_SELF_LOOP", None
        cur = nxt


def normalize_experimental_method(raw_methods: Sequence[Any]) -> Tuple[Optional[str], Optional[str]]:
    raw_clean: List[str] = []
    for m in raw_methods:
        if not isinstance(m, str) or not m.strip():
            return None, "EXCLUDED_INVALID_METHOD_VALUE"
        m_up = m.strip().upper()
        if m_up not in VALID_EXPERIMENTAL_EXPTL_METHODS_TO_GROUP:
            return None, f"PARSE_UNRECOGNIZED_EXPTL_METHOD:{m_up}"
        raw_clean.append(m_up)
    uniq_raw = sorted(set(raw_clean))
    if len(uniq_raw) == 0:
        return None, "EXCLUDED_MISSING_METHOD"
    if len(uniq_raw) > 1:
        return None, f"EXCLUDED_HYBRID_MULTI_METHOD:{'+'.join(uniq_raw)}"
    s = uniq_raw[0]
    if s == "X-RAY DIFFRACTION":
        return "X-ray", None
    if s == "ELECTRON MICROSCOPY":
        return "Cryo-EM", None
    if s in ("SOLUTION NMR", "SOLID-STATE NMR"):
        return "NMR", None
    return None, f"EXCLUDED_UNSUPPORTED_METHOD:{s}"


def parse_pdbx_oper_expression_unique_ops(expr: str) -> Optional[Set[Tuple[str, ...]]]:
    s = re.sub(r"\s+", "", str(expr or ""))
    if not s:
        return None

    def _expand_group(grp: str) -> Optional[List[str]]:
        if not grp:
            return None
        ops: List[str] = []
        for part in grp.split(","):
            if not part:
                return None
            if "-" in part:
                bounds = part.split("-")
                if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                    return None
                lo, hi = int(bounds[0]), int(bounds[1])
                if hi < lo or (hi - lo) > 10000:
                    return None
                ops.extend(str(k) for k in range(lo, hi + 1))
            elif part.isdigit():
                ops.append(str(int(part)))
            else:
                return None
        return ops if ops else None

    if "(" in s or ")" in s:
        groups = re.findall(r"\(([^()]+)\)", s)
        if not groups or "".join(f"({g})" for g in groups) != s:
            return None
        tuples: Set[Tuple[str, ...]] = {()}
        for g in groups:
            eg = _expand_group(g)
            if eg is None:
                return None
            nxt: Set[Tuple[str, ...]] = set()
            for t in tuples:
                for op in eg:
                    nxt.add(t + (op,))
            tuples = nxt
        return tuples
    eg0 = _expand_group(s)
    if eg0 is None:
        return None
    return {(op,) for op in eg0}


def count_pdbx_oper_expression(expr: str) -> Optional[int]:
    ops = parse_pdbx_oper_expression_unique_ops(expr)
    return len(ops) if ops is not None else None


def tokenize_polymer_sequence_strict(raw_seq: Any) -> Optional[List[str]]:
    if not isinstance(raw_seq, str):
        return None
    clean = re.sub(r"\s+", "", raw_seq.strip().upper())
    if not clean:
        return None
    toks: List[str] = []
    i = 0
    n = len(clean)
    while i < n:
        ch = clean[i]
        if ch == "(":
            j = clean.find(")", i + 1)
            if j == -1 or j == i + 1:
                return None
            toks.append(clean[i + 1 : j])
            i = j + 1
        elif ch.isalpha():
            toks.append(ch)
            i += 1
        else:
            return None
    return toks


def compute_exact_ba1_tokens(
    ba1_entities: Sequence[Dict[str, Any]],
    *,
    nonstd_ccd_heavy_atom_counts: Optional[Dict[str, int]] = None,
) -> Tuple[Optional[int], List[str]]:
    total = 0
    reasons: List[str] = []
    ccd_map = nonstd_ccd_heavy_atom_counts or {}
    for k_ccd, v_ccd in ccd_map.items():
        if not isinstance(v_ccd, int) or isinstance(v_ccd, bool) or v_ccd <= 0:
            raise Gate0AInputError(f"ERR_INVALID_CCD_HEAVY_ATOM_COUNT:{k_ccd}={v_ccd!r}")

    for ent in ba1_entities:
        copies = ent.get("ba1_copies")
        if not isinstance(copies, int) or isinstance(copies, bool) or copies <= 0:
            reasons.append(f"EXCLUDED_INVALID_BA1_COPIES:{ent.get('entity_id')}")
            continue
        kind = str(ent.get("polymer_type", "")).strip()
        toks = tokenize_polymer_sequence_strict(ent.get("raw_sequence"))
        if toks is None:
            reasons.append(f"EXCLUDED_UNPARSEABLE_SEQUENCE:{ent.get('entity_id')}")
            continue
        canon_set = CANONICAL_AA_20 if kind == "polypeptide(L)" else (CANONICAL_RNA_4 if kind == "polyribonucleotide" else frozenset())
        ent_tok_sum = 0
        for tk in toks:
            if len(tk) == 1 and tk in canon_set:
                ent_tok_sum += 1
            elif tk in ccd_map:
                ent_tok_sum += ccd_map[tk]
            else:
                reasons.append(f"EXCLUDED_UNRESOLVED_NONSTANDARD_MONOMER:{ent.get('entity_id')}:{tk}")
                ent_tok_sum = -1
                break
        if ent_tok_sum > 0:
            total += copies * ent_tok_sum
    if reasons:
        return None, sorted(set(reasons))
    return total, []


def evaluate_entry_eligibility_frame(
    raw_entry: Dict[str, Any],
    *,
    snapshot_date_iso: str,
    ncbi_parents: Dict[int, int],
    nonstd_ccd_heavy_atom_counts: Optional[Dict[str, int]] = None,
    authorized_capture_date_iso: Optional[str] = None,
) -> Dict[str, Any]:
    d_snap = validate_snapshot_date_strict(snapshot_date_iso, authorized_capture_date_iso=authorized_capture_date_iso)
    d_start = date.fromisoformat(WINDOW_START_DATE)
    eid = str(raw_entry["entry_id"]).upper()
    exclusions: List[str] = []
    retrieval_parse_errors: List[str] = list(raw_entry.get("parse_errors") or [])

    raw_rel_in = raw_entry.get("release_date")
    rel_date = parse_release_date_to_utc_iso_strict(raw_rel_in) or ""
    if not rel_date:
        retrieval_parse_errors.append(f"PARSE_INVALID_RELEASE_DATE:{raw_rel_in!r}")
    else:
        d_rel = date.fromisoformat(rel_date)
        if d_rel < d_start or d_rel > d_snap:
            exclusions.append(f"EXCLUDED_OUTSIDE_RELEASE_WINDOW:{rel_date}")

    confirmed_outside = raw_entry.get("confirmed_outside_single_method_methodology")
    method: Optional[str] = None
    n_prot_L = 0
    n_rna = 0
    ba1_tokens: Optional[int] = None
    ba1_eval_status = str(raw_entry.get("ba1_evaluation_status") or "EVALUATED")

    if confirmed_outside is not None:
        if (
            not isinstance(confirmed_outside, str)
            or confirmed_outside not in CONFIRMED_OUTSIDE_SINGLE_METHOD_METHODOLOGIES
            or bool(raw_entry.get("exptl_methods"))
        ):
            retrieval_parse_errors.append(f"PARSE_INVALID_OUTSIDE_METHODOLOGY_STATE:{confirmed_outside!r}")
        else:
            exclusions.append(f"EXCLUDED_OUTSIDE_SINGLE_METHOD_STRATA:{confirmed_outside}")
            method = f"OUTSIDE_SINGLE_METHOD:{confirmed_outside}"
            ba1_eval_status = "NOT_EVALUATED_OUTSIDE_SINGLE_METHOD_STRATA"
    else:
        method, m_err = normalize_experimental_method(raw_entry.get("exptl_methods") or [])
        if m_err in ("EXCLUDED_MISSING_METHOD", "EXCLUDED_INVALID_METHOD_VALUE"):
            retrieval_parse_errors.append(f"PARSE_{m_err}")
        elif isinstance(m_err, str) and m_err.startswith("PARSE_"):
            retrieval_parse_errors.append(m_err)
        elif m_err is not None:
            exclusions.append(m_err)

        entities = list(raw_entry.get("ba1_polymer_entities") or [])
        for ent in entities:
            pt = str(ent.get("polymer_type", "")).strip()
            if pt == "polypeptide(L)":
                n_prot_L += 1
            elif pt == "polyribonucleotide":
                n_rna += 1
            elif pt == "polydeoxyribonucleotide":
                exclusions.append("EXCLUDED_CONTAINS_DNA")
            elif pt == "polydeoxyribonucleotide/polyribonucleotide hybrid":
                exclusions.append("EXCLUDED_CONTAINS_DNA_RNA_HYBRID")
            elif pt == "polypeptide(D)":
                exclusions.append("EXCLUDED_CONTAINS_POLYPEPTIDE_D")
            else:
                exclusions.append(f"EXCLUDED_OTHER_POLYMER_TYPE:{pt}")

            if ent.get("has_missing_source_organism_slot") is True:
                exclusions.append(f"EXCLUDED_PARTIAL_MISSING_TAXONOMY:{ent.get('entity_id')}")
            tids = ent.get("ncbi_taxonomy_ids")
            if not isinstance(tids, list) or len(tids) == 0:
                exclusions.append(f"EXCLUDED_UNKNOWN_TAXONOMY:{ent.get('entity_id')}")
            else:
                for tid in tids:
                    st_t, is_vir = validate_taxid_lineage(tid, ncbi_parents)
                    if st_t != "OK":
                        exclusions.append(f"EXCLUDED_TAXONOMY_{st_t}:{ent.get('entity_id')}:{tid!r}")
                    elif is_vir:
                        exclusions.append(f"EXCLUDED_VIRAL_TAXONOMY:{ent.get('entity_id')}:{tid}")

        if n_prot_L == 0:
            exclusions.append("EXCLUDED_NO_POLYPEPTIDE_L")
        if n_rna == 0:
            exclusions.append("EXCLUDED_NO_POLYRIBONUCLEOTIDE")

        if (
            not retrieval_parse_errors
            and n_prot_L > 0 and n_rna > 0
            and not any(x.startswith("EXCLUDED_CONTAINS_") or x.startswith("EXCLUDED_OTHER_POLYMER") for x in exclusions)
        ):
            ba1_tokens, tok_errs = compute_exact_ba1_tokens(entities, nonstd_ccd_heavy_atom_counts=nonstd_ccd_heavy_atom_counts)
            exclusions.extend(tok_errs)
            if ba1_tokens is not None and ba1_tokens > MAX_EXACT_BA1_TOKENS:
                exclusions.append(f"EXCLUDED_EXACT_BA1_TOKENS_GT_{MAX_EXACT_BA1_TOKENS}:{ba1_tokens}")

    all_reasons = sorted(set(retrieval_parse_errors + exclusions))
    excl_kind = "IN_FRAME" if not all_reasons else ("RETRIEVAL_OR_PARSE_FAILURE" if retrieval_parse_errors else "PROTOCOL_EXCLUSION")
    return {
        "entry_id": eid,
        "in_frame": (len(all_reasons) == 0),
        "exclusion_kind": excl_kind,
        "exclusion_reasons": all_reasons,
        "retrieval_parse_errors": sorted(set(retrieval_parse_errors)),
        "method": method or "EXCLUDED",
        "structure_determination_methodology": raw_entry.get("structure_determination_methodology"),
        "ba1_evaluation_status": ba1_eval_status,
        "release_date": rel_date,
        "exact_ba1_tokens": ba1_tokens,
        "n_prot_L_entities": n_prot_L,
        "n_rna_entities": n_rna,
    }


# ============================================================================
# Historical-80 Validators (Strict Production vs. Synthetic UT) & `#7B` R1–R4
# ============================================================================

def _validate_historical_manifest_core(manifest: Dict[str, Any], *, require_exact_80: bool) -> Dict[str, Any]:
    if not isinstance(manifest, dict) or manifest.get("schema") != HISTORICAL_80_MANIFEST_SCHEMA:
        raise Gate0AInputError(f"ERR_BAD_HISTORICAL80_SCHEMA:{manifest.get('schema') if isinstance(manifest, dict) else None}")
    raw_ids = manifest.get("historical_80_pdb_ids")
    if not isinstance(raw_ids, list) or len(raw_ids) == 0:
        raise Gate0AInputError("ERR_HISTORICAL80_IDS_EMPTY_OR_NOT_LIST")
    norm_ids = [str(x).strip().upper() for x in raw_ids]
    if any(not x for x in norm_ids):
        raise Gate0AInputError("ERR_HISTORICAL80_EMPTY_ID")
    if len(norm_ids) != len(set(norm_ids)):
        raise Gate0AInputError("ERR_HISTORICAL80_DUPLICATE_IDS")
    if require_exact_80 and len(norm_ids) != 80:
        raise Gate0AInputError(f"ERR_HISTORICAL80_COUNT_NOT_80:{len(norm_ids)}")
    if "9U47" in set(norm_ids):
        raise Gate0AInputError("ERR_9U47_MUST_NOT_BE_MIXED_INTO_H80")
    ent_map_raw = manifest.get("entry_to_protein_entities")
    if not isinstance(ent_map_raw, dict):
        raise Gate0AInputError("ERR_HISTORICAL80_ENTITY_MAP_MISSING")
    ent_map = canonicalize_entry_keyed_map(ent_map_raw, map_name="historical_80_entry_to_protein_entities")
    missing_or_empty: List[str] = []
    for pid in norm_ids:
        vals = ent_map.get(pid)
        if not isinstance(vals, list) or len([str(p).strip() for p in vals if isinstance(p, str) and p.strip()]) == 0:
            missing_or_empty.append(pid)
    if missing_or_empty:
        raise Gate0AInputError(f"ERR_HISTORICAL80_MISSING_OR_EMPTY_ENTITY_MAPPING:{missing_or_empty[:5]}")
    return {
        "n_historical_entries": len(norm_ids),
        "historical_ids": sorted(norm_ids),
        "entry_to_protein_entities": {pid: sorted({str(p).strip().upper() for p in ent_map[pid] if isinstance(p, str) and p.strip()}) for pid in sorted(norm_ids)},
        "prior_metadata_encounters_separate": list(PRIOR_METADATA_ENCOUNTERS),
        "manifest_sha256": sha256_canonical(manifest),
    }


def validate_historical_80_manifest_production(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Strict production validator: EXACT 80 unique entries, ZERO small-cohort exceptions!"""
    return _validate_historical_manifest_core(manifest, require_exact_80=True)


def validate_historical_80_manifest_synthetic_ut(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Offline synthetic UT validator only (never used by live production entry!)."""
    return _validate_historical_manifest_core(manifest, require_exact_80=False)




# ============================================================================
# Canonical Entry/Entity Key Normalizers & Local Assets Manifest Validator (`v4`)
# ============================================================================

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
REQUIRED_LOCAL_ASSET_KEYS: Tuple[str, ...] = (
    "nodes_dmp",
    "mmseqs_bin",
    "cmscan_bin",
    "rfam_cm_14_9",
    "protenix_ccd",
)


def canonicalize_entry_keyed_map(
    raw_map: Optional[Dict[Any, Any]],
    *,
    map_name: str,
) -> Dict[str, Any]:
    """
    Canonicalize an entry-ID-keyed dictionary via `.strip().upper()` ONCE and hard-reject
    any alias key collision (e.g. `"1abc"` and `"1ABC"` appearing in the same dict) (`#1 §393.4`)!
    """
    if raw_map is None:
        return {}
    if not isinstance(raw_map, dict):
        raise Gate0AInputError(f"ERR_MAP_NOT_DICT:{map_name}")
    out: Dict[str, Any] = {}
    seen_raw_key: Dict[str, str] = {}
    for raw_k, val in raw_map.items():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise Gate0AInputError(f"ERR_BAD_MAP_KEY:{map_name}:{raw_k!r}")
        ck = raw_k.strip().upper()
        if ck in seen_raw_key:
            raise Gate0AInputError(f"ERR_ALIAS_KEY_COLLISION:{map_name}:{seen_raw_key[ck]!r}_vs_{raw_k!r}->{ck}")
        seen_raw_key[ck] = raw_k
        out[ck] = val
    return out


def _canonicalize_str_seq_map(
    raw_map: Optional[Dict[Any, Any]],
    *,
    map_name: str,
    uppercase_values: bool = True,
) -> Dict[str, List[str]]:
    cmap = canonicalize_entry_keyed_map(raw_map, map_name=map_name)
    out: Dict[str, List[str]] = {}
    for ck, raw_v in cmap.items():
        if not isinstance(raw_v, (list, tuple, set)):
            raise Gate0AInputError(f"ERR_MAP_VALUE_NOT_SEQUENCE:{map_name}:{ck}")
        vals: Set[str] = set()
        for item in raw_v:
            if not isinstance(item, str):
                raise Gate0AInputError(f"ERR_MAP_ELEMENT_NOT_STR:{map_name}:{ck}:{item!r}")
            s = item.strip()
            if s:
                vals.add(s.upper() if uppercase_values else s)
        out[ck] = sorted(vals)
    return out


def validate_local_assets_manifest_strict(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Validate frozen `local_assets_manifest` content constraints (`Codex #1 §393.6`)."""
    if not isinstance(manifest, dict) or manifest.get("schema") != LOCAL_ASSETS_MANIFEST_SCHEMA:
        raise Gate0AInputError("ERR_BAD_LOCAL_ASSETS_MANIFEST_SCHEMA")
    assets = manifest.get("assets")
    if not isinstance(assets, dict):
        raise Gate0AInputError("ERR_LOCAL_ASSETS_MANIFEST_MISSING_ASSETS_DICT")
    missing = [k for k in REQUIRED_LOCAL_ASSET_KEYS if k not in assets]
    if missing:
        raise Gate0AInputError(f"ERR_LOCAL_ASSETS_MANIFEST_MISSING_KEYS:{missing}")
    validated: Dict[str, Dict[str, str]] = {}
    for k in REQUIRED_LOCAL_ASSET_KEYS:
        info = assets[k]
        if not isinstance(info, dict):
            raise Gate0AInputError(f"ERR_LOCAL_ASSET_ENTRY_NOT_DICT:{k}")
        p = info.get("path")
        sha = info.get("sha256")
        ver = info.get("version")
        if not isinstance(p, str) or not p.strip():
            raise Gate0AInputError(f"ERR_LOCAL_ASSET_BAD_PATH:{k}")
        if not isinstance(sha, str) or not SHA256_HEX_RE.fullmatch(sha):
            raise Gate0AInputError(f"ERR_LOCAL_ASSET_BAD_SHA256:{k}:{sha!r}")
        if not isinstance(ver, str) or not ver.strip():
            raise Gate0AInputError(f"ERR_LOCAL_ASSET_BAD_VERSION:{k}")
        validated[k] = {"path": p.strip(), "sha256": sha, "version": ver.strip()}
    return {"schema": LOCAL_ASSETS_MANIFEST_SCHEMA, "assets": validated}


def _validate_protein_graph_complete_flag(val: Optional[bool]) -> Tuple[bool, Optional[str]]:
    """
    Strict boolean validator for `protein_graph_complete` (`Codex #2 §231 #3`):
      - `None` -> conservative unproven `False` (NEVER defaults to `True`!);
      - Non-`bool` (e.g. `"false"`, `1`, `0`) -> HARD REJECT (`ERR_PROTEIN_GRAPH_COMPLETE_NOT_BOOL`)!
    """
    if val is None:
        return False, "PROTEIN_GRAPH_COMPLETE_EVIDENCE_NOT_PROVIDED_CONSERVATIVE_UNPROVEN"
    if not isinstance(val, bool):
        raise Gate0AInputError(f"ERR_PROTEIN_GRAPH_COMPLETE_NOT_BOOL:{val!r}")
    return val, (None if val else "PROTEIN_GRAPH_COMPLETE_DECLARED_FALSE")


def compute_exact_card7b_r1_to_r4_exposure(
    *,
    target_entry_ids: Sequence[str],
    entry_prot_entities: Dict[str, Sequence[str]],
    historical_entry_ids: Sequence[str],
    s_entity_edges: Sequence[Tuple[str, str]],
    p_entity_edges: Sequence[Tuple[str, str]],
    protein_graph_complete: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Exact `#7B Pre-Lock v2.0` protein-only `R1 ⊆ R2 ⊆ R3 ⊆ R4` with:
      - Unified canonical entry & protein-entity key normalization + alias collision rejection;
      - Strict boolean `protein_graph_complete` (default `None` -> unproven `False`; non-bool rejected!);
      - Strict non-empty entity coverage checks for ALL historical & target entries!
    """
    pg_ok, pg_reason = _validate_protein_graph_complete_flag(protein_graph_complete)
    h_set = {str(x).strip().upper() for x in historical_entry_ids if str(x).strip()}
    canon_prot_map = _canonicalize_str_seq_map(entry_prot_entities, map_name="entry_prot_entities", uppercase_values=True)
    ent_to_prots: Dict[str, Set[str]] = {k: set(v) for k, v in canon_prot_map.items()}
    t_ids = sorted({str(x).strip().upper() for x in target_entry_ids})

    missing_or_empty_h = sorted(he for he in h_set if len(ent_to_prots.get(he, set())) == 0)
    if (not pg_ok) or len(h_set) == 0 or len(missing_or_empty_h) > 0:
        per_e = {eid: {f"{r}_status": "EXPOSURE_UNKNOWN" for r in ALLOWED_GRAPH_RULES} for eid in t_ids}
        return {
            "protein_graph_complete": False,
            "protein_graph_incompleteness_reason": pg_reason or ("HISTORICAL_SET_EMPTY" if len(h_set) == 0 else "MISSING_OR_EMPTY_HISTORICAL_PROTEIN_ENTITIES"),
            "missing_or_empty_historical_entries": missing_or_empty_h,
            "missing_or_empty_target_entries": sorted(eid for eid in t_ids if len(ent_to_prots.get(eid, set())) == 0),
            "per_entry_exposure": per_e,
            "counts_by_rule": {r: {"EXPOSED": 0, "UNEXPOSED": 0, "EXPOSURE_UNKNOWN": len(t_ids)} for r in ALLOWED_GRAPH_RULES},
            "graph_definition_note": "Protein graph incomplete/unproven or historical entity mapping missing/empty; all entries recorded EXPOSURE_UNKNOWN (never UNEXPOSED).",
        }

    adj_s: Dict[str, Set[str]] = defaultdict(set)
    adj_p: Dict[str, Set[str]] = defaultdict(set)
    adj_sp: Dict[str, Set[str]] = defaultdict(set)
    for a, b in s_entity_edges:
        sa, sb = str(a).strip().upper(), str(b).strip().upper()
        if sa and sb and sa != sb:
            adj_s[sa].add(sb); adj_s[sb].add(sa)
            adj_sp[sa].add(sb); adj_sp[sb].add(sa)
    for a, b in p_entity_edges:
        sa, sb = str(a).strip().upper(), str(b).strip().upper()
        if sa and sb and sa != sb:
            adj_p[sa].add(sb); adj_p[sb].add(sa)
            adj_sp[sa].add(sb); adj_sp[sb].add(sa)

    def _closure(seeds: Set[str], adj: Dict[str, Set[str]]) -> Set[str]:
        vis = set(seeds)
        dq: deque[str] = deque(seeds)
        while dq:
            cur = dq.popleft()
            for nb in adj.get(cur, ()):
                if nb not in vis:
                    vis.add(nb)
                    dq.append(nb)
        return vis

    def _one_hop_p(seeds: Set[str]) -> Set[str]:
        out: Set[str] = set()
        for u in seeds:
            out |= adj_p.get(u, set())
        return out

    h_prots: Set[str] = set()
    for he in h_set:
        h_prots |= ent_to_prots[he]

    s_of_h = _closure(h_prots, adj_s)
    p_of_h = _one_hop_p(h_prots)
    r1_prots = s_of_h | p_of_h
    r2_prots = s_of_h | _closure(_one_hop_p(s_of_h), adj_s)
    r3_prots = _closure(h_prots, adj_sp)

    prot_to_entries: Dict[str, Set[str]] = defaultdict(set)
    for eid, ps in ent_to_prots.items():
        for p in ps:
            prot_to_entries[p].add(eid)
    r4_entries: Set[str] = set(h_set)
    dq_e: deque[str] = deque(h_set)
    visited_prots_r4: Set[str] = set()
    while dq_e:
        cur_e = dq_e.popleft()
        for p in ent_to_prots.get(cur_e, ()):
            if p not in visited_prots_r4:
                comp_p = _closure({p}, adj_sp)
                visited_prots_r4 |= comp_p
                for cp in comp_p:
                    for nb_e in prot_to_entries.get(cp, ()):
                        if nb_e not in r4_entries:
                            r4_entries.add(nb_e)
                            dq_e.append(nb_e)

    per_entry: Dict[str, Dict[str, str]] = {}
    counts: Dict[str, Dict[str, int]] = {r: {"EXPOSED": 0, "UNEXPOSED": 0, "EXPOSURE_UNKNOWN": 0} for r in ALLOWED_GRAPH_RULES}
    missing_target_maps: List[str] = []

    for eid in t_ids:
        ps = ent_to_prots.get(eid, set())
        if len(ps) == 0:
            missing_target_maps.append(eid)
            per_entry[eid] = {f"{r}_status": "EXPOSURE_UNKNOWN" for r in ALLOWED_GRAPH_RULES}
            for r in ALLOWED_GRAPH_RULES:
                counts[r]["EXPOSURE_UNKNOWN"] += 1
            continue
        e_r1 = (eid in h_set) or bool(ps & r1_prots)
        e_r2 = (eid in h_set) or bool(ps & r2_prots)
        e_r3 = (eid in h_set) or bool(ps & r3_prots)
        e_r4 = (eid in r4_entries)
        assert (not e_r1 or e_r2) and (not e_r2 or e_r3) and (not e_r3 or e_r4)
        st_map = {
            "R1_status": ("EXPOSED" if e_r1 else "UNEXPOSED"),
            "R2_status": ("EXPOSED" if e_r2 else "UNEXPOSED"),
            "R3_status": ("EXPOSED" if e_r3 else "UNEXPOSED"),
            "R4_status": ("EXPOSED" if e_r4 else "UNEXPOSED"),
        }
        per_entry[eid] = st_map
        for r in ALLOWED_GRAPH_RULES:
            counts[r][st_map[f"{r}_status"]] += 1

    all_targets_mapped = (len(missing_target_maps) == 0)
    return {
        "protein_graph_complete": all_targets_mapped,
        "protein_graph_incompleteness_reason": (None if all_targets_mapped else "MISSING_OR_EMPTY_TARGET_PROTEIN_ENTITIES"),
        "missing_or_empty_historical_entries": [],
        "missing_or_empty_target_entries": missing_target_maps,
        "per_entry_exposure": per_entry,
        "counts_by_rule": counts,
        "monotonic_hierarchy_verified": True,
        "graph_definition_note": "Exact #7B Pre-Lock v2.0 protein-only rules (R1=S(H)∪P(H), R2=S(H)∪S(P(S(H))), R3=entity S∪P CC, R4=whole-PDB projection; R1⊆R2⊆R3⊆R4). RNA Rfam audited separately.",
    }


def build_conflict_feature_groups_and_edges(
    *,
    in_frame_entry_ids: Sequence[str],
    entry_prot_entities: Dict[str, Sequence[str]],
    s_entity_edges: Sequence[Tuple[str, str]],
    p_entity_edges: Sequence[Tuple[str, str]],
    entry_rfam_families: Optional[Dict[str, Sequence[str]]] = None,
    same_complex_groups: Optional[Sequence[Dict[str, Any]]] = None,
    extra_confirmed_pairwise_edges: Optional[Sequence[Tuple[str, str]]] = None,
    extra_unresolved_pairwise_edges: Optional[Sequence[Tuple[str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Build conflict feature groups & pairwise edges consuming ONLY canonically normalized maps
    (rejecting alias key collisions; case-insensitive key differences NEVER drop S, P, or Rfam edges!) (`#1 §393.4`).
    """
    in_set = {str(x).strip().upper() for x in in_frame_entry_ids if str(x).strip()}
    canon_prots = _canonicalize_str_seq_map(entry_prot_entities, map_name="entry_prot_entities", uppercase_values=True)
    canon_rfams = _canonicalize_str_seq_map(entry_rfam_families, map_name="entry_rfam_families", uppercase_values=True)

    adj_s: Dict[str, Set[str]] = defaultdict(set)
    for a, b in s_entity_edges:
        sa, sb = str(a).strip().upper(), str(b).strip().upper()
        if sa and sb and sa != sb:
            adj_s[sa].add(sb); adj_s[sb].add(sa)

    all_prots: Set[str] = set()
    for eid in in_set:
        for p in canon_prots.get(eid, ()):
            all_prots.add(p)

    prot_to_scc: Dict[str, int] = {}
    scc_id = 0
    for p in sorted(all_prots):
        if p in prot_to_scc:
            continue
        dq: deque[str] = deque([p])
        prot_to_scc[p] = scc_id
        while dq:
            cur = dq.popleft()
            for nb in adj_s.get(cur, ()):
                if nb not in prot_to_scc:
                    prot_to_scc[nb] = scc_id
                    dq.append(nb)
        scc_id += 1

    scc_to_entries: Dict[int, Set[str]] = defaultdict(set)
    for eid in sorted(in_set):
        for p in canon_prots.get(eid, ()):
            scc_to_entries[prot_to_scc[p]].add(eid)

    feature_groups: List[Dict[str, Any]] = []
    for cid, mems in sorted(scc_to_entries.items()):
        if len(mems) >= 2:
            feature_groups.append({"group_id": f"PROT_SCC_{cid}", "feature_kind": "protein_S_component", "members": sorted(mems)})

    prot_to_in_entries: Dict[str, Set[str]] = defaultdict(set)
    for eid in in_set:
        for p in canon_prots.get(eid, ()):
            prot_to_in_entries[p].add(eid)
    conf_pairs: Set[Tuple[str, str]] = set()
    for a, b in p_entity_edges:
        sa, sb = str(a).strip().upper(), str(b).strip().upper()
        for ea in prot_to_in_entries.get(sa, ()):
            for eb in prot_to_in_entries.get(sb, ()):
                if ea != eb:
                    conf_pairs.add((min(ea, eb), max(ea, eb)))

    rfam_to_entries: Dict[str, Set[str]] = defaultdict(set)
    for eid in sorted(in_set):
        for rf in canon_rfams.get(eid, ()):
            rfam_to_entries[rf].add(eid)
    for rf, mems in sorted(rfam_to_entries.items()):
        if len(mems) >= 2:
            feature_groups.append({"group_id": f"RFAM_{rf}", "feature_kind": "rfam_14_9_family", "members": sorted(mems)})

    for idx_g, g in enumerate(same_complex_groups or ()):
        mems = sorted({str(m).strip().upper() for m in (g.get("members") or []) if str(m).strip().upper() in in_set})
        if len(mems) >= 2:
            feature_groups.append({"group_id": str(g.get("group_id") or f"COMPLEX_{idx_g}"), "feature_kind": str(g.get("feature_kind") or "same_complex"), "members": mems})

    for u_r, v_r in (extra_confirmed_pairwise_edges or ()):
        u, v = str(u_r).strip().upper(), str(v_r).strip().upper()
        if u != v and u in in_set and v in in_set:
            conf_pairs.add((min(u, v), max(u, v)))

    group_covered: Set[Tuple[str, str]] = set(conf_pairs)
    for grp in feature_groups:
        ms = grp["members"]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                group_covered.add((ms[i], ms[j]))

    unres_pairs: Set[Tuple[str, str]] = set()
    for u_r, v_r in (extra_unresolved_pairwise_edges or ()):
        u, v = str(u_r).strip().upper(), str(v_r).strip().upper()
        if u != v and u in in_set and v in in_set:
            e = (min(u, v), max(u, v))
            if e not in group_covered:
                unres_pairs.add(e)

    return feature_groups, sorted(conf_pairs), sorted(unres_pairs)


# ============================================================================
# Strict Itemized Framework & Auxiliary Completeness Conservation (`v4`)
# ============================================================================

def _validate_incomplete_source_list(raw: Any, field: str) -> List[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise Gate0AInputError(f"ERR_INCOMPLETE_SOURCES_MUST_BE_LIST:{field}={raw!r}")
    out: List[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise Gate0AInputError(f"ERR_INCOMPLETE_SOURCE_ELEMENT_BAD:{field}:{item!r}")
        out.append(item.strip())
    return sorted(set(out))



def derive_retrieval_completeness_strict(
    raw_completeness: Dict[str, Any],
    *,
    in_frame_ids: Sequence[str],
    n_parse_failure_entries: int,
    raw_entry_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    STRICTLY DERIVE & RECONCILE completeness across framework sources (`RCSB_SEARCH`, `RCSB_GRAPHQL`)
    vs. auxiliary sources (`SASBDB`, `BMRB`, `EuropePMC`) (`Codex #1 §395.4`, `Codex #2 §233 #1`):
      - Explicit entry unit for BOTH framework sources: pre-exclusion unique PDB entries (`n_raw_entries`);
      - Whenever `source_accounting` reports counts for EITHER `RCSB_SEARCH` OR `RCSB_GRAPHQL`,
        `raw_count == unique_count == n_raw_entries` is ALWAYS reconciled EVEN WHEN `unique_keys` is
        omitted (catching `479 != 480`, `0 != 480`, and `1 != 0` immediately -> `frame_complete = False`!);
      - When `unique_keys` or `unique_keys_sha256` is supplied, also checks exact set/digest equality and
        no silent duplicates;
      - Auxiliary sources ONLY verify internal consistency (`uc <= rc`, zero/non-zero status match,
        `len(set(unique_keys)) == uc`), NEVER forcing entry-count equality with `n_raw_entries`;
      - Per-entry completeness (`per_entry_modality_complete`) rejects alias collisions, non-bool flags,
        and `complete=True` with non-empty `incomplete_sources` (even on zero-entry cohorts!).
    """
    if not isinstance(raw_completeness, dict):
        raise Gate0AInputError("ERR_RETRIEVAL_COMPLETENESS_NOT_DICT")
    qs = raw_completeness.get("queried_sources")
    if not isinstance(qs, dict):
        raise Gate0AInputError("ERR_QUERIED_SOURCES_MUST_BE_DICT")
    for sname, sval in qs.items():
        if not isinstance(sval, str) or sval not in ALLOWED_SOURCE_STATUSES:
            raise Gate0AInputError(f"ERR_BAD_SOURCE_STATUS:{sname}={sval!r}")

    for bf in ("frame_complete", "global_loc_sources_complete", "global_scat_sources_complete"):
        if bf in raw_completeness and not isinstance(raw_completeness[bf], bool):
            raise Gate0AInputError(f"ERR_COMPLETENESS_FLAG_NOT_BOOL:{bf}={raw_completeness[bf]!r}")

    raw_set = (
        {str(x).strip().upper() for x in raw_entry_ids if str(x).strip()}
        if raw_entry_ids is not None
        else {str(x).strip().upper() for x in in_frame_ids if str(x).strip()}
    )
    raw_sorted = sorted(raw_set)
    n_raw_entries = len(raw_sorted)
    raw_ids_sha256 = sha256_canonical(raw_sorted)

    frame_contradictions: List[str] = []
    aux_loc_contradictions: List[str] = []
    aux_scat_contradictions: List[str] = []

    frame_src_ok = all(qs.get(s) in COMPLETE_SOURCE_STATUSES for s in EXPECTED_FRAME_SOURCES)
    loc_src_ok = all(qs.get(s) in COMPLETE_SOURCE_STATUSES for s in EXPECTED_LOC_AUX_SOURCES)
    scat_src_ok = all(qs.get(s) in COMPLETE_SOURCE_STATUSES for s in EXPECTED_SCAT_AUX_SOURCES)

    # 1. Framework zero vs. non-zero conservation for BOTH RCSB_SEARCH & RCSB_GRAPHQL
    for fsrc in EXPECTED_FRAME_SOURCES:
        fst = qs.get(fsrc)
        if fst == "COMPLETE_ZERO" and n_raw_entries > 0:
            frame_contradictions.append(f"{fsrc}_DECLARED_COMPLETE_ZERO_WITH_NONZERO_RAW_ENTRIES:{n_raw_entries}")
        elif fst == "COMPLETE_HITS" and n_raw_entries == 0:
            frame_contradictions.append(f"{fsrc}_DECLARED_COMPLETE_HITS_WITH_ZERO_RAW_ENTRIES")

    # 2. Per-source accounting conservation (BOTH count & optional key-set/digest for BOTH framework sources!)
    src_acc = raw_completeness.get("source_accounting")
    reconciled_src_acc: Dict[str, Dict[str, Any]] = {}
    if src_acc is not None:
        if not isinstance(src_acc, dict):
            raise Gate0AInputError("ERR_SOURCE_ACCOUNTING_NOT_DICT")
        for sname, srec in sorted(src_acc.items()):
            if not isinstance(srec, dict):
                raise Gate0AInputError(f"ERR_SOURCE_ACCOUNTING_ROW_NOT_DICT:{sname}")
            rc = srec.get("raw_count")
            uc = srec.get("unique_count")
            if not isinstance(rc, int) or isinstance(rc, bool) or rc < 0:
                raise Gate0AInputError(f"ERR_SOURCE_ACCOUNTING_BAD_RAW_COUNT:{sname}:{rc!r}")
            if not isinstance(uc, int) or isinstance(uc, bool) or uc < 0:
                raise Gate0AInputError(f"ERR_SOURCE_ACCOUNTING_BAD_UNIQUE_COUNT:{sname}:{uc!r}")
            st = qs.get(sname)
            target_list = (
                frame_contradictions if sname in EXPECTED_FRAME_SOURCES else (
                    aux_loc_contradictions if sname == "BMRB" else (
                        aux_scat_contradictions if sname == "SASBDB" else None
                    )
                )
            )
            def _add_c(msg: str) -> None:
                if target_list is not None:
                    target_list.append(msg)
                else:
                    aux_loc_contradictions.append(msg)
                    aux_scat_contradictions.append(msg)
            if uc > rc:
                _add_c(f"{sname}_UNIQUE_GT_RAW:{uc}>{rc}")
            if st == "COMPLETE_ZERO" and (rc != 0 or uc != 0):
                _add_c(f"{sname}_COMPLETE_ZERO_NONZERO_COUNTS:raw={rc},unique={uc}")
            if st == "COMPLETE_HITS" and (rc == 0 or uc == 0):
                _add_c(f"{sname}_COMPLETE_HITS_ZERO_COUNTS:raw={rc},unique={uc}")

            # Framework-source count conservation EVEN WITHOUT `unique_keys` (`#1 §395.4`, `#2 §233 #1`)!
            if sname in EXPECTED_FRAME_SOURCES:
                if uc != n_raw_entries:
                    frame_contradictions.append(f"{sname}_UNIQUE_COUNT_MISMATCH_RAW_ENTRIES:{uc}!={n_raw_entries}")
                if rc != n_raw_entries:
                    frame_contradictions.append(f"{sname}_RAW_COUNT_MISMATCH_RAW_ENTRIES:{rc}!={n_raw_entries}")

            uk_sha_rec: Optional[str] = None
            if "unique_keys" in srec:
                uk = srec["unique_keys"]
                if not isinstance(uk, list) or not all(isinstance(x, str) and x.strip() for x in uk):
                    raise Gate0AInputError(f"ERR_SOURCE_ACCOUNTING_BAD_UNIQUE_KEYS:{sname}")
                uk_norm_list = [x.strip().upper() for x in uk]
                uk_set = set(uk_norm_list)
                if len(uk_set) != uc:
                    _add_c(f"{sname}_UNIQUE_KEYS_LEN_MISMATCH:{len(uk_set)}!={uc}")
                if sname in EXPECTED_FRAME_SOURCES and len(uk_norm_list) != len(uk_set):
                    frame_contradictions.append(f"{sname}_DUPLICATE_KEYS_IN_UNIQUE_KEYS_LIST:{len(uk_norm_list)}!={len(uk_set)}")
                if sname in EXPECTED_FRAME_SOURCES and uk_set != raw_set:
                    frame_contradictions.append(f"{sname}_UNIQUE_KEYS_MISMATCH_RAW_ENTRIES:{len(uk_set)}!={len(raw_set)}")
                uk_sha_rec = sha256_canonical(sorted(uk_set))
            if "unique_keys_sha256" in srec:
                sha_decl = srec["unique_keys_sha256"]
                if not isinstance(sha_decl, str) or not SHA256_HEX_RE.fullmatch(sha_decl):
                    raise Gate0AInputError(f"ERR_SOURCE_ACCOUNTING_BAD_KEYS_SHA256:{sname}:{sha_decl!r}")
                if uk_sha_rec is not None and uk_sha_rec != sha_decl:
                    _add_c(f"{sname}_UNIQUE_KEYS_SHA256_INTERNAL_MISMATCH")
                if sname in EXPECTED_FRAME_SOURCES and sha_decl != raw_ids_sha256:
                    frame_contradictions.append(f"{sname}_UNIQUE_KEYS_SHA256_MISMATCH_RAW_ENTRIES")
                uk_sha_rec = sha_decl
            reconciled_src_acc[sname] = {
                "status": st, "raw_count": rc, "unique_count": uc,
                "unique_keys_sha256": uk_sha_rec,
            }

        # Cross-check RCSB_SEARCH vs RCSB_GRAPHQL counts if both provided
        if "RCSB_SEARCH" in reconciled_src_acc and "RCSB_GRAPHQL" in reconciled_src_acc:
            s_a, g_a = reconciled_src_acc["RCSB_SEARCH"], reconciled_src_acc["RCSB_GRAPHQL"]
            if s_a["unique_count"] != g_a["unique_count"] or s_a["raw_count"] != g_a["raw_count"]:
                frame_contradictions.append(
                    f"FRAMEWORK_SOURCES_COUNT_DISAGREEMENT:SEARCH=({s_a['raw_count']},{s_a['unique_count']}),"
                    f"GRAPHQL=({g_a['raw_count']},{g_a['unique_count']})"
                )

    # 3. Top-level optional incomplete_sources lists
    top_loc_inc = _validate_incomplete_source_list(raw_completeness.get("localization_incomplete_sources"), "localization_incomplete_sources")
    top_scat_inc = _validate_incomplete_source_list(raw_completeness.get("scattering_incomplete_sources"), "scattering_incomplete_sources")
    if top_loc_inc:
        aux_loc_contradictions.append(f"TOP_LEVEL_LOC_INCOMPLETE_SOURCES_NONEMPTY:{top_loc_inc}")
    if top_scat_inc:
        aux_scat_contradictions.append(f"TOP_LEVEL_SCAT_INCOMPLETE_SOURCES_NONEMPTY:{top_scat_inc}")

    claimed_frame = raw_completeness.get("frame_complete", True)
    claimed_loc = raw_completeness.get("global_loc_sources_complete", True)
    claimed_scat = raw_completeness.get("global_scat_sources_complete", True)

    derived_frame_complete = bool(claimed_frame and frame_src_ok and (n_parse_failure_entries == 0) and len(frame_contradictions) == 0)
    derived_global_loc_complete = bool(claimed_loc and loc_src_ok and len(aux_loc_contradictions) == 0)
    derived_global_scat_complete = bool(claimed_scat and scat_src_ok and len(aux_scat_contradictions) == 0)

    pe_raw = raw_completeness.get("per_entry_modality_complete")
    pe_map = canonicalize_entry_keyed_map(pe_raw, map_name="per_entry_modality_complete") if pe_raw is not None else {}

    per_entry_derived: Dict[str, Dict[str, Any]] = {}
    all_in_frame_loc_complete = derived_global_loc_complete
    all_in_frame_scat_complete = derived_global_scat_complete
    missing_entry_keys: List[str] = []

    in_frame_canon = sorted({str(x).strip().upper() for x in in_frame_ids})
    in_frame_set = set(in_frame_canon)

    for ck, rec in sorted(pe_map.items()):
        if not isinstance(rec, dict):
            raise Gate0AInputError(f"ERR_PER_ENTRY_COMPLETENESS_ROW_NOT_DICT:{ck}")
        lc = rec.get("localization_complete")
        sc = rec.get("scattering_complete")
        if not isinstance(lc, bool) or not isinstance(sc, bool):
            raise Gate0AInputError(f"ERR_PER_ENTRY_COMPLETENESS_NON_BOOL:{ck}:loc={lc!r},scat={sc!r}")
        loc_inc_raw = _validate_incomplete_source_list(rec.get("localization_incomplete_sources"), f"{ck}.localization_incomplete_sources")
        scat_inc_raw = _validate_incomplete_source_list(rec.get("scattering_incomplete_sources"), f"{ck}.scattering_incomplete_sources")

        if lc is True and len(loc_inc_raw) > 0:
            aux_loc_contradictions.append(f"PER_ENTRY_LOC_COMPLETE_TRUE_WITH_NONEMPTY_INCOMPLETE_SOURCES:{ck}:{loc_inc_raw}")
        if sc is True and len(scat_inc_raw) > 0:
            aux_scat_contradictions.append(f"PER_ENTRY_SCAT_COMPLETE_TRUE_WITH_NONEMPTY_INCOMPLETE_SOURCES:{ck}:{scat_inc_raw}")

        loc_ok = derived_global_loc_complete and lc and (len(loc_inc_raw) == 0)
        scat_ok = derived_global_scat_complete and sc and (len(scat_inc_raw) == 0)
        loc_inc = list(loc_inc_raw) if loc_inc_raw else ([] if loc_ok else ["LOC_SOURCE_INCOMPLETE"])
        scat_inc = list(scat_inc_raw) if scat_inc_raw else ([] if scat_ok else ["SCAT_SOURCE_INCOMPLETE"])
        if not loc_ok:
            all_in_frame_loc_complete = False
        if not scat_ok:
            all_in_frame_scat_complete = False
        if ck in in_frame_set:
            per_entry_derived[ck] = {
                "localization_complete": loc_ok,
                "scattering_complete": scat_ok,
                "localization_incomplete_sources": loc_inc,
                "scattering_incomplete_sources": scat_inc,
            }

    for eid in in_frame_canon:
        if eid not in per_entry_derived:
            missing_entry_keys.append(eid)
            all_in_frame_loc_complete = False
            all_in_frame_scat_complete = False
            per_entry_derived[eid] = {
                "localization_complete": False,
                "scattering_complete": False,
                "localization_incomplete_sources": ["MISSING_PER_ENTRY_COMPLETENESS_RECORD"],
                "scattering_incomplete_sources": ["MISSING_PER_ENTRY_COMPLETENESS_RECORD"],
            }

    return {
        "frame_complete": derived_frame_complete,
        "frame_sources_complete": frame_src_ok,
        "framework_source_entry_unit": "pre_exclusion_unique_pdb_entries",
        "n_raw_entries_reconciled": n_raw_entries,
        "raw_entry_ids_sha256": raw_ids_sha256,
        "source_accounting_reconciled": reconciled_src_acc,
        "n_parse_failure_entries": n_parse_failure_entries,
        "global_loc_sources_complete": derived_global_loc_complete and len(aux_loc_contradictions) == 0,
        "global_scat_sources_complete": derived_global_scat_complete and len(aux_scat_contradictions) == 0,
        "all_in_frame_e1_aux_complete": all_in_frame_loc_complete,
        "all_in_frame_e2_aux_complete": (all_in_frame_loc_complete and all_in_frame_scat_complete),
        "missing_per_entry_completeness_ids": missing_entry_keys,
        "framework_reconciliation_contradictions": frame_contradictions,
        "auxiliary_loc_reconciliation_contradictions": aux_loc_contradictions,
        "auxiliary_scat_reconciliation_contradictions": aux_scat_contradictions,
        "per_entry_derived": per_entry_derived,
        "queried_sources": dict(qs),
    }


def extract_automated_auxiliary_records_for_entry(
    *,
    entry_id: str,
    method: str,
    retrieval_utc: str,
    primary_doi: Optional[str],
    primary_pmid: Optional[str],
    rcsb_related_dbs: Sequence[Dict[str, Any]],
    sasbdb_matches: Sequence[Dict[str, Any]],
    bmrb_ids: Sequence[str],
    epmc_abstracts: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    eid = str(entry_id).upper()
    norm_doi = str(primary_doi or "").strip().lower()
    norm_pmid = str(primary_pmid or "").strip()
    loc_recs: List[Dict[str, Any]] = []
    scat_recs: List[Dict[str, Any]] = []

    all_bmrb: Set[str] = {str(x).strip() for x in bmrb_ids if str(x).strip()}
    seen_rcsb_sas: Set[str] = set()
    for rel in rcsb_related_dbs:
        dbn = str(rel.get("db_name", "")).strip().upper()
        dbid = str(rel.get("db_id", "")).strip().upper()
        if dbn == "BMRB" and dbid:
            all_bmrb.add(dbid)
        elif dbn == "SASBDB" and dbid and dbid not in seen_rcsb_sas:
            seen_rcsb_sas.add(dbid)
            scat_recs.append({
                "record_id": f"RCSB_REL_SASBDB:{dbid}",
                "stable_record_key": f"SASBDB:{dbid}",
                "source_db": "RCSB_RELATED_DB",
                "source_timestamp": retrieval_utc,
                "evidence_origin": "sasbdb_rcsb_crossref",
                "adjudication_mode": "automated_metadata_only",
                "forward_circular": None, "reverse_circular": None,
                "same_construct_verified": None, "same_state_verified": None,
                "correspondence_verified": None, "auditable_continuous_q_block": None,
            })

    for bid in sorted(all_bmrb):
        loc_recs.append({
            "record_id": f"BMRB:{bid}",
            "stable_record_key": f"BMRB:{bid}",
            "source_db": "BMRB",
            "source_timestamp": retrieval_utc,
            "evidence_origin": "bmrb_metadata",
            "adjudication_mode": "automated_metadata_only",
            "forward_circular": None, "reverse_circular": None,
            "same_construct_verified": None, "same_state_verified": None,
            "correspondence_verified": None,
            "same_deposition_nmr_bmrb_link": (method == "NMR"),
        })

    for sm in sorted(sasbdb_matches, key=lambda x: str(x.get("code", ""))):
        code = str(sm.get("code", "")).strip().upper()
        if not code:
            continue
        sm_pdbs = {str(x).upper() for x in (sm.get("pdb_ids") or [])}
        sm_dois = {str(x).strip().lower() for x in (sm.get("dois") or []) if str(x).strip()}
        sm_pmids = {str(x).strip() for x in (sm.get("pmids") or []) if str(x).strip()}
        same_pub = (bool(norm_doi) and norm_doi in sm_dois) or (bool(norm_pmid) and norm_pmid in sm_pmids)
        same_dep_overlap = (eid in sm_pdbs) and same_pub
        scat_recs.append({
            "record_id": f"SASBDB:{code}",
            "stable_record_key": f"SASBDB:{code}",
            "source_db": "SASBDB",
            "source_timestamp": retrieval_utc,
            "evidence_origin": "sasbdb_rest_metadata",
            "adjudication_mode": "automated_metadata_only",
            "forward_circular": None, "reverse_circular": None,
            "same_construct_verified": None, "same_state_verified": None,
            "correspondence_verified": None,
            "auditable_continuous_q_block": None,
            "has_q_range_summary_metadata": bool(sm.get("has_q_range_metadata", False)),
            "same_deposition_citation_overlap": same_dep_overlap,
            "match_basis": list(sm.get("match_basis") or []),
        })

    for art in sorted(epmc_abstracts, key=lambda x: str(x.get("stable_key") or x.get("pmid") or x.get("doi") or "")):
        aid = str(art.get("stable_key") or art.get("pmid") or art.get("doi") or "UNKNOWN").strip()
        text = f"{art.get('title', '')} {art.get('abstract', '')}"
        if any(p.search(text) for p in LOC_MENTION_PATTERNS):
            loc_recs.append({
                "record_id": f"EPMC_LOC:{aid}",
                "stable_record_key": f"EPMC_LOC:{aid}",
                "source_db": "EuropePMC",
                "source_timestamp": retrieval_utc,
                "evidence_origin": "europepmc_metadata_mention",
                "adjudication_mode": "automated_metadata_only",
                "forward_circular": None, "reverse_circular": None,
                "same_construct_verified": None, "same_state_verified": None,
                "correspondence_verified": None,
            })
        if any(p.search(text) for p in SCAT_MENTION_PATTERNS):
            scat_recs.append({
                "record_id": f"EPMC_SCAT:{aid}",
                "stable_record_key": f"EPMC_SCAT:{aid}",
                "source_db": "EuropePMC",
                "source_timestamp": retrieval_utc,
                "evidence_origin": "europepmc_metadata_mention",
                "adjudication_mode": "automated_metadata_only",
                "forward_circular": None, "reverse_circular": None,
                "same_construct_verified": None, "same_state_verified": None,
                "correspondence_verified": None, "auditable_continuous_q_block": None,
            })

    return loc_recs, scat_recs




# ============================================================================
# End-to-End Deterministic Gate 0A Census Core (`v4`)
# ============================================================================

def run_gate0a_census_core(
    *,
    snapshot_date_iso: str,
    retrieval_utc: str,
    raw_entries: Sequence[Dict[str, Any]],
    retrieval_completeness: Dict[str, Any],
    ncbi_parents: Dict[int, int],
    historical_entry_ids: Sequence[str],
    entry_prot_entities: Dict[str, Sequence[str]],
    s_entity_edges: Sequence[Tuple[str, str]],
    p_entity_edges: Sequence[Tuple[str, str]],
    protein_graph_complete: Optional[bool] = None,
    cmscan_step_completed: Optional[bool] = None,
    entry_rfam_families: Optional[Dict[str, Sequence[str]]] = None,
    rna_rfam_status_by_entry: Optional[Dict[str, str]] = None,
    unscreened_short_rna_entries: Optional[Sequence[str]] = None,
    same_complex_groups: Optional[Sequence[Dict[str, Any]]] = None,
    extra_confirmed_pairwise_edges: Optional[Sequence[Tuple[str, str]]] = None,
    extra_unresolved_pairwise_edges: Optional[Sequence[Tuple[str, str]]] = None,
    scenario_constraints: Optional[Sequence[Dict[str, Any]]] = None,
    allowed_control_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    forbidden_control_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    conditional_independence_attestation_e1: Optional[Dict[str, Any]] = None,
    conditional_independence_attestation_e2: Optional[Dict[str, Any]] = None,
    nonstd_ccd_heavy_atom_counts: Optional[Dict[str, int]] = None,
    adjudication_manifest: Optional[Dict[str, Any]] = None,
    authorized_capture_date_iso: Optional[str] = None,
    max_worklist_items: int = DEFAULT_MAX_WORKLIST_ITEMS,
    exact_feasibility_step_cap: int = EXACT_FEASIBILITY_STEP_CAP,
) -> Dict[str, Any]:
    """Pure deterministic Gate 0A v4 census core with unified canonical maps, conservation checks, & feasibility-proven projection."""
    validate_snapshot_date_strict(snapshot_date_iso, authorized_capture_date_iso=authorized_capture_date_iso)

    # 0. Canonicalize all entry-keyed input maps ONCE at entry (rejecting alias collisions!) (`#1 §393.4`)
    canon_prot_entities = _canonicalize_str_seq_map(entry_prot_entities, map_name="entry_prot_entities", uppercase_values=True)
    canon_rfam_families = _canonicalize_str_seq_map(entry_rfam_families, map_name="entry_rfam_families", uppercase_values=True)
    canon_rfam_status_raw = canonicalize_entry_keyed_map(rna_rfam_status_by_entry, map_name="rna_rfam_status_by_entry")
    canon_rfam_status: Dict[str, str] = {}
    for ck, sval in canon_rfam_status_raw.items():
        if not isinstance(sval, str) or sval.strip() not in ALLOWED_RFAM_STATUSES:
            raise Gate0AInputError(f"ERR_BAD_RFAM_STATUS:{ck}={sval!r}")
        canon_rfam_status[ck] = sval.strip()

    adj_by_entry: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: {"localization": [], "scattering": []})
    all_adj_records: List[Dict[str, Any]] = []
    if adjudication_manifest is not None:
        if not isinstance(adjudication_manifest, dict) or adjudication_manifest.get("schema") != ADJUDICATION_MANIFEST_SCHEMA:
            raise Gate0ARegistryError("ERR_BAD_ADJUDICATION_SCHEMA", {"schema": adjudication_manifest.get("schema") if isinstance(adjudication_manifest, dict) else None})
        for rec in adjudication_manifest.get("records") or []:
            eid = str(rec.get("entry_id") or "").strip().upper()
            mod = str(rec.get("modality") or "").strip()
            if not eid or mod not in ("localization", "scattering"):
                raise Gate0ARegistryError("ERR_BAD_ADJUDICATION_RECORD", {"entry_id": eid, "modality": mod})
            rec_copy = dict(rec)
            adj_by_entry[eid][mod].append(rec_copy)
            all_adj_records.append(rec_copy)

    # 1. Evaluate common eligibility frame & count RETRIEVAL_OR_PARSE_FAILURE entries
    elig_by_id: Dict[str, Dict[str, Any]] = {}
    n_parse_fail = 0
    for raw in sorted(raw_entries, key=lambda x: str(x["entry_id"]).upper()):
        elig = evaluate_entry_eligibility_frame(
            raw, snapshot_date_iso=snapshot_date_iso, ncbi_parents=ncbi_parents,
            nonstd_ccd_heavy_atom_counts=nonstd_ccd_heavy_atom_counts,
            authorized_capture_date_iso=authorized_capture_date_iso,
        )
        if elig["entry_id"] in elig_by_id:
            raise Gate0AInputError(f"ERR_DUPLICATE_RAW_ENTRY_ID:{elig['entry_id']}")
        elig_by_id[elig["entry_id"]] = elig
        if elig["exclusion_kind"] == "RETRIEVAL_OR_PARSE_FAILURE":
            n_parse_fail += 1

    all_raw_ids = sorted(elig_by_id.keys())
    in_frame_raw_ids = sorted(eid for eid, el in elig_by_id.items() if el["in_frame"])
    in_frame_raw_set = set(in_frame_raw_ids)

    # 2. STRICT itemized framework & auxiliary completeness conservation (`#1 §393.4`, `#2 #3`)
    comp_ledger = derive_retrieval_completeness_strict(
        retrieval_completeness,
        in_frame_ids=in_frame_raw_ids,
        n_parse_failure_entries=n_parse_fail,
        raw_entry_ids=all_raw_ids,
    )
    frame_complete = comp_ledger["frame_complete"]
    aux_e1_complete = comp_ledger["all_in_frame_e1_aux_complete"]
    aux_e2_complete = comp_ledger["all_in_frame_e2_aux_complete"]

    orphan_or_out_of_frame_adjudications = [
        {"entry_id": str(r["entry_id"]).upper(), "modality": r["modality"], "stable_record_key": r.get("stable_record_key") or r.get("record_id"),
         "reason": ("ENTRY_NOT_IN_RAW_INPUT" if str(r["entry_id"]).upper() not in elig_by_id else "ENTRY_OUT_OF_FRAME")}
        for r in all_adj_records
        if str(r["entry_id"]).upper() not in in_frame_raw_set
    ]

    # 3. Exact `#7B` protein de-exposure `R1..R4` consuming validated canonical `canon_prot_entities`
    exposure_audit = compute_exact_card7b_r1_to_r4_exposure(
        target_entry_ids=in_frame_raw_ids,
        entry_prot_entities=canon_prot_entities,
        historical_entry_ids=historical_entry_ids,
        s_entity_edges=s_entity_edges,
        p_entity_edges=p_entity_edges,
        protein_graph_complete=protein_graph_complete,
    )
    derived_prot_graph_complete = bool(exposure_audit["protein_graph_complete"])
    per_entry_exp = exposure_audit["per_entry_exposure"]

    # 4. Separate RNA Rfam 14.9 audit with full status / family-list / short-RNA cross-reconciliation (`#1 §393.4`, `#2 #3`)
    h_set_upper = {str(x).strip().upper() for x in historical_entry_ids if str(x).strip()}
    h_rfams: Set[str] = set()
    for he in h_set_upper:
        for rf in canon_rfam_families.get(he, ()):
            h_rfams.add(rf)
    short_rna_set = {str(x).strip().upper() for x in (unscreened_short_rna_entries or ()) if str(x).strip()}

    rna_audit_by_entry: Dict[str, Dict[str, Any]] = {}
    rfam_contradictions: List[Dict[str, Any]] = []
    n_rfam_failed_or_missing = 0
    n_short_rna_unscreened = 0

    for eid in in_frame_raw_ids:
        has_fam_key = (eid in canon_rfam_families)
        rfams = canon_rfam_families.get(eid, [])
        in_short = (eid in short_rna_set)
        entry_contras: List[str] = []

        if eid in canon_rfam_status:
            st_r = canon_rfam_status[eid]
            if st_r == "RFAM_HIT" and len(rfams) == 0:
                entry_contras.append("RFAM_HIT_WITHOUT_FAMILY_MEMBERS")
            if st_r == "RFAM_NO_HIT" and len(rfams) > 0:
                entry_contras.append("RFAM_NO_HIT_WITH_NONEMPTY_FAMILIES")
            if in_short and st_r in ("RFAM_HIT", "RFAM_NO_HIT"):
                entry_contras.append("EXPLICIT_RFAM_STATUS_CONFLICTS_WITH_UNSCREENED_SHORT_RNA")
            if st_r in ("RFAM_NOT_RUN_OR_FAILED", "RFAM_UNSCREENED_TOO_SHORT_LT_10NT") and len(rfams) > 0:
                entry_contras.append(f"{st_r}_WITH_NONEMPTY_FAMILIES")
        elif in_short:
            st_r = "RFAM_UNSCREENED_TOO_SHORT_LT_10NT"
            if len(rfams) > 0:
                entry_contras.append("UNSCREENED_SHORT_RNA_WITH_NONEMPTY_FAMILIES")
        elif has_fam_key:
            st_r = "RFAM_HIT" if rfams else "RFAM_NO_HIT"
        else:
            st_r = "RFAM_NOT_RUN_OR_FAILED"

        if st_r == "RFAM_NOT_RUN_OR_FAILED":
            n_rfam_failed_or_missing += 1
        elif st_r == "RFAM_UNSCREENED_TOO_SHORT_LT_10NT":
            n_short_rna_unscreened += 1
        if entry_contras:
            rfam_contradictions.append({"entry_id": eid, "rfam_status": st_r, "rfam_families": rfams, "in_short_rna_set": in_short, "contradictions": entry_contras})

        rna_audit_by_entry[eid] = {
            "rfam_status": st_r,
            "rfam_families": rfams,
            "shares_rfam_with_historical_80": sorted(set(rfams) & h_rfams),
            "has_unscreened_short_rna": (st_r == "RFAM_UNSCREENED_TOO_SHORT_LT_10NT" or in_short),
            "reconciliation_contradictions": entry_contras,
        }

    n_h80_rfam_assessed = sum(1 for he in h_set_upper if he in canon_rfam_families)
    n_h80_rfam_missing = max(0, len(h_set_upper) - n_h80_rfam_assessed)
    h80_rfam_cov_status = (
        "COMPLETE_80" if (len(h_set_upper) > 0 and n_h80_rfam_missing == 0)
        else ("NOT_ASSESSED" if n_h80_rfam_assessed == 0 else "PARTIAL")
    )
    n_rfam_contradictions = len(rfam_contradictions)
    rna_rfam_complete = (n_rfam_failed_or_missing == 0 and n_short_rna_unscreened == 0 and n_rfam_contradictions == 0) and (cmscan_step_completed is not False)
    conflict_graph_complete = derived_prot_graph_complete and rna_rfam_complete

    # 5. Prepare entries & build 4x4 Cartesian registry (tracking exact EuropePMC delivery to automated extractor!)
    prepared_entries: List[Dict[str, Any]] = []
    epmc_abstracts_delivered_to_extractor = 0
    epmc_delivered_pair_keys: List[List[str]] = []
    epmc_auto_loc_hits_total = 0
    epmc_auto_scat_hits_total = 0
    for raw in sorted(raw_entries, key=lambda x: str(x["entry_id"]).upper()):
        eid = str(raw["entry_id"]).upper()
        elig = elig_by_id[eid]
        if elig["in_frame"]:
            pe_d = comp_ledger["per_entry_derived"][eid]
            ep_abs = raw.get("epmc_abstracts") or []
            epmc_abstracts_delivered_to_extractor += len(ep_abs)
            for art_e in ep_abs:
                skey_e = str(art_e.get("stable_key") or art_e.get("pmid") or art_e.get("doi") or "UNKNOWN").strip()
                epmc_delivered_pair_keys.append([eid, skey_e])
            auto_loc, auto_scat = extract_automated_auxiliary_records_for_entry(
                entry_id=eid, method=elig["method"], retrieval_utc=retrieval_utc,
                primary_doi=raw.get("primary_doi"), primary_pmid=raw.get("primary_pmid"),
                rcsb_related_dbs=raw.get("rcsb_related_dbs") or [],
                sasbdb_matches=raw.get("sasbdb_matches") or [],
                bmrb_ids=raw.get("bmrb_ids") or [],
                epmc_abstracts=ep_abs,
            )
            epmc_auto_loc_hits_total += sum(1 for r_a in auto_loc if r_a.get("source_db") == "EuropePMC")
            epmc_auto_scat_hits_total += sum(1 for r_a in auto_scat if r_a.get("source_db") == "EuropePMC")
            loc_recs = list(auto_loc) + list(adj_by_entry[eid]["localization"])
            scat_recs = list(auto_scat) + list(adj_by_entry[eid]["scattering"])
            loc_c, scat_c = pe_d["localization_complete"], pe_d["scattering_complete"]
            loc_inc, scat_inc = pe_d["localization_incomplete_sources"], pe_d["scattering_incomplete_sources"]
        else:
            loc_c = scat_c = True
            loc_inc = scat_inc = []
            loc_recs, scat_recs = [], []

        prepared_entries.append({
            **elig,
            "loc_retrieval_complete": loc_c,
            "scat_retrieval_complete": scat_c,
            "loc_incomplete_sources": loc_inc,
            "scat_incomplete_sources": scat_inc,
            "graph_exposure_by_rule": per_entry_exp.get(eid, {f"{r}_status": "EXPOSURE_UNKNOWN" for r in ALLOWED_GRAPH_RULES}),
            "rna_rfam_audit": rna_audit_by_entry.get(eid),
            "control_cluster_id": raw.get("control_cluster_id"),
            "loc_control_state": raw.get("loc_control_state"),
            "scat_control_state": raw.get("scat_control_state"),
            "representative_sort_key": raw.get("representative_sort_key") or eid,
            "localization_records": loc_recs,
            "scattering_records": scat_recs,
        })

    registry = build_cartesian_registry(prepared_entries, authorized_capture_date_iso=authorized_capture_date_iso)
    in_frame_recs = registry["in_frame_records"]
    in_frame_ids = [r["entry_id"] for r in in_frame_recs]
    known_protocol_oof_ids = [r["entry_id"] for r in registry["out_of_frame_excluded"] if r.get("exclusion_kind") == "PROTOCOL_EXCLUSION"]

    # Consume ONLY the single validated canonical maps `canon_prot_entities` & `canon_rfam_families`!
    feat_groups, conf_pairs, unres_pairs = build_conflict_feature_groups_and_edges(
        in_frame_entry_ids=in_frame_ids,
        entry_prot_entities=canon_prot_entities,
        s_entity_edges=s_entity_edges,
        p_entity_edges=p_entity_edges,
        entry_rfam_families=canon_rfam_families,
        same_complex_groups=same_complex_groups,
        extra_confirmed_pairwise_edges=extra_confirmed_pairwise_edges,
        extra_unresolved_pairwise_edges=extra_unresolved_pairwise_edges,
    )
    sc_constraints = list(scenario_constraints or ())

    # 6. Overall descriptive denominators & routing (NOT primary — R2 is primary!)
    overall_e1_denoms = solve_four_denominators_for_question(
        in_frame_recs, question="E1", stratum_entry_ids=None,
        confirmed_feature_groups=feat_groups, confirmed_pairwise_edges=conf_pairs,
        unresolved_pairwise_edges=unres_pairs, scenario_constraints=sc_constraints,
        allowed_control_pairs=allowed_control_pairs, forbidden_control_pairs=forbidden_control_pairs,
        known_out_of_frame_ids=known_protocol_oof_ids,
        exact_feasibility_step_cap=exact_feasibility_step_cap,
    )
    overall_e2_denoms = solve_four_denominators_for_question(
        in_frame_recs, question="E2", stratum_entry_ids=None,
        confirmed_feature_groups=feat_groups, confirmed_pairwise_edges=conf_pairs,
        unresolved_pairwise_edges=unres_pairs, scenario_constraints=sc_constraints,
        allowed_control_pairs=allowed_control_pairs, forbidden_control_pairs=forbidden_control_pairs,
        known_out_of_frame_ids=known_protocol_oof_ids,
        exact_feasibility_step_cap=exact_feasibility_step_cap,
    )
    overall_e1_route = route_gate0a_question(
        overall_e1_denoms, stratum_name="overall_all_exposure",
        frame_retrieval_complete=frame_complete, auxiliary_retrieval_complete=aux_e1_complete,
        conflict_graph_complete=conflict_graph_complete,
        conditional_independence_attestation=conditional_independence_attestation_e1,
    )
    overall_e2_route = route_gate0a_question(
        overall_e2_denoms, stratum_name="overall_all_exposure",
        frame_retrieval_complete=frame_complete, auxiliary_retrieval_complete=aux_e2_complete,
        conflict_graph_complete=conflict_graph_complete,
        conditional_independence_attestation=conditional_independence_attestation_e2,
    )

    # 7. Method stratification — GLOBAL-FEASIBILITY-PROVEN PROJECTION
    by_method: Dict[str, Any] = {}
    for meth in ALLOWED_METHODS:
        sub_ids = [r["entry_id"] for r in in_frame_recs if r["method"] == meth]
        sub_e1 = solve_four_denominators_for_question(
            in_frame_recs, question="E1", stratum_entry_ids=sub_ids,
            confirmed_feature_groups=feat_groups, confirmed_pairwise_edges=conf_pairs,
            unresolved_pairwise_edges=unres_pairs, scenario_constraints=sc_constraints,
            allowed_control_pairs=allowed_control_pairs, forbidden_control_pairs=forbidden_control_pairs,
            known_out_of_frame_ids=known_protocol_oof_ids,
            exact_feasibility_step_cap=exact_feasibility_step_cap,
        )
        sub_e2 = solve_four_denominators_for_question(
            in_frame_recs, question="E2", stratum_entry_ids=sub_ids,
            confirmed_feature_groups=feat_groups, confirmed_pairwise_edges=conf_pairs,
            unresolved_pairwise_edges=unres_pairs, scenario_constraints=sc_constraints,
            allowed_control_pairs=allowed_control_pairs, forbidden_control_pairs=forbidden_control_pairs,
            known_out_of_frame_ids=known_protocol_oof_ids,
            exact_feasibility_step_cap=exact_feasibility_step_cap,
        )
        by_method[meth] = {
            "n_in_frame_entries": len(sub_ids),
            "decision_authority": "STRATIFIED_DESCRIPTIVE_ONLY_NEVER_SUMMED_ACROSS_METHODS",
            "E1_denominators": sub_e1,
            "E2_denominators": sub_e2,
            "E1_routing": route_gate0a_question(
                sub_e1, stratum_name=f"method_{meth}",
                frame_retrieval_complete=frame_complete, auxiliary_retrieval_complete=aux_e1_complete,
                conflict_graph_complete=conflict_graph_complete,
                conditional_independence_attestation=conditional_independence_attestation_e1,
            ),
            "E2_routing": route_gate0a_question(
                sub_e2, stratum_name=f"method_{meth}",
                frame_retrieval_complete=frame_complete, auxiliary_retrieval_complete=aux_e2_complete,
                conflict_graph_complete=conflict_graph_complete,
                conditional_independence_attestation=conditional_independence_attestation_e2,
            ),
        }

    # 8. Protein de-exposure stratification R1..R4 — GLOBAL-FEASIBILITY-PROVEN PROJECTION, R2 PRIMARY!
    by_deexposure_rule: Dict[str, Any] = {}
    for rule in ALLOWED_GRAPH_RULES:
        st_key = f"{rule}_status"
        unexp_ids = [r["entry_id"] for r in in_frame_recs if r["graph_exposure_by_rule"].get(st_key) == "UNEXPOSED"]
        exp_ids = [r["entry_id"] for r in in_frame_recs if r["graph_exposure_by_rule"].get(st_key) == "EXPOSED"]
        unk_ids = [r["entry_id"] for r in in_frame_recs if r["graph_exposure_by_rule"].get(st_key) not in ("UNEXPOSED", "EXPOSED")]
        rule_exposure_complete = derived_prot_graph_complete and (len(unk_ids) == 0)

        sub_e1 = solve_four_denominators_for_question(
            in_frame_recs, question="E1", stratum_entry_ids=unexp_ids,
            confirmed_feature_groups=feat_groups, confirmed_pairwise_edges=conf_pairs,
            unresolved_pairwise_edges=unres_pairs, scenario_constraints=sc_constraints,
            allowed_control_pairs=allowed_control_pairs, forbidden_control_pairs=forbidden_control_pairs,
            known_out_of_frame_ids=known_protocol_oof_ids,
            exact_feasibility_step_cap=exact_feasibility_step_cap,
        )
        sub_e2 = solve_four_denominators_for_question(
            in_frame_recs, question="E2", stratum_entry_ids=unexp_ids,
            confirmed_feature_groups=feat_groups, confirmed_pairwise_edges=conf_pairs,
            unresolved_pairwise_edges=unres_pairs, scenario_constraints=sc_constraints,
            allowed_control_pairs=allowed_control_pairs, forbidden_control_pairs=forbidden_control_pairs,
            known_out_of_frame_ids=known_protocol_oof_ids,
            exact_feasibility_step_cap=exact_feasibility_step_cap,
        )
        by_deexposure_rule[rule] = {
            "decision_authority": ("PRIMARY_DECISION_LAYER" if rule == "R2" else "SENSITIVITY_COMPARATOR_ONLY_NEVER_SUMMED"),
            "n_in_frame_unexposed_entries": len(unexp_ids),
            "n_in_frame_exposed_entries": len(exp_ids),
            "n_in_frame_exposure_unknown_entries": len(unk_ids),
            "exposure_unknown_entry_ids": unk_ids,
            "unexposed_E1_denominators": sub_e1,
            "unexposed_E2_denominators": sub_e2,
            "unexposed_E1_routing": route_gate0a_question(
                sub_e1, stratum_name=f"{rule}_unexposed",
                frame_retrieval_complete=(frame_complete and rule_exposure_complete),
                auxiliary_retrieval_complete=aux_e1_complete,
                conflict_graph_complete=(conflict_graph_complete and rule_exposure_complete),
                conditional_independence_attestation=conditional_independence_attestation_e1,
            ),
            "unexposed_E2_routing": route_gate0a_question(
                sub_e2, stratum_name=f"{rule}_unexposed",
                frame_retrieval_complete=(frame_complete and rule_exposure_complete),
                auxiliary_retrieval_complete=aux_e2_complete,
                conflict_graph_complete=(conflict_graph_complete and rule_exposure_complete),
                conditional_independence_attestation=conditional_independence_attestation_e2,
            ),
        }

    # 9. Complete bounded worklist (including E2 pair-level tickets, Rfam & coverage contradictions!)
    worklist_items: List[Dict[str, Any]] = []
    counts_by_kind: Dict[str, int] = defaultdict(int)
    for r in in_frame_recs:
        eid = r["entry_id"]
        for mod_key, mod_lbl, q_aff in (("localization_adjudication", "localization", ["E1", "E2"]), ("scattering_adjudication", "scattering", ["E2"])):
            for u_item in r[mod_key]["unresolved_evidence_items"]:
                worklist_items.append({
                    "item_kind": "UNRESOLVED_EVIDENCE_RECORD",
                    "entry_id": eid, "method": r["method"], "modality": mod_lbl,
                    "stable_record_key": u_item["stable_record_key"],
                    "quarantined_conflict": bool(u_item.get("quarantined_conflict", False)),
                    "reason": u_item["reason"], "affected_questions": q_aff,
                    "entry_winning_status": r["localization_status"] if mod_lbl == "localization" else r["scattering_status"],
                })
        if r["e2_compat_status"] == "E2_COMPAT_UNVERIFIED":
            unv_pairs = r.get("e2_unverified_candidate_pairs") or []
            if unv_pairs:
                for up in unv_pairs:
                    worklist_items.append({
                        "item_kind": "UNVERIFIED_E2_CROSS_MODALITY_COMPATIBILITY",
                        "entry_id": eid, "method": r["method"], "modality": "E2_joint",
                        "loc_stable_record_key": up["loc_stable_record_key"],
                        "scat_stable_record_key": up["scat_stable_record_key"],
                        "pair_status": up["pair_status"],
                        "affected_questions": ["E2"], "reason": "E2_PAIR_COMPAT_UNVERIFIED",
                    })
            else:
                worklist_items.append({
                    "item_kind": "UNVERIFIED_E2_CROSS_MODALITY_COMPATIBILITY",
                    "entry_id": eid, "method": r["method"], "modality": "E2_joint",
                    "affected_questions": ["E2"], "reason": "E2_COMPAT_UNVERIFIED",
                })
        for inv_e2 in (r.get("e2_invalid_or_unsubstantiated_rulings") or []):
            worklist_items.append({
                "item_kind": "INVALID_OR_UNSUBSTANTIATED_E2_RULING",
                "entry_id": eid, "method": r["method"], "modality": "E2_joint",
                **inv_e2, "affected_questions": ["E2"],
            })
        if r["e1_question_eligibility"] in ("VERIFIED", "UNRESOLVED") and (r["loc_control_state"] == "UNKNOWN" or r["control_cluster_id"] is None):
            worklist_items.append({
                "item_kind": "UNKNOWN_CONTROL_OR_CLUSTER",
                "entry_id": eid, "method": r["method"], "modality": "localization",
                "control_state": r["loc_control_state"], "control_cluster_id": r["control_cluster_id"],
                "affected_questions": ["E1"], "reason": "CONTROL_LEGALITY_OR_CLUSTER_UNKNOWN",
            })
        if r["e2_question_eligibility"] in ("VERIFIED", "UNRESOLVED") and (r["scat_control_state"] == "UNKNOWN" or r["control_cluster_id"] is None):
            worklist_items.append({
                "item_kind": "UNKNOWN_CONTROL_OR_CLUSTER",
                "entry_id": eid, "method": r["method"], "modality": "scattering",
                "control_state": r["scat_control_state"], "control_cluster_id": r["control_cluster_id"],
                "affected_questions": ["E2"], "reason": "CONTROL_LEGALITY_OR_CLUSTER_UNKNOWN",
            })
        ra = r.get("rna_rfam_audit") or {}
        if ra.get("rfam_status") in ("RFAM_UNSCREENED_TOO_SHORT_LT_10NT", "RFAM_NOT_RUN_OR_FAILED"):
            worklist_items.append({
                "item_kind": "UNSCREENED_OR_FAILED_RNA_HOMOLOGY",
                "entry_id": eid, "method": r["method"], "rfam_status": ra.get("rfam_status"),
                "affected_questions": ["E1", "E2"], "reason": "RNA_CONFLICT_UNSCREENED_OR_FAILED",
            })
        if ra.get("reconciliation_contradictions"):
            worklist_items.append({
                "item_kind": "RFAM_EVIDENCE_CONTRADICTION",
                "entry_id": eid, "method": r["method"], "rfam_status": ra.get("rfam_status"),
                "contradictions": ra["reconciliation_contradictions"],
                "affected_questions": ["E1", "E2"], "reason": ";".join(ra["reconciliation_contradictions"]),
            })
    for c_msg in (
        comp_ledger["framework_reconciliation_contradictions"]
        + comp_ledger["auxiliary_loc_reconciliation_contradictions"]
        + comp_ledger["auxiliary_scat_reconciliation_contradictions"]
    ):
        worklist_items.append({
            "item_kind": "COVERAGE_RECONCILIATION_CONTRADICTION",
            "affected_questions": ["E1", "E2"], "reason": c_msg,
        })
    for u, v in unres_pairs:
        worklist_items.append({"item_kind": "UNRESOLVED_CONFLICT_EDGE", "edge": [u, v], "affected_questions": ["E1", "E2"], "reason": "UNRESOLVED_CONFLICT_OR_SOURCE_EDGE"})
    for idx_c, sc in enumerate(sc_constraints):
        worklist_items.append({"item_kind": "SCENARIO_COUPLING_CONSTRAINT", "constraint_index": idx_c, "constraint_kind": sc.get("kind"), "affected_questions": ["E1", "E2"]})

    for it in worklist_items:
        counts_by_kind[it["item_kind"]] += 1
    worklist_truncated = len(worklist_items) > max_worklist_items

    # Mutually exclusive per-ID reconciliation: explicitly separates DELIVERED SUBSET vs FULL-WINDOW RCSB_SEARCH set S
    # (`Codex #1 §433.3 / §439.3`, `Codex #2 §265 III #4 / §269 #1`)!
    oof_recs = registry["out_of_frame_excluded"]
    n_oof_proto = sum(1 for r in oof_recs if r.get("exclusion_kind") == "PROTOCOL_EXCLUSION")
    n_oof_parse = sum(1 for r in oof_recs if r.get("exclusion_kind") == "RETRIEVAL_OR_PARSE_FAILURE")
    outside_meth_counts: Dict[str, int] = defaultdict(int)
    n_oof_outside_meth = 0
    for r in oof_recs:
        if r.get("exclusion_kind") == "PROTOCOL_EXCLUSION":
            m_tags = [
                str(rs).split("EXCLUDED_OUTSIDE_SINGLE_METHOD_STRATA:", 1)[1]
                for rs in (r.get("exclusion_reasons") or [])
                if isinstance(rs, str) and rs.startswith("EXCLUDED_OUTSIDE_SINGLE_METHOD_STRATA:")
            ]
            if m_tags:
                n_oof_outside_meth += 1
                outside_meth_counts[m_tags[0]] += 1

    n_deliv = len(elig_by_id)
    n_in_f = len(in_frame_recs)
    qs_cur = comp_ledger["queried_sources"]
    s_acc_cur = comp_ledger["source_accounting_reconciled"]
    srch_st = qs_cur.get("RCSB_SEARCH")
    gql_st = qs_cur.get("RCSB_GRAPHQL")
    srch_rec = s_acc_cur.get("RCSB_SEARCH") if isinstance(s_acc_cur.get("RCSB_SEARCH"), dict) else {}
    srch_uc = srch_rec.get("unique_count")
    srch_sha = srch_rec.get("unique_keys_sha256")
    fw_contras = comp_ledger["framework_reconciliation_contradictions"]

    if srch_st == "COMPLETE_ZERO":
        n_search_S: Optional[int] = (0 if srch_uc is None else srch_uc)
        if n_search_S == 0 and n_deliv == 0 and gql_st == "COMPLETE_ZERO" and len(fw_contras) == 0:
            fw_status = "VERIFIED_EMPTY_WINDOW"
            n_undeliv: Optional[int] = 0
            fw_all_deliv = True
            fw_4way_ok = True
        else:
            fw_status = "FRAMEWORK_CONTRADICTION_WITH_SEARCH"
            n_undeliv = None
            fw_all_deliv = False
            fw_4way_ok = False
    elif srch_st == "COMPLETE_HITS" and isinstance(srch_uc, int) and not isinstance(srch_uc, bool) and srch_uc > 0:
        n_search_S = srch_uc
        if (
            gql_st in COMPLETE_SOURCE_STATUSES
            and n_deliv == n_search_S
            and len(fw_contras) == 0
            and (srch_sha is None or srch_sha == comp_ledger["raw_entry_ids_sha256"])
        ):
            fw_status = "FULL_WINDOW_ALL_DELIVERED"
            n_undeliv = 0
            fw_all_deliv = True
            fw_4way_ok = (n_in_f + n_oof_proto + n_oof_parse == n_search_S)
        elif n_deliv <= n_search_S:
            fw_status = "PARTIAL_OR_ZERO_DELIVERY_FROM_SEARCH"
            n_undeliv = n_search_S - n_deliv
            fw_all_deliv = False
            fw_4way_ok = (n_in_f + n_oof_proto + n_oof_parse + n_undeliv == n_search_S)
        else:
            fw_status = "FRAMEWORK_CONTRADICTION_DELIVERED_EXCEEDS_SEARCH"
            n_undeliv = None
            fw_all_deliv = False
            fw_4way_ok = False
    else:
        n_search_S = None
        n_undeliv = None
        fw_status = "SEARCH_INCOMPLETE_OR_UNACCOUNTED_WINDOW_TOTAL_UNKNOWN"
        fw_all_deliv = False
        fw_4way_ok = False

    disp_summary = {
        "delivered_subset_n_total": n_deliv,
        "n_in_frame": n_in_f,
        "n_proven_out_of_frame_protocol": n_oof_proto,
        "n_excluded_outside_single_method_strata": n_oof_outside_meth,
        "excluded_outside_single_method_by_methodology": dict(sorted(outside_meth_counts.items())),
        "n_delivered_parse_unresolved": n_oof_parse,
        "delivered_subset_conservation_verified": (n_in_f + n_oof_proto + n_oof_parse == n_deliv),
        "full_window_search_reconciliation_status": fw_status,
        "full_window_search_unique_ids_count": n_search_S,
        "full_window_search_unique_keys_sha256": srch_sha,
        "n_undelivered_from_search_unresolved": n_undeliv,
        "n_total_window_unresolved": ((n_oof_parse + n_undeliv) if n_undeliv is not None else None),
        "full_window_all_search_ids_delivered": fw_all_deliv,
        "full_window_four_way_conservation_verified": fw_4way_ok,
        "observability_rule_note": (
            "Post-exposure operational observability rule (`Gate 0A V1.9`, not backdated to Pre-Lock v1.0): "
            "explicitly separates delivered-subset conservation from 4-way full-window RCSB_SEARCH set S reconciliation "
            "(in_frame + protocol_oof + delivered_parse_unresolved + undelivered_from_search_unresolved == |S| when Search completes); "
            "only positive frozen enum {'integrative','computational'} with strict valid UTC release date, explicit 'exptl': null, "
            "and zero contradictions -> PROTOCOL_EXCLUSION (EXCLUDED_OUTSIDE_SINGLE_METHOD_STRATA:<methodology>); "
            "missing 'exptl' key, unrecognized/placeholder exptl.method, unrecognized/contradictory experimental_method, "
            "unknown/bad-type methodology, or malformed date/timestamp -> RETRIEVAL_OR_PARSE_FAILURE (frame_complete=False)."
        ),
    }

    return {
        "schema": "phase7_card8_gate0a_census_v1_9",
        "window_start_date": WINDOW_START_DATE,
        "snapshot_date_iso": snapshot_date_iso,
        "authorized_capture_date_iso": authorized_capture_date_iso,
        "retrieval_utc": retrieval_utc,
        "prior_metadata_encounters_separate": list(PRIOR_METADATA_ENCOUNTERS),
        "per_id_mutually_exclusive_disposition_summary": disp_summary,
        "retrieval_completeness_ledger": {
            **{k: v for k, v in comp_ledger.items() if k != "per_entry_derived"},
            "protein_graph_complete": derived_prot_graph_complete,
            "rna_rfam_complete": rna_rfam_complete,
            "n_rfam_contradictions": n_rfam_contradictions,
            "conflict_graph_complete": conflict_graph_complete,
            "sasbdb_scope_disclosure": dict(SASBDB_SCOPE_DISCLOSURE),
        },
        "scope_statement": "Counts and bounds apply strictly to the queried window and verified-complete databases as observed at retrieval UTC; missing/unretrieved or contradictory records NEVER count as zero; R2 is the primary de-exposure decision layer; Track 2B permanently excluded.",
        "exposure_audit_protein_only_R1_to_R4": exposure_audit,
        "separate_rna_rfam_audit": {
            "n_in_frame_entries": len(in_frame_raw_ids),
            "n_rfam_hit": sum(1 for v in rna_audit_by_entry.values() if v["rfam_status"] == "RFAM_HIT"),
            "n_rfam_no_hit": sum(1 for v in rna_audit_by_entry.values() if v["rfam_status"] == "RFAM_NO_HIT"),
            "n_unscreened_short_rna_lt_10nt": n_short_rna_unscreened,
            "n_rfam_not_run_or_failed": n_rfam_failed_or_missing,
            "n_rfam_contradictions": n_rfam_contradictions,
            "rfam_reconciliation_contradictions": rfam_contradictions,
            "historical_80_rfam_coverage_status": h80_rfam_cov_status,
            "n_historical_80_rfam_assessed": n_h80_rfam_assessed,
            "n_historical_80_rfam_missing": n_h80_rfam_missing,
            "scope_note": "rna_rfam_complete applies strictly to in-frame entries; when historical_80_rfam_coverage_status != COMPLETE_80, empty shares_rfam_with_historical_80 does NOT prove zero Rfam sharing with all historical-80 entries.",
            "epmc_delivery_to_extractor": {
                "entry_abstract_associations_delivered": epmc_abstracts_delivered_to_extractor,
                "entry_abstract_pairs_sha256": sha256_canonical(sorted(epmc_delivered_pair_keys)),
                "auto_loc_candidates_from_epmc": epmc_auto_loc_hits_total,
                "auto_scat_candidates_from_epmc": epmc_auto_scat_hits_total,
            },
            "per_entry": rna_audit_by_entry,
        },
        "orphan_or_out_of_frame_adjudications": orphan_or_out_of_frame_adjudications,
        "conflict_graph_summary": {
            "n_in_frame_entries": len(in_frame_ids),
            "conflict_graph_complete": conflict_graph_complete,
            "n_confirmed_feature_groups": len(feat_groups),
            "n_confirmed_pairwise_edges": len(conf_pairs),
            "n_unresolved_pairwise_edges": len(unres_pairs),
            "n_scenario_constraints": len(sc_constraints),
            "confirmed_feature_groups": feat_groups,
            "confirmed_pairwise_edges": [list(e) for e in conf_pairs],
            "unresolved_pairwise_edges": [list(e) for e in unres_pairs],
        },
        "cartesian_registry": registry,
        "overall_in_frame_all_exposure_strata": {
            "decision_authority": "DESCRIPTIVE_ALL_EXPOSURE_STRATA_NOT_PRIMARY",
            "E1_denominators": overall_e1_denoms,
            "E2_denominators": overall_e2_denoms,
            "E1_routing": overall_e1_route,
            "E2_routing": overall_e2_route,
        },
        "stratified_by_method": by_method,
        "stratified_by_deexposure_rule_R1_to_R4": by_deexposure_rule,
        "bounded_unresolved_adjudication_worklist": {
            "total_items": len(worklist_items),
            "counts_by_kind": dict(sorted(counts_by_kind.items())),
            "max_worklist_items_cap": max_worklist_items,
            "truncated": worklist_truncated,
            "unemitted_item_count": max(0, len(worklist_items) - max_worklist_items),
            "termination_criterion": (
                f"TRUNCATED_VIEW_ONLY: adjudicating only the {min(len(worklist_items), max_worklist_items)} emitted items CANNOT clear all unresolved items; all {len(worklist_items)} items (including {max(0, len(worklist_items) - max_worklist_items)} unemitted) must be adjudicated before claiming resolution."
                if worklist_truncated
                else f"Exhaustive adjudication of all {len(worklist_items)} unresolved items (0 unemitted)."
            ),
            "items": worklist_items[:max_worklist_items],
        },
    }

# Hardened Mockable REST / GraphQL Fetchers (`§391.4.4`)
# ============================================================================

RCSB_ENTRY_METADATA_GQL: str = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_accession_info { initial_release_date }
    exptl { method }
    rcsb_entry_info { polymer_entity_count structure_determination_methodology experimental_method }
    rcsb_primary_citation { pdbx_database_id_DOI pdbx_database_id_PubMed title }
    pdbx_database_related { db_name db_id content_type }
    pdbx_database_PDB_obs_spr { id pdb_id replace_pdb_id }
    assemblies {
      rcsb_assembly_container_identifiers { assembly_id }
      rcsb_assembly_info { polymer_entity_instance_count nonpolymer_entity_instance_count }
      pdbx_struct_assembly_gen { asym_id_list oper_expression }
      polymer_entity_instances {
        rcsb_polymer_entity_instance_container_identifiers { entity_id asym_id auth_asym_id }
      }
      nonpolymer_entity_instances {
        rcsb_nonpolymer_entity_instance_container_identifiers { asym_id }
      }
      branched_entity_instances {
        rcsb_branched_entity_instance_container_identifiers { asym_id }
      }
    }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers { entity_id asym_ids uniprot_ids }
      entity_poly { type pdbx_seq_one_letter_code pdbx_seq_one_letter_code_can }
      rcsb_entity_source_organism { ncbi_taxonomy_id }
      rcsb_cluster_membership { cluster_id identity }
      rcsb_polymer_entity_annotation { type annotation_id }
    }
  }
}
"""

RCSB_HISTORICAL_80_PROT_GQL: str = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    pdbx_database_PDB_obs_spr { id pdb_id replace_pdb_id }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers { entity_id uniprot_ids }
      entity_poly { type pdbx_seq_one_letter_code_can }
      rcsb_cluster_membership { cluster_id identity }
      rcsb_polymer_entity_annotation { type annotation_id }
    }
  }
}
"""


def fetch_rcsb_post_cutoff_rnp_ids(
    transport: Callable[..., Any],
    *,
    snapshot_date_iso: str,
    rows_per_page: int = 500,
    max_pages: int = 50,
    authorized_capture_date_iso: Optional[str] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Checks exact raw count == unique count == total_count AND strictly ascending sort order (`Codex #1 §391.4.4`)!"""
    d_snap = validate_snapshot_date_strict(snapshot_date_iso, authorized_capture_date_iso=authorized_capture_date_iso)
    next_day = date.fromordinal(d_snap.toordinal() + 1).isoformat()
    if not isinstance(rows_per_page, int) or isinstance(rows_per_page, bool) or rows_per_page <= 0:
        raise Gate0ATransportError("ERR_INVALID_ROWS_PER_PAGE")

    ids: List[str] = []
    start = 0
    total_count: Optional[int] = None
    pages = 0
    while True:
        if pages >= max_pages:
            raise Gate0ATransportError(f"ERR_RCSB_SEARCH_PAGE_CAP_EXCEEDED:max_pages={max_pages}")
        payload = {
            "query": {
                "type": "group", "logical_operator": "and",
                "nodes": [
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": f"{WINDOW_START_DATE}T00:00:00Z"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less", "value": f"{next_day}T00:00:00Z"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "greater_or_equal", "value": 1}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_RNA", "operator": "greater_or_equal", "value": 1}},
                ],
            },
            "return_type": "entry",
            "request_options": {"paginate": {"start": start, "rows": rows_per_page}, "sort": [{"sort_by": "rcsb_id", "direction": "asc"}]},
        }
        resp = transport(RCSB_SEARCH_URL, payload)
        pages += 1
        if not isinstance(resp, dict) or "total_count" not in resp:
            raise Gate0ATransportError("ERR_RCSB_SEARCH_MISSING_TOTAL_COUNT")
        tc = resp["total_count"]
        if not isinstance(tc, int) or isinstance(tc, bool) or tc < 0:
            raise Gate0ATransportError(f"ERR_RCSB_SEARCH_BAD_TOTAL_COUNT:{tc!r}")
        if total_count is None:
            total_count = tc
        elif tc != total_count:
            raise Gate0ATransportError(f"ERR_RCSB_SEARCH_TOTAL_DRIFT:{total_count}!={tc}")
        if total_count == 0:
            rs = resp.get("result_set", [])
            if rs is not None and (not isinstance(rs, list) or len(rs) != 0):
                raise Gate0ATransportError("ERR_RCSB_SEARCH_ZERO_COUNT_NONEMPTY_RESULT_SET")
            break
        rs = resp.get("result_set")
        if not isinstance(rs, list) or len(rs) == 0:
            raise Gate0ATransportError(f"ERR_RCSB_SEARCH_EMPTY_PAGE_BEFORE_TOTAL:start={start},total={total_count}")
        page_ids: List[str] = []
        for item in rs:
            if not isinstance(item, dict) or not isinstance(item.get("identifier"), str) or not item["identifier"].strip():
                raise Gate0ATransportError(f"ERR_RCSB_SEARCH_BAD_ITEM:{item!r}")
            page_ids.append(item["identifier"].strip().upper())
        ids.extend(page_ids)
        start += len(page_ids)
        if start >= total_count:
            break

    if len(ids) != total_count:
        raise Gate0ATransportError(f"ERR_RCSB_SEARCH_RAW_COUNT_MISMATCH:raw={len(ids)},expected={total_count}")
    if len(set(ids)) != total_count:
        raise Gate0ATransportError(f"ERR_RCSB_SEARCH_DUPLICATE_IDS_RETURNED:unique={len(set(ids))},raw={len(ids)}")
    if ids != sorted(ids):
        raise Gate0ATransportError("ERR_RCSB_SEARCH_UNSORTED_PAGE_ORDER")
    return ids, {
        "status": ("COMPLETE_ZERO" if total_count == 0 else "COMPLETE_HITS"),
        "total_count": total_count, "pages": pages,
        "unique_keys_sha256": sha256_canonical(ids),
        "window_half_open_utc": [f"{WINDOW_START_DATE}T00:00:00Z", f"{next_day}T00:00:00Z"],
    }


def parse_rcsb_graphql_entry_to_raw(gql_entry: Dict[str, Any]) -> Dict[str, Any]:
    """
    Hardened BA1 + Positive-Evidence Methodology Parser (`Gate 0A V1.9`, `Codex #1 §433.3`, `Codex #2 §265 III`):
      1. Verifies entry identity and `rcsb_accession_info.initial_release_date` FIRST;
      2. Explicitly distinguishes missing `"exptl"` key from explicit `"exptl": null`, empty `[]`,
         non-list, non-dict elements, and missing/blank `"method"` (NEVER conflated via `.get()`!);
      3. ONLY when `rcsb_entry_info.structure_determination_methodology` matches frozen positive enum
         `CONFIRMED_OUTSIDE_SINGLE_METHOD_METHODOLOGIES` (`{"integrative", "computational"}`) AND
         `"exptl" in gql_entry` AND `gql_entry["exptl"] is None` AND no contradiction exists with
         `rcsb_entry_info.experimental_method` AND date check succeeded cleanly -> records proven
         out-of-frame `confirmed_outside_single_method_methodology` (`ba1_evaluation_status =
         "NOT_EVALUATED_OUTSIDE_SINGLE_METHOD_STRATA"`) without breaking `frame_complete`;
      4. Missing `"exptl"` key, `"experimental"` with null/empty/malformed `exptl`, unknown/missing/
         bad-type methodology, contradictory `experimental_method`, or bad/missing `assemblies`/
         `polymer_entities` on non-outside-methodology entries ALWAYS populate `parse_errors`
         (`RETRIEVAL_OR_PARSE_FAILURE` -> `frame_complete = False`), preserving exact per-ID
         conservation across the cohort!
    """
    if not isinstance(gql_entry, dict) or not isinstance(gql_entry.get("rcsb_id"), str) or not gql_entry["rcsb_id"].strip():
        raise Gate0ATransportError(f"ERR_RCSB_GQL_BAD_ENTRY:{gql_entry!r}")

    eid = gql_entry["rcsb_id"].strip().upper()
    parse_errors: List[str] = []

    # 1. Accession & strict full-string release date / UTC timestamp check FIRST (`#1 §439.3 #1`, `#2 §269 #3`)
    rel = ""
    acc_info = gql_entry.get("rcsb_accession_info")
    if "rcsb_accession_info" not in gql_entry or not isinstance(acc_info, dict):
        parse_errors.append("PARSE_MISSING_OR_BAD_ACCESSION_INFO")
    else:
        parsed_rel = parse_release_date_to_utc_iso_strict(acc_info.get("initial_release_date"))
        if parsed_rel is None:
            parse_errors.append("PARSE_MISSING_OR_INVALID_RELEASE_DATE")
        else:
            rel = parsed_rel

    # 2. Positive-evidence methodology & `experimental_method` validation (`rcsb_entry_info`)
    methodology_norm: Optional[str] = None
    experimental_method_info: Optional[str] = None
    experimental_method_canon: Optional[str] = None
    einfo_dict: Optional[Dict[str, Any]] = None
    if "rcsb_entry_info" not in gql_entry:
        parse_errors.append("PARSE_MISSING_ENTRY_INFO_KEY")
    elif gql_entry["rcsb_entry_info"] is None:
        parse_errors.append("PARSE_NULL_ENTRY_INFO")
    elif not isinstance(gql_entry["rcsb_entry_info"], dict):
        parse_errors.append(f"PARSE_BAD_TYPE_ENTRY_INFO:{type(gql_entry['rcsb_entry_info']).__name__}")
    else:
        einfo_dict = gql_entry["rcsb_entry_info"]
        if "structure_determination_methodology" not in einfo_dict:
            parse_errors.append("PARSE_MISSING_METHODOLOGY_KEY")
        elif einfo_dict["structure_determination_methodology"] is None:
            parse_errors.append("PARSE_NULL_METHODOLOGY")
        elif not isinstance(einfo_dict["structure_determination_methodology"], str):
            parse_errors.append(f"PARSE_BAD_TYPE_METHODOLOGY:{type(einfo_dict['structure_determination_methodology']).__name__}")
        elif not einfo_dict["structure_determination_methodology"].strip():
            parse_errors.append("PARSE_BLANK_METHODOLOGY")
        else:
            m_val = einfo_dict["structure_determination_methodology"].strip().lower()
            if m_val not in ALLOWED_STRUCTURE_METHODOLOGIES:
                parse_errors.append(f"PARSE_UNKNOWN_METHODOLOGY:{m_val}")
            else:
                methodology_norm = m_val

        if "experimental_method" not in einfo_dict:
            parse_errors.append("PARSE_MISSING_EXPERIMENTAL_METHOD_KEY")
        elif einfo_dict["experimental_method"] is not None:
            em_raw = einfo_dict["experimental_method"]
            if not isinstance(em_raw, str) or not em_raw.strip():
                parse_errors.append("PARSE_BAD_TYPE_OR_BLANK_EXPERIMENTAL_METHOD")
            else:
                experimental_method_info = em_raw.strip()
                experimental_method_canon = ENTRY_INFO_EXPERIMENTAL_METHOD_CANON_MAP.get(experimental_method_info.lower())
                if experimental_method_canon is None:
                    parse_errors.append(f"PARSE_UNRECOGNIZED_ENTRY_INFO_EXPERIMENTAL_METHOD:{experimental_method_info}")

    # 3. Strict `exptl` key presence, explicit null, controlled vocabulary, & canonical cross-field check (`#1 §439.3 #2`, `#2 §269 #2`)
    methods: List[str] = []
    confirmed_outside_methodology: Optional[str] = None
    if "exptl" not in gql_entry:
        parse_errors.append("PARSE_MISSING_EXPTL_KEY")
    elif gql_entry["exptl"] is None:
        if methodology_norm in CONFIRMED_OUTSIDE_SINGLE_METHOD_METHODOLOGIES:
            if (
                experimental_method_info is not None
                and experimental_method_canon not in EXPERIMENTAL_METHOD_COMPAT_FOR_OUTSIDE[methodology_norm]
            ):
                parse_errors.append(f"PARSE_METHODOLOGY_CONTRADICTION:{methodology_norm}_vs_{experimental_method_info}")
            else:
                confirmed_outside_methodology = methodology_norm
        elif methodology_norm == EXPERIMENTAL_METHODOLOGY:
            parse_errors.append("PARSE_EXPERIMENTAL_EXPLICIT_NULL_EXPTL")
        else:
            parse_errors.append("PARSE_NULL_EXPTL_WITHOUT_CONFIRMED_OUTSIDE_METHODOLOGY")
    elif not isinstance(gql_entry["exptl"], list):
        parse_errors.append(f"PARSE_EXPTL_NOT_LIST:{type(gql_entry['exptl']).__name__}")
    else:
        exptl_list = gql_entry["exptl"]
        if len(exptl_list) == 0:
            parse_errors.append("PARSE_EXPTL_EMPTY_LIST")
        else:
            exptl_elem_err = False
            for x in exptl_list:
                if not isinstance(x, dict):
                    parse_errors.append("PARSE_EXPTL_NON_DICT_ELEMENT")
                    exptl_elem_err = True
                elif "method" not in x:
                    parse_errors.append("PARSE_EXPTL_MISSING_METHOD_KEY")
                    exptl_elem_err = True
                elif not isinstance(x["method"], str) or not x["method"].strip():
                    parse_errors.append("PARSE_EXPTL_BAD_OR_BLANK_METHOD")
                    exptl_elem_err = True
                else:
                    m_up = x["method"].strip().upper()
                    if m_up not in VALID_EXPERIMENTAL_EXPTL_METHODS_TO_GROUP:
                        parse_errors.append(f"PARSE_UNRECOGNIZED_OR_PLACEHOLDER_EXPTL_METHOD:{m_up}")
                        exptl_elem_err = True
                    else:
                        methods.append(m_up)
            if methodology_norm in CONFIRMED_OUTSIDE_SINGLE_METHOD_METHODOLOGIES:
                parse_errors.append(f"PARSE_OUTSIDE_METHODOLOGY_NONNULL_EXPTL:{methodology_norm}")
            elif (
                methodology_norm == EXPERIMENTAL_METHODOLOGY
                and not exptl_elem_err
                and experimental_method_info is not None
                and experimental_method_canon is not None
            ):
                uniq_m = {m.upper() for m in methods}
                exptl_groups = {VALID_EXPERIMENTAL_EXPTL_METHODS_TO_GROUP[u] for u in uniq_m}
                if experimental_method_canon in EXPERIMENTAL_METHOD_FORBIDDEN_FOR_EXPERIMENTAL:
                    parse_errors.append(f"PARSE_EXPERIMENTAL_CONTRADICTORY_INFO_METHOD:{experimental_method_info}")
                elif experimental_method_canon == "multiple_methods":
                    if len(uniq_m) < 2:
                        parse_errors.append("PARSE_EXPTL_VS_ENTRY_INFO_METHOD_CONTRADICTION:multiple_methods")
                else:
                    if exptl_groups != {experimental_method_canon}:
                        parse_errors.append(f"PARSE_EXPTL_VS_ENTRY_INFO_METHOD_CONTRADICTION:{experimental_method_canon}")
                    elif (
                        experimental_method_info.upper() in VALID_EXPERIMENTAL_EXPTL_METHODS_TO_GROUP
                        and experimental_method_info.upper() not in uniq_m
                    ):
                        parse_errors.append(f"PARSE_EXPTL_VS_ENTRY_INFO_EXACT_METHOD_CONTRADICTION:{experimental_method_info.upper()}")

    cit = gql_entry.get("rcsb_primary_citation") if isinstance(gql_entry.get("rcsb_primary_citation"), dict) else {}
    rel_dbs = [
        {"db_name": str(x.get("db_name", "")), "db_id": str(x.get("db_id", "")), "content_type": str(x.get("content_type", ""))}
        for x in (gql_entry.get("pdbx_database_related") or []) if isinstance(x, dict)
    ]

    # Confirmed outside-single-method entry with ZERO parse errors (incl. valid date & zero contradictions):
    # deterministically proven out-of-frame (`EXCLUDED_OUTSIDE_SINGLE_METHOD_STRATA:<methodology>`),
    # without requiring crystallographic BA1 assemblies!
    if confirmed_outside_methodology is not None and len(parse_errors) == 0:
        return {
            "entry_id": eid,
            "release_date": rel,
            "structure_determination_methodology": methodology_norm,
            "rcsb_experimental_method_info": experimental_method_info,
            "confirmed_outside_single_method_methodology": confirmed_outside_methodology,
            "ba1_evaluation_status": "NOT_EVALUATED_OUTSIDE_SINGLE_METHOD_STRATA",
            "exptl_methods": [],
            "primary_doi": cit.get("pdbx_database_id_DOI"),
            "primary_pmid": (str(cit["pdbx_database_id_PubMed"]) if cit.get("pdbx_database_id_PubMed") is not None else None),
            "primary_title": cit.get("title"),
            "uniprot_ids": [],
            "entity_uniprots": {},
            "entity_cluster30s": {},
            "entity_pfams": {},
            "entity_prot_seq_can": {},
            "entity_rna_seq_can": {},
            "rcsb_related_dbs": rel_dbs,
            "ba1_polymer_entities": [],
            "ba1_solvent_or_other_nonpoly_gen_asyms": [],
            "parse_errors": [],
        }

    # For all non-outside-methodology (or already-parse-errored) entries, require polymer_entities & assemblies lists
    raw_pe_list = gql_entry.get("polymer_entities")
    if "polymer_entities" not in gql_entry or not isinstance(raw_pe_list, list):
        parse_errors.append("PARSE_MISSING_OR_BAD_POLYMER_ENTITIES")
        raw_pe_list = []
    raw_asm_list = gql_entry.get("assemblies")
    if "assemblies" not in gql_entry or not isinstance(raw_asm_list, list):
        parse_errors.append("PARSE_MISSING_OR_BAD_ASSEMBLIES")
        raw_asm_list = []

    pe_by_id: Dict[str, Dict[str, Any]] = {}
    uniprot_ids: Set[str] = set()
    entity_uniprots: Dict[str, List[str]] = {}
    entity_cluster30s: Dict[str, List[str]] = {}
    entity_pfams: Dict[str, List[str]] = {}
    entity_prot_seq_can: Dict[str, str] = {}
    entity_rna_seq_can: Dict[str, str] = {}
    all_entry_polymer_asyms: Set[str] = set()
    all_pe_reported_asym_ids: bool = True
    for pe in raw_pe_list:
        if not isinstance(pe, dict):
            parse_errors.append("PARSE_NON_DICT_POLYMER_ENTITY")
            all_pe_reported_asym_ids = False
            continue
        pe_ids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        ent_id = str(pe_ids.get("entity_id") or "").strip()
        if not ent_id or ent_id in pe_by_id:
            parse_errors.append(f"PARSE_MISSING_OR_DUP_ENTITY_ID:{ent_id!r}")
            all_pe_reported_asym_ids = False
            continue
        pe_by_id[ent_id] = pe
        pe_asym_list = pe_ids.get("asym_ids")
        if isinstance(pe_asym_list, list) and len(pe_asym_list) > 0 and all(isinstance(x, str) and x.strip() for x in pe_asym_list):
            for xa in pe_asym_list:
                all_entry_polymer_asyms.add(xa.strip())
        else:
            all_pe_reported_asym_ids = False
        ek_full = f"{eid}_{ent_id}".upper()
        ups_ent: Set[str] = set()
        for up in (pe_ids.get("uniprot_ids") or []):
            if isinstance(up, str) and up.strip():
                up_u = up.strip().upper()
                uniprot_ids.add(up_u)
                ups_ent.add(up_u)
        if ups_ent:
            entity_uniprots[ek_full] = sorted(ups_ent)
        c30_ent: Set[str] = set()
        for cm in (pe.get("rcsb_cluster_membership") or []):
            if isinstance(cm, dict) and cm.get("identity") == 30 and cm.get("cluster_id") is not None:
                c30_ent.add(f"C30_{cm['cluster_id']}")
        if c30_ent:
            entity_cluster30s[ek_full] = sorted(c30_ent)
        pf_ent: Set[str] = set()
        for ann in (pe.get("rcsb_polymer_entity_annotation") or []):
            if isinstance(ann, dict) and str(ann.get("type") or "").strip().lower() == "pfam":
                aid = str(ann.get("annotation_id") or "").strip().upper()
                if aid:
                    pf_ent.add(aid)
        if pf_ent:
            entity_pfams[ek_full] = sorted(pf_ent)
        ep_cur = pe.get("entity_poly") or {}
        pt_cur = str(ep_cur.get("type") or "").strip()
        seq_can_raw = ep_cur.get("pdbx_seq_one_letter_code_can") or ep_cur.get("pdbx_seq_one_letter_code")
        if isinstance(seq_can_raw, str) and seq_can_raw.strip():
            s_clean = re.sub(r"\s+", "", seq_can_raw.strip().upper())
            if pt_cur == "polypeptide(L)":
                entity_prot_seq_can[ek_full] = s_clean
            elif pt_cur == "polyribonucleotide":
                entity_rna_seq_can[ek_full] = s_clean

    einfo_pe_cnt = (einfo_dict or {}).get("polymer_entity_count")
    entry_polymer_asyms_proven_complete = (
        isinstance(einfo_pe_cnt, int)
        and not isinstance(einfo_pe_cnt, bool)
        and einfo_pe_cnt == len(pe_by_id)
        and len(pe_by_id) > 0
        and all_pe_reported_asym_ids
    )

    ba1_list = [
        asm for asm in raw_asm_list
        if isinstance(asm, dict) and str(((asm.get("rcsb_assembly_container_identifiers") or {}).get("assembly_id")) or "") == "1"
    ]
    ba1_copies: Dict[str, int] = defaultdict(int)
    if len(ba1_list) != 1:
        parse_errors.append(f"PARSE_BA1_NOT_UNIQUE:count={len(ba1_list)}")
    else:
        asm = ba1_list[0]
        asym_to_entity: Dict[str, str] = {}
        poly_insts = asm.get("polymer_entity_instances")
        if not isinstance(poly_insts, list) or len(poly_insts) == 0:
            parse_errors.append("PARSE_BA1_EMPTY_POLYMER_INSTANCES")
        else:
            for inst in poly_insts:
                if not isinstance(inst, dict):
                    parse_errors.append("PARSE_BA1_NON_DICT_INSTANCE")
                    continue
                ci = inst.get("rcsb_polymer_entity_instance_container_identifiers") or {}
                ent_id = str(ci.get("entity_id") or "").strip()
                asym_id = str(ci.get("asym_id") or "").strip()
                if not ent_id or not asym_id:
                    parse_errors.append(f"PARSE_BA1_INSTANCE_MISSING_ENTITY_OR_ASYM:{ent_id!r}:{asym_id!r}")
                    continue
                if ent_id not in pe_by_id:
                    parse_errors.append(f"PARSE_BA1_INSTANCE_UNKNOWN_ENTITY:{ent_id}")
                    continue
                if asym_id in asym_to_entity and asym_to_entity[asym_id] != ent_id:
                    parse_errors.append(f"PARSE_BA1_ASYM_ENTITY_CONFLICT:{asym_id}")
                    continue
                asym_to_entity[asym_id] = ent_id

        # Collect verified nonpolymer & branched asym_ids so unknown asym_ids in assembly_gen cannot slip through!
        nonpoly_asyms: Set[str] = set()
        for npi in (asm.get("nonpolymer_entity_instances") or []):
            if isinstance(npi, dict):
                nci = npi.get("rcsb_nonpolymer_entity_instance_container_identifiers") or {}
                na = str(nci.get("asym_id") or "").strip()
                if na:
                    nonpoly_asyms.add(na)
        branched_asyms: Set[str] = set()
        for bri in (asm.get("branched_entity_instances") or []):
            if isinstance(bri, dict):
                bci = bri.get("rcsb_branched_entity_instance_container_identifiers") or {}
                ba = str(bci.get("asym_id") or "").strip()
                if ba:
                    branched_asyms.add(ba)
        solvent_or_other_nonpoly_gen_asyms: Set[str] = set()

        gens = asm.get("pdbx_struct_assembly_gen")
        if not isinstance(gens, list) or len(gens) == 0:
            parse_errors.append("PARSE_BA1_MISSING_ASSEMBLY_GEN")
        else:
            asym_ops: Dict[str, Set[Tuple[str, ...]]] = defaultdict(set)
            for gen in gens:
                if not isinstance(gen, dict):
                    parse_errors.append("PARSE_BA1_NON_DICT_GEN")
                    continue
                ops = parse_pdbx_oper_expression_unique_ops(str(gen.get("oper_expression") or ""))
                if ops is None:
                    parse_errors.append(f"PARSE_BA1_BAD_OPER_EXPRESSION:{gen.get('oper_expression')!r}")
                    continue
                alist = gen.get("asym_id_list")
                if not isinstance(alist, list) or len(alist) == 0:
                    parse_errors.append("PARSE_BA1_EMPTY_ASYM_ID_LIST")
                    continue
                for raw_asym in alist:
                    sa = str(raw_asym or "").strip()
                    if sa in asym_to_entity:
                        asym_ops[sa] |= ops
                    elif sa in nonpoly_asyms or sa in branched_asyms:
                        pass
                    elif entry_polymer_asyms_proven_complete and sa and (sa not in all_entry_polymer_asyms):
                        solvent_or_other_nonpoly_gen_asyms.add(sa)
                    else:
                        parse_errors.append(f"PARSE_BA1_UNACCOUNTED_GEN_ASYM_ID:{sa!r}")
            uncovered = sorted(set(asym_to_entity.keys()) - set(asym_ops.keys()))
            if uncovered:
                parse_errors.append(f"PARSE_BA1_POLYMER_ASYMS_NOT_IN_GEN:{uncovered}")
            for asym_id, op_set in asym_ops.items():
                ba1_copies[asym_to_entity[asym_id]] += len(op_set)

            declared_cnt = (asm.get("rcsb_assembly_info") or {}).get("polymer_entity_instance_count")
            total_computed_copies = sum(ba1_copies.values())
            if declared_cnt is None:
                parse_errors.append("PARSE_BA1_MISSING_DECLARED_INSTANCE_COUNT")
            elif not isinstance(declared_cnt, int) or isinstance(declared_cnt, bool) or declared_cnt != total_computed_copies:
                parse_errors.append(f"PARSE_BA1_COPY_COUNT_MISMATCH:computed={total_computed_copies},declared={declared_cnt!r}")

    ba1_entities: List[Dict[str, Any]] = []
    for ent_id in sorted(ba1_copies.keys()):
        pe = pe_by_id[ent_id]
        ep = pe.get("entity_poly") or {}
        srcs = pe.get("rcsb_entity_source_organism")
        tids: List[Any] = []
        missing_slot = False
        if not isinstance(srcs, list) or len(srcs) == 0:
            missing_slot = True
        else:
            for src in srcs:
                if not isinstance(src, dict) or src.get("ncbi_taxonomy_id") is None:
                    missing_slot = True
                else:
                    tids.append(src["ncbi_taxonomy_id"])
        ba1_entities.append({
            "entity_id": f"{eid}_{ent_id}",
            "polymer_type": str(ep.get("type") or ""),
            "raw_sequence": ep.get("pdbx_seq_one_letter_code"),
            "ba1_copies": ba1_copies[ent_id],
            "ncbi_taxonomy_ids": tids,
            "has_missing_source_organism_slot": missing_slot,
        })

    return {
        "entry_id": eid,
        "release_date": rel,
        "structure_determination_methodology": methodology_norm,
        "rcsb_experimental_method_info": experimental_method_info,
        "confirmed_outside_single_method_methodology": None,
        "ba1_evaluation_status": ("EVALUATED" if not parse_errors else "PARSE_FAILED"),
        "exptl_methods": methods,
        "primary_doi": cit.get("pdbx_database_id_DOI"),
        "primary_pmid": (str(cit["pdbx_database_id_PubMed"]) if cit.get("pdbx_database_id_PubMed") is not None else None),
        "primary_title": cit.get("title"),
        "uniprot_ids": sorted(uniprot_ids),
        "entity_uniprots": entity_uniprots,
        "entity_cluster30s": entity_cluster30s,
        "entity_pfams": entity_pfams,
        "entity_prot_seq_can": entity_prot_seq_can,
        "entity_rna_seq_can": entity_rna_seq_can,
        "rcsb_related_dbs": rel_dbs,
        "ba1_polymer_entities": ba1_entities,
        "ba1_solvent_or_other_nonpoly_gen_asyms": sorted(solvent_or_other_nonpoly_gen_asyms) if len(ba1_list) == 1 else [],
        "parse_errors": sorted(set(parse_errors)),
    }


def fetch_rcsb_entries_metadata(
    transport: Callable[..., Any],
    entry_ids: Sequence[str],
    *,
    batch_size: int = 50,
) -> List[Dict[str, Any]]:
    """
    Two-pass per-batch fetcher (`Codex #1 §433.3`, fixing `V1.7 C2499`):
      - PASS 1 verifies GraphQL response dict, `errors` (only absent key or empty `[]` accepted),
        exact count, element dict/rcsb_id integrity, zero duplicates, AND exact whole-batch key-set
        match (`seen_batch == set(chunk)`) BEFORE inspecting any entry subtree;
      - PASS 2 parses each verified batch entry deterministically!
    """
    out: List[Dict[str, Any]] = []
    ordered = sorted({str(x).strip().upper() for x in entry_ids})
    for i in range(0, len(ordered), batch_size):
        chunk = ordered[i : i + batch_size]
        resp = transport(RCSB_GRAPHQL_URL, {"query": RCSB_ENTRY_METADATA_GQL, "variables": {"ids": chunk}})
        if not isinstance(resp, dict):
            raise Gate0ATransportError("ERR_RCSB_GQL_NON_DICT_RESPONSE")
        if "errors" in resp:
            errs_val = resp["errors"]
            if errs_val is None or not isinstance(errs_val, list) or len(errs_val) > 0:
                raise Gate0ATransportError(f"ERR_RCSB_GQL_ERRORS_PRESENT:{type(errs_val).__name__}")
        data_obj = resp.get("data")
        ents = data_obj.get("entries") if isinstance(data_obj, dict) else None
        if not isinstance(ents, list) or len(ents) != len(chunk):
            raise Gate0ATransportError(
                f"ERR_RCSB_GQL_COUNT_MISMATCH:chunk={len(chunk)},got={len(ents) if isinstance(ents, list) else None}"
            )
        seen_batch: Set[str] = set()
        batch_entries: List[Dict[str, Any]] = []
        for ge in ents:
            if not isinstance(ge, dict) or not isinstance(ge.get("rcsb_id"), str) or not ge["rcsb_id"].strip():
                raise Gate0ATransportError(f"ERR_RCSB_GQL_NULL_OR_BAD_ELEMENT:{ge!r}")
            rid = ge["rcsb_id"].strip().upper()
            if rid in seen_batch:
                raise Gate0ATransportError(f"ERR_RCSB_GQL_DUPLICATE_ID:{rid}")
            seen_batch.add(rid)
            batch_entries.append(ge)
        if seen_batch != set(chunk):
            raise Gate0ATransportError(f"ERR_RCSB_GQL_ID_SET_MISMATCH:expected={chunk},got={sorted(seen_batch)}")
        for ge in batch_entries:
            out.append(parse_rcsb_graphql_entry_to_raw(ge))
    return out


def _require_present_str_list(container: Dict[str, Any], field: str) -> List[str]:
    """Distinguishes MISSING required field from explicit empty list `[]` (`Codex #1 §391.4.4`)!"""
    if field not in container:
        raise Gate0ATransportError(f"ERR_MISSING_REQUIRED_FIELD:{field}")
    val = container[field]
    if not isinstance(val, list):
        raise Gate0ATransportError(f"ERR_EXPECTED_LIST_OF_STR:{field}:got={type(val).__name__}")
    out: List[str] = []
    for item in val:
        if not isinstance(item, str):
            raise Gate0ATransportError(f"ERR_NON_STR_ELEMENT_IN_LIST:{field}:{item!r}")
        if item.strip():
            out.append(item.strip())
    return out


SASBDB_FLAT_KEYS = frozenset({"pdb_ids", "uniprot_ids", "dois", "pmids"})
SASBDB_ERROR_ENVELOPE_KEYS = frozenset({"error", "errors", "detail", "message", "status_code"})
SASBDB_DRF_SINGULAR_RECORD_KEYS = frozenset({"molecule", "publication"})
SASBDB_DRF_MOL_MODEL_SECTION_KEYS = frozenset({
    "molecules", "molecule", "entities", "components",
    "models", "fits", "structures",
    "pdbs", "related_entries", "cross_references",
})
SASBDB_DRF_PUB_SECTION_KEYS = frozenset({
    "publications", "publication", "citations", "references",
})
SASBDB_DRF_JOIN_SECTION_KEYS = SASBDB_DRF_MOL_MODEL_SECTION_KEYS | SASBDB_DRF_PUB_SECTION_KEYS
SASBDB_DRF_RECORD_LIST_KEYS = frozenset({
    "molecules", "entities", "components", "models", "fits", "structures",
    "publications", "citations", "references", "related_entries", "cross_references",
})
SASBDB_DRF_NONJOIN_OBJECT_KEYS = frozenset({
    "experiment", "experiments", "sample", "samples", "intensity", "scattering_data",
})
BMRB_STR_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$", re.ASCII)


def _parse_numeric_finite(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if (fv == fv and abs(fv) < 1e300) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            fv = float(s)
            return fv if (fv == fv and abs(fv) < 1e300) else None
        except ValueError:
            return None
    return None


def _norm_doi_strict(val: Any) -> Optional[str]:
    if not isinstance(val, str):
        return None
    s = val.strip()
    for pfx in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:", "DOI:"):
        if s.lower().startswith(pfx.lower()):
            s = s[len(pfx):].strip()
    s_low = s.lower()
    if s_low.startswith("10.") and "/" in s_low and len(s_low) >= 7:
        return s_low
    return None


def _norm_pmid_strict(val: Any) -> Optional[str]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return str(val) if val > 0 else None
    if isinstance(val, str):
        s = val.strip()
        if s.lower().startswith("pmid:"):
            s = s[5:].strip()
        return s if SASBDB_PMID_RE.fullmatch(s) else None
    return None


def _extract_sasbdb_drf_strict(
    node: Any,
    *,
    expected_code: str,
    pdbs: Set[str],
    ups: Set[str],
    dois: Set[str],
    pmids: Set[str],
    exp_types: List[str],
    q_bounds: Dict[str, bool],
    depth: int = 0,
) -> None:
    """
    Fail-closed recursive extractor for SASBDB DRF v1 nested summaries (`#1 §425.2 #2`, `#2 §255 II #2`).
    Never silently drops malformed join fields, non-dict section elements, or depth-exceeded subtrees!
    """
    if depth > 10:
        raise Gate0ATransportError(f"ERR_SASBDB_SUMMARY_DEPTH_EXCEEDED:{expected_code}")
    if isinstance(node, list):
        for el in node:
            if isinstance(el, (dict, list)):
                _extract_sasbdb_drf_strict(el, expected_code=expected_code, pdbs=pdbs, ups=ups, dois=dois, pmids=pmids, exp_types=exp_types, q_bounds=q_bounds, depth=depth + 1)
        return
    if not isinstance(node, dict):
        return

    if (_parse_numeric_finite(node.get("q_min")) is not None and _parse_numeric_finite(node.get("q_max")) is not None) or (
        _parse_numeric_finite(node.get("s_min")) is not None and _parse_numeric_finite(node.get("s_max")) is not None
    ):
        q_bounds["has_pair"] = True

    # Generic db_name/db_id cross-reference pair (strict validation when PDB/UNIPROT declared!)
    raw_dbn = node.get("db_name") if "db_name" in node else node.get("database")
    if raw_dbn is not None:
        if not isinstance(raw_dbn, str):
            raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_VALUE:{expected_code}:db_name")
        dbn = raw_dbn.strip().upper()
        raw_dbid = node.get("db_id") if "db_id" in node else (node.get("accession") if "accession" in node else node.get("id"))
        if dbn in ("PDB", "UNIPROT"):
            if raw_dbid is None or raw_dbid == "":
                raise Gate0ATransportError(f"ERR_SASBDB_EMPTY_XREF_ID:{expected_code}:{dbn}")
            if not isinstance(raw_dbid, str):
                raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_VALUE:{expected_code}:db_id")
            dbid = raw_dbid.strip().upper()
            if dbn == "PDB":
                if not SASBDB_PDB_ID_RE.fullmatch(dbid):
                    raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{expected_code}:PDB:{dbid!r}")
                pdbs.add(dbid)
            else:
                if not SASBDB_UNIPROT_RE.fullmatch(dbid):
                    raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{expected_code}:UNIPROT:{dbid!r}")
                ups.add(dbid)

    for k, v in node.items():
        kl = str(k).strip().lower()
        # Enforce container & non-null rules across EVERY supported path (top-level AND nested; `#1 §427.2 #1`, `#2 §257`)!
        if kl in SASBDB_DRF_JOIN_SECTION_KEYS and v is None:
            raise Gate0ATransportError(f"ERR_SASBDB_NULL_JOIN_SECTION:{expected_code}:{kl}")
        if kl in SASBDB_DRF_SINGULAR_RECORD_KEYS:
            if not isinstance(v, dict):
                raise Gate0ATransportError(f"ERR_SASBDB_SINGULAR_SECTION_NOT_DICT:{expected_code}:{kl}:{type(v).__name__}")
        elif kl in SASBDB_DRF_RECORD_LIST_KEYS:
            if not isinstance(v, list):
                raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_SECTION_TYPE:{expected_code}:{kl}:{type(v).__name__}")
            for el in v:
                if not isinstance(el, dict):
                    raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_SECTION_ELEMENT:{expected_code}:{kl}:{type(el).__name__}")

        if kl in ("experiment_type", "radiation_type", "radiation"):
            if v is not None:
                if not isinstance(v, str):
                    raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_METADATA_VALUE:{expected_code}:{kl}:{type(v).__name__}")
                if v.strip():
                    exp_types.append(v.strip())
        elif kl in ("pdb", "pdb_id", "pdb_ids", "pdbs", "pdb_code", "pdb_codes"):
            if v is None:
                raise Gate0ATransportError(f"ERR_SASBDB_NULL_JOIN_VALUE:{expected_code}:{kl}")
            if kl in ("pdb_ids", "pdbs", "pdb_codes") and not isinstance(v, list):
                raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_VALUE:{expected_code}:{kl}:{type(v).__name__}")
            items = v if isinstance(v, list) else [v]
            for it in items:
                if it is None or (isinstance(it, str) and not it.strip()):
                    raise Gate0ATransportError(f"ERR_SASBDB_NULL_OR_BLANK_JOIN_VALUE:{expected_code}:{kl}")
                if isinstance(it, str):
                    u_id = it.strip().upper()
                    if not SASBDB_PDB_ID_RE.fullmatch(u_id):
                        raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{expected_code}:{kl}:{it!r}")
                    pdbs.add(u_id)
                elif isinstance(it, dict):
                    # Order-independent LOCAL recognition + full recursion on sibling keys (`#1 §427.2 #1`)!
                    local_pdbs: Set[str] = set()
                    local_ups: Set[str] = set()
                    local_dois: Set[str] = set()
                    local_pmids: Set[str] = set()
                    direct_keys = ("code", "pdb", "pdb_id", "id")
                    for subk in direct_keys:
                        if subk in it:
                            sv = it[subk]
                            if sv is None or (isinstance(sv, str) and not sv.strip()):
                                raise Gate0ATransportError(f"ERR_SASBDB_NULL_OR_BLANK_JOIN_VALUE:{expected_code}:{kl}.{subk}")
                            if not isinstance(sv, str) or not SASBDB_PDB_ID_RE.fullmatch(sv.strip().upper()):
                                raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{expected_code}:{kl}.{subk}:{sv!r}")
                            local_pdbs.add(sv.strip().upper())
                    rest = {rk: rv for rk, rv in it.items() if rk not in direct_keys}
                    if rest:
                        _extract_sasbdb_drf_strict(
                            rest, expected_code=expected_code,
                            pdbs=local_pdbs, ups=local_ups, dois=local_dois, pmids=local_pmids,
                            exp_types=exp_types, q_bounds=q_bounds, depth=depth + 1,
                        )
                    if not local_pdbs:
                        raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_DICT:{expected_code}:{kl}:keys={sorted(str(x) for x in it.keys())[:10]}")
                    pdbs.update(local_pdbs)
                    ups.update(local_ups)
                    dois.update(local_dois)
                    pmids.update(local_pmids)
                else:
                    raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_VALUE:{expected_code}:{kl}:{type(it).__name__}")
        elif kl in ("uniprot", "uniprot_id", "uniprot_ids", "uniprot_accession", "uniprot_accessions"):
            if v is None:
                raise Gate0ATransportError(f"ERR_SASBDB_NULL_JOIN_VALUE:{expected_code}:{kl}")
            if kl in ("uniprot_ids", "uniprot_accessions") and not isinstance(v, list):
                raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_VALUE:{expected_code}:{kl}:{type(v).__name__}")
            items = v if isinstance(v, list) else [v]
            for it in items:
                if it is None or (isinstance(it, str) and not it.strip()):
                    raise Gate0ATransportError(f"ERR_SASBDB_NULL_OR_BLANK_JOIN_VALUE:{expected_code}:{kl}")
                if isinstance(it, str):
                    u_up = it.strip().upper()
                    if not SASBDB_UNIPROT_RE.fullmatch(u_up):
                        raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{expected_code}:{kl}:{it!r}")
                    ups.add(u_up)
                elif isinstance(it, dict):
                    local_pdbs = set()
                    local_ups = set()
                    local_dois = set()
                    local_pmids = set()
                    direct_u_keys = ("accession", "uniprot", "uniprot_id", "id", "code")
                    for subk in direct_u_keys:
                        if subk in it:
                            sv = it[subk]
                            if sv is None or (isinstance(sv, str) and not sv.strip()):
                                raise Gate0ATransportError(f"ERR_SASBDB_NULL_OR_BLANK_JOIN_VALUE:{expected_code}:{kl}.{subk}")
                            if not isinstance(sv, str) or not SASBDB_UNIPROT_RE.fullmatch(sv.strip().upper()):
                                raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{expected_code}:{kl}.{subk}:{sv!r}")
                            local_ups.add(sv.strip().upper())
                    rest = {rk: rv for rk, rv in it.items() if rk not in direct_u_keys}
                    if rest:
                        _extract_sasbdb_drf_strict(
                            rest, expected_code=expected_code,
                            pdbs=local_pdbs, ups=local_ups, dois=local_dois, pmids=local_pmids,
                            exp_types=exp_types, q_bounds=q_bounds, depth=depth + 1,
                        )
                    if not local_ups:
                        raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_DICT:{expected_code}:{kl}:keys={sorted(str(x) for x in it.keys())[:10]}")
                    pdbs.update(local_pdbs)
                    ups.update(local_ups)
                    dois.update(local_dois)
                    pmids.update(local_pmids)
                else:
                    raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_VALUE:{expected_code}:{kl}:{type(it).__name__}")
        elif kl in ("doi", "dois"):
            if v is None:
                raise Gate0ATransportError(f"ERR_SASBDB_NULL_JOIN_VALUE:{expected_code}:{kl}")
            if kl == "dois" and not isinstance(v, list):
                raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_VALUE:{expected_code}:{kl}:{type(v).__name__}")
            items = v if isinstance(v, list) else [v]
            for it in items:
                if it is None or (isinstance(it, str) and not it.strip()):
                    raise Gate0ATransportError(f"ERR_SASBDB_NULL_OR_BLANK_JOIN_VALUE:{expected_code}:{kl}")
                if not isinstance(it, str):
                    raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_VALUE:{expected_code}:{kl}:{type(it).__name__}")
                nd = _norm_doi_strict(it)
                if not nd:
                    raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{expected_code}:{kl}:{it!r}")
                dois.add(nd)
        elif kl in ("pmid", "pmids", "pubmed", "pubmed_id", "pubmed_ids"):
            if v is None:
                raise Gate0ATransportError(f"ERR_SASBDB_NULL_JOIN_VALUE:{expected_code}:{kl}")
            if kl in ("pmids", "pubmed_ids") and not isinstance(v, list):
                raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_VALUE:{expected_code}:{kl}:{type(v).__name__}")
            items = v if isinstance(v, list) else [v]
            for it in items:
                if it is None or (isinstance(it, str) and not it.strip()):
                    raise Gate0ATransportError(f"ERR_SASBDB_NULL_OR_BLANK_JOIN_VALUE:{expected_code}:{kl}")
                if isinstance(it, bool) or not isinstance(it, (int, str)):
                    raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_VALUE:{expected_code}:{kl}:{type(it).__name__}")
                np = _norm_pmid_strict(it)
                if not np:
                    raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{expected_code}:{kl}:{it!r}")
                pmids.add(np)
        elif isinstance(v, (dict, list)):
            _extract_sasbdb_drf_strict(v, expected_code=expected_code, pdbs=pdbs, ups=ups, dois=dois, pmids=pmids, exp_types=exp_types, q_bounds=q_bounds, depth=depth + 1)


def parse_sasbdb_code_list(raw: Any) -> Tuple[List[str], Dict[str, Any]]:
    """Strictly parses SASBDB `/codes/...json/` response accepting `list[str]` OR `list[{"code": "SASD..."}]`."""
    if not isinstance(raw, list):
        raise Gate0ATransportError("ERR_SASBDB_CODE_LIST_NOT_LIST")
    codes: List[str] = []
    seen: Set[str] = set()
    formats_seen: Set[str] = set()
    for idx_i, item in enumerate(raw):
        if isinstance(item, str):
            raw_c = item.strip().upper()
            formats_seen.add("list_of_str")
        elif isinstance(item, dict) and isinstance(item.get("code"), str):
            raw_c = item["code"].strip().upper()
            formats_seen.add("list_of_dict_code")
        else:
            raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_CODE_ITEM:idx={idx_i}")
        if not SASBDB_CODE_RE.fullmatch(raw_c):
            raise Gate0ATransportError(f"ERR_SASBDB_INVALID_CODE_FORMAT:{raw_c!r}")
        if raw_c in seen:
            raise Gate0ATransportError(f"ERR_SASBDB_DUPLICATE_CODE_IN_LIST:{raw_c}")
        seen.add(raw_c)
        codes.append(raw_c)
    fmt = "empty_list" if len(raw) == 0 else (sorted(formats_seen)[0] if len(formats_seen) == 1 else "mixed_str_and_dict")
    return sorted(codes), {"n_raw_rows": len(raw), "n_unique_codes": len(codes), "observed_row_format": fmt}


def fetch_sasbdb_rna_codes(transport: Callable[..., Any]) -> Tuple[List[str], Dict[str, Any]]:
    raw = transport(SASBDB_RNA_CODES_URL, None)
    return parse_sasbdb_code_list(raw)


def parse_sasbdb_single_summary(item: Any, *, expected_code: str) -> Tuple[Dict[str, Any], str, List[str]]:
    """
    Fail-closed parser for one SASBDB `/rest-api/entry/summary/{code}.json/` response (`#1 §425.2 #2`, `#2 §255 II #2`).
      - Rejects error envelopes (`error`, `errors`, `detail`, `message`, `status_code`);
      - Enforces exact `code` echo match;
      - Flat mode (`flat_v1`): requires ALL 4 flat join keys (`pdb_ids`, `uniprot_ids`, `dois`, `pmids`) as strict `list[str]`;
      - DRF nested mode (`drf_nested_v1`): requires >= 1 valid non-null join-bearing container (`molecules`, `models`,
        `publications`, `pdbs`, etc.), validates EVERY container & join value strictly (rejecting `bool`/`int`/`str`
        corruption, partial flat smuggling, non-dict elements, and depth > 10)!
      - Non-join-only dicts (e.g. `{code, experiment: null}` or `{code, molecular_type: "rna"}`) FAIL CLOSED!
    """
    exp_u = str(expected_code or "").strip().upper()
    if not SASBDB_CODE_RE.fullmatch(exp_u):
        raise Gate0ATransportError(f"ERR_SASBDB_INVALID_EXPECTED_CODE:{expected_code!r}")
    if not isinstance(item, dict):
        raise Gate0ATransportError(f"ERR_SASBDB_SUMMARY_NOT_DICT:{exp_u}")
    for ek in SASBDB_ERROR_ENVELOPE_KEYS:
        if ek in item and item[ek] not in (None, "", [], {}):
            raise Gate0ATransportError(f"ERR_SASBDB_SUMMARY_ERROR_ENVELOPE:{exp_u}:key={ek}")
    if not isinstance(item.get("code"), str) or not item["code"].strip():
        raise Gate0ATransportError(f"ERR_SASBDB_SUMMARY_MISSING_CODE:{exp_u}")
    got_u = item["code"].strip().upper()
    if got_u != exp_u:
        raise Gate0ATransportError(f"ERR_SASBDB_SUMMARY_CODE_MISMATCH:expected={exp_u},got={got_u}")

    top_keys = sorted(str(k) for k in item.keys())
    top_set = set(top_keys)
    has_any_flat = bool(top_set & SASBDB_FLAT_KEYS)
    has_any_drf_join = bool(top_set & SASBDB_DRF_JOIN_SECTION_KEYS)

    # Validate any present non-join object containers (e.g., experiment must never be "bad", 17, or False!)
    for njk in (top_set & SASBDB_DRF_NONJOIN_OBJECT_KEYS):
        njv = item[njk]
        if njv is not None:
            if isinstance(njv, list):
                if not all(isinstance(x, dict) for x in njv):
                    raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_NONJOIN_SECTION:{exp_u}:{njk}")
            elif not isinstance(njv, dict):
                raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_NONJOIN_SECTION:{exp_u}:{njk}:{type(njv).__name__}")

    if has_any_flat and has_any_drf_join:
        raise Gate0ATransportError(f"ERR_SASBDB_SUMMARY_MIXED_SHAPE:{exp_u}:keys={top_keys[:15]}")
    if has_any_flat:
        # Strict flat mode: ALL 4 flat join keys MUST be non-blank list[str], unified-normalized & format-validated (`#1 §427.2 #1`)!
        raw_pdbs = _require_nonblank_str_list(item, "pdb_ids")
        raw_ups = _require_nonblank_str_list(item, "uniprot_ids")
        raw_dois = _require_nonblank_str_list(item, "dois")
        raw_pmids = _require_nonblank_str_list(item, "pmids")
        pdbs_f: Set[str] = set()
        for x in raw_pdbs:
            ux = x.upper()
            if not SASBDB_PDB_ID_RE.fullmatch(ux):
                raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{exp_u}:pdb_ids:{x!r}")
            pdbs_f.add(ux)
        ups_f: Set[str] = set()
        for x in raw_ups:
            ux = x.upper()
            if not SASBDB_UNIPROT_RE.fullmatch(ux):
                raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{exp_u}:uniprot_ids:{x!r}")
            ups_f.add(ux)
        dois_f: Set[str] = set()
        for x in raw_dois:
            nd = _norm_doi_strict(x)
            if not nd:
                raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{exp_u}:dois:{x!r}")
            dois_f.add(nd)
        pmids_f: Set[str] = set()
        for x in raw_pmids:
            np = _norm_pmid_strict(x)
            if not np:
                raise Gate0ATransportError(f"ERR_SASBDB_UNRECOGNIZED_JOIN_VALUE:{exp_u}:pmids:{x!r}")
            pmids_f.add(np)
        pdbs, ups, dois, pmids = sorted(pdbs_f), sorted(ups_f), sorted(dois_f), sorted(pmids_f)
        if "experiment_type" in item and item["experiment_type"] is not None and not isinstance(item["experiment_type"], str):
            raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_METADATA_VALUE:{exp_u}:experiment_type")
        exp_t = str(item.get("experiment_type") or "")
        has_q = bool(_parse_numeric_finite(item.get("q_min")) is not None and _parse_numeric_finite(item.get("q_max")) is not None)
        mode = "flat_v1"
    elif has_any_drf_join:
        # Strict DRF nested mode:
        #   1. Reject ANY null join-section key;
        #   2. Enforce singular (`molecule`/`publication`) -> dict ONLY, plural -> list[dict] ONLY, `pdbs` -> list ONLY;
        #   3. Require BOTH >= 1 molecular/structural join container AND >= 1 publication join container!
        mol_keys_present = sorted(top_set & SASBDB_DRF_MOL_MODEL_SECTION_KEYS)
        pub_keys_present = sorted(top_set & SASBDB_DRF_PUB_SECTION_KEYS)
        if not mol_keys_present or not pub_keys_present:
            raise Gate0ATransportError(
                f"ERR_SASBDB_SUMMARY_INCOMPLETE_JOIN_AXES:{exp_u}:mol={mol_keys_present},pub={pub_keys_present}"
            )
        for jk in sorted(top_set & SASBDB_DRF_JOIN_SECTION_KEYS):
            jv = item[jk]
            if jv is None:
                raise Gate0ATransportError(f"ERR_SASBDB_NULL_JOIN_SECTION:{exp_u}:{jk}")
            if jk in SASBDB_DRF_SINGULAR_RECORD_KEYS:
                if not isinstance(jv, dict):
                    raise Gate0ATransportError(f"ERR_SASBDB_SINGULAR_SECTION_NOT_DICT:{exp_u}:{jk}:{type(jv).__name__}")
            elif jk == "pdbs":
                if not isinstance(jv, list):
                    raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_SECTION:{exp_u}:{jk}:{type(jv).__name__}")
            elif not isinstance(jv, list):
                raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_JOIN_SECTION:{exp_u}:{jk}:{type(jv).__name__}")

        pdbs_s: Set[str] = set()
        ups_s: Set[str] = set()
        dois_s: Set[str] = set()
        pmids_s: Set[str] = set()
        exp_list: List[str] = []
        q_b = {"has_pair": False}
        _extract_sasbdb_drf_strict(item, expected_code=exp_u, pdbs=pdbs_s, ups=ups_s, dois=dois_s, pmids=pmids_s, exp_types=exp_list, q_bounds=q_b)
        pdbs, ups, dois, pmids = sorted(pdbs_s), sorted(ups_s), sorted(dois_s), sorted(pmids_s)
        exp_t = exp_list[0] if exp_list else ""
        has_q = bool(q_b["has_pair"])
        mode = "drf_nested_v1"
    else:
        raise Gate0ATransportError(f"ERR_SASBDB_SUMMARY_NO_JOIN_SECTIONS:{exp_u}:keys={top_keys[:15]}")

    rec = {
        "code": exp_u, "experiment_type": exp_t,
        "pdb_ids": pdbs, "uniprot_ids": ups, "dois": dois, "pmids": pmids,
        "has_q_range_metadata": has_q,
    }
    return rec, mode, top_keys


def fetch_sasbdb_summaries_for_codes(
    transport: Callable[..., Any],
    codes: Sequence[str],
    *,
    network_allowed_fn: Optional[Callable[[], bool]] = None,
    progress_out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Hydrates deduplicated sorted SASBDB codes via `GET /rest-api/entry/summary/{code}.json/`, preserving partial progress & observed schema metadata on failure."""
    ordered = sorted({str(c).strip().upper() for c in codes if str(c).strip()})
    for c in ordered:
        if not SASBDB_CODE_RE.fullmatch(c):
            raise Gate0ATransportError(f"ERR_SASBDB_INVALID_CODE_FOR_SUMMARY:{c!r}")
    top_keys_union: Set[str] = set()
    modes_seen: Set[str] = set()
    if progress_out is not None:
        progress_out.update({
            "n_summaries_planned": len(ordered),
            "n_summaries_attempted_codes": 0,
            "n_summaries_parsed_ok": 0,
            "n_summaries_fetched": 0,
            "observed_summary_top_keys_union": [],
            "parser_schema_modes_seen": [],
            "failed_code": None,
            "failed_code_top_keys": [],
        })
    by_pdb: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_uniprot: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_doi: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_pmid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    n_attempted = 0
    n_parsed = 0
    for code in ordered:
        if network_allowed_fn is not None and not network_allowed_fn():
            if progress_out is not None:
                progress_out["failed_code"] = code
            raise Gate0ATransportError(f"ERR_SASBDB_SUMMARY_ABORTED_NETWORK_DISALLOWED:parsed={n_parsed}/{len(ordered)}")
        url = f"{SASBDB_SUMMARY_URL_PREFIX}{code}.json/"
        n_attempted += 1
        if progress_out is not None:
            progress_out["n_summaries_attempted_codes"] = n_attempted
        raw_obj: Any = None
        try:
            raw_obj = transport(url, None)
            rec, mode, tkeys = parse_sasbdb_single_summary(raw_obj, expected_code=code)
        except Exception:
            if progress_out is not None:
                progress_out["failed_code"] = code
                if isinstance(raw_obj, dict):
                    progress_out["failed_code_top_keys"] = sorted(str(k) for k in raw_obj.keys())[:40]
            raise
        n_parsed += 1
        modes_seen.add(mode)
        top_keys_union.update(tkeys)
        if progress_out is not None:
            progress_out["n_summaries_parsed_ok"] = n_parsed
            progress_out["n_summaries_fetched"] = n_parsed
            progress_out["observed_summary_top_keys_union"] = sorted(top_keys_union)
            progress_out["parser_schema_modes_seen"] = sorted(modes_seen)
        for p in rec["pdb_ids"]:
            by_pdb[p].append(rec)
        for u in rec["uniprot_ids"]:
            by_uniprot[u].append(rec)
        for d in rec["dois"]:
            by_doi[d].append(rec)
        for pm in rec["pmids"]:
            by_pmid[pm].append(rec)
    return {
        "status": ("COMPLETE_ZERO" if len(ordered) == 0 else "COMPLETE_HITS"),
        "retrieval_scope": SASBDB_RETRIEVAL_SCOPE,
        "n_sasbdb_entries": n_parsed,
        "n_summaries_planned": len(ordered),
        "n_summaries_attempted_codes": n_attempted,
        "n_summaries_parsed_ok": n_parsed,
        "n_summaries_fetched": n_parsed,
        "observed_summary_top_keys_union": sorted(top_keys_union),
        "parser_schema_modes_seen": sorted(modes_seen),
        "by_pdb": dict(by_pdb), "by_uniprot": dict(by_uniprot), "by_doi": dict(by_doi), "by_pmid": dict(by_pmid),
    }


def index_sasbdb_summaries_metadata(
    transport: Callable[..., Any],
    *,
    extra_codes: Sequence[str] = (),
) -> Dict[str, Any]:
    """Two-phase SASBDB metadata indexer: `GET /codes/molecular_type/rna.json/` + `GET /summary/{code}.json/`."""
    rna_codes, rna_meta = fetch_sasbdb_rna_codes(transport)
    all_codes = sorted(set(rna_codes) | {str(c).strip().upper() for c in extra_codes if str(c).strip()})
    idx = fetch_sasbdb_summaries_for_codes(transport, all_codes)
    idx["n_rna_codes"] = rna_meta["n_unique_codes"]
    idx["rna_codes_format"] = rna_meta["observed_row_format"]
    return idx


def match_sasbdb_for_entry(entry_raw: Dict[str, Any], sas_index: Dict[str, Any]) -> List[Dict[str, Any]]:
    eid = str(entry_raw["entry_id"]).upper()
    hits_by_code: Dict[str, Dict[str, Any]] = {}
    basis_by_code: Dict[str, Set[str]] = defaultdict(set)

    def _add(recs: Sequence[Dict[str, Any]], tag: str) -> None:
        for r in recs:
            c = r["code"]
            hits_by_code[c] = r
            basis_by_code[c].add(tag)

    _add(sas_index["by_pdb"].get(eid, ()), f"pdb_id:{eid}")
    for up in (entry_raw.get("uniprot_ids") or []):
        _add(sas_index["by_uniprot"].get(str(up).upper(), ()), f"uniprot:{str(up).upper()}")
    raw_doi = str(entry_raw.get("primary_doi") or "").strip()
    doi = (_norm_doi_strict(raw_doi) or raw_doi.lower()) if raw_doi else ""
    if doi:
        _add(sas_index["by_doi"].get(doi, ()), f"doi:{doi}")
    raw_pmid = entry_raw.get("primary_pmid")
    pmid = (_norm_pmid_strict(raw_pmid) or str(raw_pmid).strip()) if raw_pmid not in (None, "") else ""
    if pmid:
        _add(sas_index["by_pmid"].get(pmid, ()), f"pmid:{pmid}")

    return [{**hits_by_code[c], "match_basis": sorted(basis_by_code[c])} for c in sorted(hits_by_code.keys())]


def _norm_bmrb_id_scalar(val: Any, field: str) -> str:
    if isinstance(val, bool) or val is None:
        raise Gate0ATransportError(f"ERR_BAD_BMRB_ID_SCALAR:{field}:{val!r}")
    if isinstance(val, int):
        if val <= 0:
            raise Gate0ATransportError(f"ERR_NONPOSITIVE_BMRB_INT:{field}:{val!r}")
        return str(val)
    if isinstance(val, str):
        s = val.strip()
        if not s or not BMRB_STR_ID_RE.fullmatch(s):
            raise Gate0ATransportError(f"ERR_BAD_BMRB_ID_SCALAR:{field}:{val!r}")
        if s.isdigit() and int(s) <= 0:
            raise Gate0ATransportError(f"ERR_NONPOSITIVE_BMRB_STR:{field}:{val!r}")
        return s
    raise Gate0ATransportError(f"ERR_BAD_BMRB_ID_SCALAR:{field}:{val!r}")


def _require_nonblank_str_list(container: Dict[str, Any], field: str) -> List[str]:
    """Strict list[str] rejecting ANY empty or whitespace-only element (`#1 §425.2 #1`)."""
    if field not in container:
        raise Gate0ATransportError(f"ERR_MISSING_REQUIRED_FIELD:{field}")
    val = container[field]
    if not isinstance(val, list):
        raise Gate0ATransportError(f"ERR_EXPECTED_LIST_OF_STR:{field}:got={type(val).__name__}")
    out: List[str] = []
    for item in val:
        if not isinstance(item, str):
            raise Gate0ATransportError(f"ERR_NON_STR_ELEMENT_IN_LIST:{field}:{item!r}")
        s = item.strip()
        if not s:
            raise Gate0ATransportError(f"ERR_EMPTY_STR_ELEMENT_IN_LIST:{field}:{item!r}")
        out.append(s)
    return out


def fetch_bmrb_pdb_mapping_with_counts(transport: Callable[..., Any]) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    """
    Returns `(pdb_to_bmrb_ids, unit_counts)` with SAME-UNIT outer accounting (`n_raw_pdb_occurrences` vs
    `n_unique_row_pdb_ids`, preserving `unique <= raw` unconditionally for forward & inverted rows!) plus
    all original 6 counts (`#1 §425.2 #1`, `#2 §255 III`):
      - Mutually exclusive row shapes ONLY (conflicting keys like `pdb_id + bmrb_id + bmrb_ids` HARD-REJECTED):
          1. Forward list:   `{"pdb_id": str, "bmrb_ids": list[str | positive_int]}` (no `bmrb_id`/`pdb_ids`)
          2. Forward scalar: `{"pdb_id": str, "bmrb_id": str | positive_int}`       (no `bmrb_ids`/`pdb_ids`)
          3. Inverted list:  `{"bmrb_id": str | positive_int, "pdb_ids": list[str]}` (no `pdb_id`/`bmrb_ids`;
             explicit `pdb_ids: []` allowed & counted in `n_raw_rows` and `n_inverted_empty_pdb_rows`, contributing
             0 to `n_raw_pdb_occurrences` and `n_unique_row_pdb_ids`).
    """
    raw = transport(BMRB_PDB_MAP_URL, None)
    if not isinstance(raw, list):
        raise Gate0ATransportError("ERR_BMRB_MAP_NOT_LIST")
    all_row_pdbs: Set[str] = set()
    by_pdb: Dict[str, Set[str]] = defaultdict(set)
    n_raw_pdb_occurrences = 0
    n_raw_pair_items = 0
    n_inverted_empty_pdb_rows = 0
    for idx_i, row in enumerate(raw):
        if not isinstance(row, dict):
            raise Gate0ATransportError(f"ERR_BMRB_MALFORMED_ROW:idx={idx_i}")
        has_pdb_s = "pdb_id" in row
        has_pdb_l = "pdb_ids" in row
        has_bm_s = "bmrb_id" in row
        has_bm_l = "bmrb_ids" in row
        if (has_pdb_s and has_pdb_l) or (has_bm_s and has_bm_l):
            raise Gate0ATransportError(f"ERR_BMRB_CONFLICTING_ROW_SHAPE:idx={idx_i}")
        if has_pdb_s and has_bm_l:
            if not isinstance(row.get("pdb_id"), str) or not row["pdb_id"].strip():
                raise Gate0ATransportError(f"ERR_BMRB_MALFORMED_ROW:idx={idx_i}")
            pid = row["pdb_id"].strip().upper()
            n_raw_pdb_occurrences += 1
            all_row_pdbs.add(pid)
            braw = row["bmrb_ids"]
            if not isinstance(braw, list):
                raise Gate0ATransportError(f"ERR_EXPECTED_LIST_OF_STR:bmrb_ids:got={type(braw).__name__}")
            bids = [_norm_bmrb_id_scalar(b, "bmrb_ids") for b in braw]
            n_raw_pair_items += len(bids)
            for bid in bids:
                by_pdb[pid].add(bid)
        elif has_pdb_s and has_bm_s:
            if not isinstance(row.get("pdb_id"), str) or not row["pdb_id"].strip():
                raise Gate0ATransportError(f"ERR_BMRB_MALFORMED_ROW:idx={idx_i}")
            pid = row["pdb_id"].strip().upper()
            n_raw_pdb_occurrences += 1
            all_row_pdbs.add(pid)
            bid = _norm_bmrb_id_scalar(row["bmrb_id"], "bmrb_id")
            n_raw_pair_items += 1
            by_pdb[pid].add(bid)
        elif has_bm_s and has_pdb_l:
            bid = _norm_bmrb_id_scalar(row["bmrb_id"], "bmrb_id")
            pids = _require_nonblank_str_list(row, "pdb_ids")
            if len(pids) == 0:
                n_inverted_empty_pdb_rows += 1
            else:
                n_raw_pdb_occurrences += len(pids)
                n_raw_pair_items += len(pids)
                for p_raw in pids:
                    pid = p_raw.upper()
                    all_row_pdbs.add(pid)
                    by_pdb[pid].add(bid)
        elif has_pdb_s:
            raise Gate0ATransportError("ERR_MISSING_REQUIRED_FIELD:bmrb_ids")
        else:
            raise Gate0ATransportError(f"ERR_BMRB_MALFORMED_ROW:idx={idx_i}")
    out = {k: sorted(v) for k, v in sorted(by_pdb.items())}
    n_unique_pairs = sum(len(v) for v in out.values())
    return out, {
        "n_raw_rows": len(raw),
        "n_raw_pdb_occurrences": n_raw_pdb_occurrences,
        "n_raw_pair_items": n_raw_pair_items,
        "n_unique_row_pdb_ids": len(all_row_pdbs),
        "n_unique_mapped_pdb_ids": len(out),
        "n_unique_pdb_ids": len(all_row_pdbs),
        "n_unique_pdb_bmrb_pairs": n_unique_pairs,
        "n_inverted_empty_pdb_rows": n_inverted_empty_pdb_rows,
    }


def fetch_bmrb_pdb_mapping(transport: Callable[..., Any]) -> Dict[str, List[str]]:
    out, _ = fetch_bmrb_pdb_mapping_with_counts(transport)
    return out


def fetch_epmc_mentions_for_pdb(
    transport: Callable[..., Any],
    entry_id: str,
    primary_doi: Optional[str] = None,
    *,
    page_size: int = 25,
    max_pages: int = 20,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Rejects `hitCount` drift across pages (`26 -> 27`) AND rejects `hitCount == 0` with non-empty rows (`Codex #1 §391.4.4`)!"""
    q_parts = [f'"{entry_id.upper()}"']
    if primary_doi and str(primary_doi).strip():
        clean_doi = str(primary_doi).strip().replace('"', "")
        if clean_doi:
            q_parts.append(f'DOI:"{clean_doi}"')
    q_str = urllib.parse.quote(" OR ".join(q_parts), safe="")

    cursor = "*"
    pages = 0
    hit_count: Optional[int] = None
    raw_seen = 0
    by_key: Dict[str, Dict[str, Any]] = {}
    truncated = False

    while True:
        if pages >= max_pages:
            truncated = True
            break
        cur_enc = urllib.parse.quote(cursor, safe="")
        url = f"{EPMC_SEARCH_BASE_URL}?query={q_str}&format=json&resultType=core&pageSize={page_size}&cursorMark={cur_enc}"
        resp = transport(url, None)
        pages += 1
        if not isinstance(resp, dict) or "hitCount" not in resp or "resultList" not in resp:
            raise Gate0ATransportError(f"ERR_EPMC_MISSING_HITCOUNT_OR_RESULTLIST:{entry_id}")
        hc = resp["hitCount"]
        if not isinstance(hc, int) or isinstance(hc, bool) or hc < 0:
            raise Gate0ATransportError(f"ERR_EPMC_BAD_HITCOUNT:{hc!r}")
        if hit_count is None:
            hit_count = hc
        elif hc != hit_count:
            raise Gate0ATransportError(f"ERR_EPMC_HITCOUNT_DRIFT:{entry_id}:{hit_count}!={hc}")
        rl = resp["resultList"]
        if not isinstance(rl, dict) or not isinstance(rl.get("result"), list):
            raise Gate0ATransportError(f"ERR_EPMC_BAD_RESULT_LIST:{entry_id}")
        rows = rl["result"]
        if hit_count == 0 and len(rows) > 0:
            raise Gate0ATransportError(f"ERR_EPMC_ZERO_HITCOUNT_WITH_ROWS:{entry_id}:rows={len(rows)}")
        raw_seen += len(rows)
        for art in rows:
            if not isinstance(art, dict):
                raise Gate0ATransportError(f"ERR_EPMC_NON_DICT_ARTICLE:{entry_id}")
            skey = str(art.get("id") or art.get("pmid") or art.get("doi") or "").strip()
            if not skey:
                raise Gate0ATransportError(f"ERR_EPMC_ARTICLE_MISSING_STABLE_KEY:{entry_id}")
            by_key[skey] = {
                "stable_key": skey,
                "pmid": str(art.get("pmid") or ""),
                "doi": str(art.get("doi") or ""),
                "title": str(art.get("title") or ""),
                "abstract": str(art.get("abstractText") or ""),
            }
        nxt_cursor = resp.get("nextCursorMark")
        if hit_count == 0 or len(rows) == 0 or not nxt_cursor or nxt_cursor == cursor:
            break
        if len(by_key) >= hit_count:
            break
        cursor = str(nxt_cursor)

    if not truncated and hit_count is not None:
        if len(by_key) != hit_count or raw_seen > hit_count:
            raise Gate0ATransportError(f"ERR_EPMC_COUNT_MISMATCH:{entry_id}:unique={len(by_key)},raw={raw_seen},hitCount={hit_count}")

    status = "TRUNCATED_PAGE_CAP" if truncated else ("COMPLETE_ZERO" if hit_count == 0 else "COMPLETE_HITS")
    return [by_key[k] for k in sorted(by_key.keys())], {
        "status": status, "complete": (not truncated), "hit_count": hit_count,
        "raw_rows_seen": raw_seen, "n_unique_records": len(by_key), "pages": pages,
    }


# ============================================================================
# Isolated Local Subprocess Wrappers & Strict `#7B` MMseqs/cmscan Parsers
# ============================================================================

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_isolated_local_tool_subprocess(
    *,
    tool_name: str,
    binary_path: Path,
    expected_binary_sha256: str,
    argv_args: Sequence[str],
    expected_output_path: Path,
    timeout_s: float = 300.0,
    drop_to_nobody_if_root: bool = True,
) -> Dict[str, Any]:
    bin_p = binary_path.resolve()
    if not bin_p.is_file():
        raise Gate0AInputError(f"ERR_MISSING_LOCAL_TOOL:{tool_name}:{bin_p}")
    actual_sha = _sha256_file(bin_p)
    if actual_sha != expected_binary_sha256:
        raise Gate0AInputError(f"ERR_LOCAL_TOOL_SHA_MISMATCH:{tool_name}:{actual_sha}!={expected_binary_sha256}")

    clean_env = {
        "PATH": "/usr/bin:/bin",
        "LC_ALL": "C",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
    }
    full_argv = [str(bin_p)] + [str(a) for a in argv_args]
    if drop_to_nobody_if_root and os.geteuid() == 0:
        exec_argv = ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--"] + full_argv
    else:
        exec_argv = full_argv

    proc = subprocess.run(exec_argv, shell=False, env=clean_env, capture_output=True, timeout=timeout_s, check=False)
    out_exists = expected_output_path.is_file()
    out_sha = _sha256_file(expected_output_path) if out_exists else None
    out_lines = len(expected_output_path.read_bytes().splitlines()) if out_exists else 0
    return {
        "tool_name": tool_name, "binary_path": str(bin_p), "binary_sha256": actual_sha,
        "argv": full_argv, "dropped_to_nobody": bool(drop_to_nobody_if_root and os.geteuid() == 0),
        "env_allowlist_keys": sorted(clean_env.keys()), "timeout_s": timeout_s,
        "returncode": proc.returncode,
        "stdout_bytes": len(proc.stdout), "stdout_sha256": hashlib.sha256(proc.stdout).hexdigest(),
        "stderr_bytes": len(proc.stderr), "stderr_sha256": hashlib.sha256(proc.stderr).hexdigest(),
        "stderr_text": proc.stderr.decode("utf-8", errors="replace"),
        "output_exists": out_exists, "output_sha256": out_sha, "output_lines": out_lines,
    }


def parse_mmseqs_bilateral_hits(
    tsv_lines: Iterable[str],
    *,
    valid_entity_ids: Set[str],
    max_seqs_cap: int = 10000,
    seq_by_entity_id: Optional[Dict[str, str]] = None,
) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """
    Exact `#7B Pre-Lock v2.0 §2.2` MMseqs2 parser (`Codex #1 §391.4.3`):
      - Diagonal self-hit requires FULL-LENGTH identity (`qstart == 1, qend == qlen, tstart == 1,
        tend == tlen, fident == 1.0`, rejecting truncated diagonal rows on canonical 20-AA sequences!);
      - Only when `seq_by_entity_id` is explicitly supplied AND a sequence contains non-20 BLOSUM62
        ambiguous/negative AA (`X`, `U`, `O`, `J`), allows audited local diagonal self-hit
        (`fident == 1.0, qstart == tstart, qend == tend`) per Card #7B v7 rule;
      - Verifies zero `--max-seqs` cap truncation (`max_hits_per_query < max_seqs_cap`)!
    """
    non20_neg = frozenset("XUOJ")
    edges: Set[Tuple[str, str]] = set()
    full_self_hits: Set[str] = set()
    partial_non20_self_hits: Dict[str, Dict[str, Any]] = {}
    hits_per_query: Dict[str, int] = defaultdict(int)
    n_rows = 0
    for raw_line in tsv_lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 10:
            raise Gate0AInputError(f"ERR_MMSEQS_BAD_ROW_COLS:{len(parts)}")
        n_rows += 1
        q, t = parts[0].strip(), parts[1].strip()
        fident = float(parts[2])
        qstart, qend, qlen = int(parts[4]), int(parts[5]), int(parts[6])
        tstart, tend, tlen = int(parts[7]), int(parts[8]), int(parts[9])
        hits_per_query[q] += 1
        if q == t:
            if q in valid_entity_ids and fident == 1.0 and qstart == tstart and qend == tend:
                if qstart == 1 and qend == qlen:
                    full_self_hits.add(q)
                elif seq_by_entity_id is not None and q in seq_by_entity_id:
                    qseq = seq_by_entity_id[q]
                    n20 = sorted({ch for ch in qseq if ch in non20_neg})
                    if n20 and (qend - qstart + 1) >= 1:
                        partial_non20_self_hits[q] = {
                            "uid": q, "qstart": qstart, "qend": qend, "qlen": qlen, "non20_chars": n20
                        }
            continue
        if q in valid_entity_ids and t in valid_entity_ids:
            q_cov_ok = (qend - qstart + 1) * 2 >= qlen
            t_cov_ok = (tend - tstart + 1) * 2 >= tlen
            if fident >= 0.30 and q_cov_ok and t_cov_ok:
                edges.add((min(q, t), max(q, t)))
    self_ok = full_self_hits | set(partial_non20_self_hits.keys())
    missing_self = sorted(valid_entity_ids - self_ok)
    partial_audit = [partial_non20_self_hits[u] for u in sorted(partial_non20_self_hits.keys()) if u not in full_self_hits]
    max_hpq = max(hits_per_query.values()) if hits_per_query else 0
    cap_ok = (max_hpq < max_seqs_cap)
    return sorted(edges), {
        "n_rows": n_rows, "n_edges": len(edges),
        "missing_full_length_self_hits": missing_self,
        "partial_non20_local_self_hit_audit": partial_audit,
        "max_hits_per_query": max_hpq, "max_seqs_cap": max_seqs_cap, "cap_not_truncated": cap_ok,
        "complete": (len(missing_self) == 0 and cap_ok),
    }


def parse_cmscan_rfam_tblout(tblout_lines: Iterable[str], *, max_evalue: float = 1e-5) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    hits: Dict[str, Set[str]] = defaultdict(set)
    n_rows = 0
    for raw_line in tblout_lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split()
        if len(cols) < 16:
            raise Gate0AInputError(f"ERR_CMSCAN_BAD_ROW_COLS:{len(cols)}")
        n_rows += 1
        rfam_acc = cols[1].strip().upper()
        qname = cols[2].strip().upper()
        evalue = float(cols[15])
        if evalue <= max_evalue:
            hits[qname].add(rfam_acc)
    return {k: sorted(v) for k, v in sorted(hits.items())}, {"n_rows": n_rows, "n_queries_with_hits": len(hits)}


# ============================================================================
# V1.0 Production Strict Manifest Validators, Pure-Stdlib Protenix CCD Counter,
# Separate Historical-80 GraphQL Fetcher, & Live Local Tool Pipelines (`§403.3`)
# ============================================================================

REQUIRED_RFAM_INDEX_FILES: Tuple[str, ...] = ("Rfam.cm.i1f", "Rfam.cm.i1i", "Rfam.cm.i1m", "Rfam.cm.i1p")
REQUIRED_H80_SOURCE_LEDGER_KEYS: Tuple[str, ...] = (
    "exposed56_v4",
    "card5_gate1_v6",
    "card6_gate2_step2a_v5",
    "card7b_gate1_v7_historical80_accounting_only",
)
_MMSEQS_LEGAL_PROT_AA = frozenset("ACDEFGHIKLMNPQRSTVWYBZJUOX")
_MMSEQS_BLOSUM_POS_AA = frozenset("ACDEFGHIKLMNPQRSTVWYBZ")
_MMSEQS_PURE_XUO_AA = frozenset("XUO")
_CMSCAN_IUPAC_RNA = frozenset("ABCDGHIKMNRSTUVWXY")


def _validate_asset_record_with_bytes(info: Any, label: str) -> Dict[str, Any]:
    if not isinstance(info, dict):
        raise Gate0AInputError(f"ERR_ASSET_REC_NOT_DICT:{label}")
    p = info.get("path")
    sha = info.get("sha256")
    ver = info.get("version")
    nbytes = info.get("bytes")
    if not isinstance(p, str) or not p.strip():
        raise Gate0AInputError(f"ERR_ASSET_BAD_PATH:{label}")
    if not isinstance(sha, str) or not SHA256_HEX_RE.fullmatch(sha):
        raise Gate0AInputError(f"ERR_ASSET_BAD_SHA256:{label}:{sha!r}")
    if not isinstance(ver, str) or not ver.strip():
        raise Gate0AInputError(f"ERR_ASSET_BAD_VERSION:{label}")
    if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0:
        raise Gate0AInputError(f"ERR_ASSET_BAD_BYTES:{label}:{nbytes!r}")
    return {"path": p.strip(), "version": ver.strip(), "bytes": nbytes, "sha256": sha}


def validate_local_assets_manifest_v1_0_strict(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Full V1.0 production asset validator (`#1 §403.3 #2`): requires exact bytes + 64-hex SHA-256 on all 5 primary assets + 4 Rfam index files + Rfam provenance ledger!"""
    if not isinstance(manifest, dict) or manifest.get("schema") != LOCAL_ASSETS_MANIFEST_SCHEMA:
        raise Gate0AInputError("ERR_BAD_LOCAL_ASSETS_MANIFEST_SCHEMA")
    assets = manifest.get("assets")
    if not isinstance(assets, dict):
        raise Gate0AInputError("ERR_LOCAL_ASSETS_MANIFEST_MISSING_ASSETS_DICT")
    validated_primary = {k: _validate_asset_record_with_bytes(assets.get(k), f"assets.{k}") for k in REQUIRED_LOCAL_ASSET_KEYS}
    idx_raw = manifest.get("rfam_cm_index_files")
    if not isinstance(idx_raw, dict):
        raise Gate0AInputError("ERR_LOCAL_ASSETS_MISSING_RFAM_INDEX_FILES")
    validated_indexes = {k: _validate_asset_record_with_bytes(idx_raw.get(k), f"rfam_cm_index_files.{k}") for k in REQUIRED_RFAM_INDEX_FILES}
    validated_ledger = _validate_asset_record_with_bytes(manifest.get("rfam_provenance_ledger"), "rfam_provenance_ledger")
    return {
        "schema": LOCAL_ASSETS_MANIFEST_SCHEMA,
        "assets": validated_primary,
        "rfam_cm_index_files": validated_indexes,
        "rfam_provenance_ledger": validated_ledger,
    }


def verify_local_assets_on_disk_v1_0(validated_manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Verify actual on-disk existence, exact byte length, and exact SHA-256 of ALL 10 pinned local asset files!"""
    checked: Dict[str, Dict[str, Any]] = {}
    items: List[Tuple[str, Dict[str, Any]]] = []
    for k, rec in sorted(validated_manifest["assets"].items()):
        items.append((f"assets.{k}", rec))
    for k, rec in sorted(validated_manifest["rfam_cm_index_files"].items()):
        items.append((f"rfam_cm_index_files.{k}", rec))
    items.append(("rfam_provenance_ledger", validated_manifest["rfam_provenance_ledger"]))
    for label, rec in items:
        p = Path(rec["path"])
        if not p.is_file():
            raise Gate0AInputError(f"ERR_LOCAL_ASSET_MISSING_ON_DISK:{label}:{p}")
        st = p.stat()
        if int(st.st_size) != int(rec["bytes"]):
            raise Gate0AInputError(f"ERR_LOCAL_ASSET_BYTES_MISMATCH:{label}:disk={st.st_size},expected={rec['bytes']}")
        actual_sha = _sha256_file(p)
        if actual_sha != rec["sha256"]:
            raise Gate0AInputError(f"ERR_LOCAL_ASSET_SHA_MISMATCH:{label}:disk={actual_sha},expected={rec['sha256']}")
        checked[label] = {"path": str(p), "bytes": int(st.st_size), "sha256": actual_sha, "verified": True}
    return checked


def validate_historical_80_manifest_v1_0_strict(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Full V1.0 production historical-80 validator (`#1 §403.3 #2`): exact 80 IDs, zero 9U47, 1:1 entity_to_prot_seq_sha256 domain match, and 4 source ledgers!"""
    base = validate_historical_80_manifest_production(manifest)
    if set(base["entry_to_protein_entities"].keys()) != set(base["historical_ids"]):
        raise Gate0AInputError("ERR_HISTORICAL80_ENTITY_MAP_EXTRA_OR_MISSING_KEYS")
    seq_shas_raw = manifest.get("entity_to_prot_seq_sha256")
    if not isinstance(seq_shas_raw, dict):
        raise Gate0AInputError("ERR_HISTORICAL80_MISSING_ENTITY_SEQ_SHA256")
    seq_shas: Dict[str, str] = {}
    for rk, rv in seq_shas_raw.items():
        if not isinstance(rk, str) or not rk.strip():
            raise Gate0AInputError(f"ERR_HISTORICAL80_BAD_SEQ_KEY:{rk!r}")
        ck = rk.strip().upper()
        if ck in seq_shas:
            raise Gate0AInputError(f"ERR_HISTORICAL80_SEQ_KEY_COLLISION:{ck}")
        if not isinstance(rv, str) or not SHA256_HEX_RE.fullmatch(rv):
            raise Gate0AInputError(f"ERR_HISTORICAL80_BAD_SEQ_SHA256:{ck}:{rv!r}")
        seq_shas[ck] = rv
    expected_eks = sorted(ek for eks in base["entry_to_protein_entities"].values() for ek in eks)
    if sorted(seq_shas.keys()) != expected_eks:
        raise Gate0AInputError(
            f"ERR_HISTORICAL80_SEQ_SHA_DOMAIN_MISMATCH:n_map={len(seq_shas)},n_expected={len(expected_eks)}"
        )
    ledgers_raw = manifest.get("source_ledgers")
    if not isinstance(ledgers_raw, dict):
        raise Gate0AInputError("ERR_HISTORICAL80_MISSING_SOURCE_LEDGERS")
    validated_ledgers = {
        k: _validate_asset_record_with_bytes(ledgers_raw.get(k), f"source_ledgers.{k}")
        for k in REQUIRED_H80_SOURCE_LEDGER_KEYS
    }
    base["entity_to_prot_seq_sha256"] = seq_shas
    base["source_ledgers"] = validated_ledgers
    base["n_total_historical_protein_entities"] = len(seq_shas)
    return base


def load_protenix_ccd_heavy_atom_counts(
    components_cif_path: Path,
    needed_ccd_codes: Iterable[str],
) -> Dict[str, int]:
    """
    Pure-stdlib streaming CCD parser on pinned `components.cif` matching Protenix
    `get_component_atom_array(code, keep_leaving_atoms=False, keep_hydrogens=False)` 1:1
    (non-H, non-D, non-leaving heavy atoms per non-standard monomer)!
    """
    wanted = {str(c).strip().upper() for c in needed_ccd_codes if isinstance(c, str) and str(c).strip()}
    if not wanted:
        return {}
    if not components_cif_path.is_file():
        raise Gate0AInputError(f"ERR_MISSING_PROTENIX_CCD_CIF:{components_cif_path}")
    found: Dict[str, int] = {}
    in_wanted: Optional[str] = None
    in_loop = False
    cols: List[str] = []
    is_atom_loop = False
    atom_cnt = 0
    single_vals: Dict[str, str] = {}

    def _finalize(code: str, cnt: int, sv: Dict[str, str]) -> int:
        if cnt == 0 and "_chem_comp_atom.type_symbol" in sv:
            el = sv.get("_chem_comp_atom.type_symbol", "").upper()
            lv = sv.get("_chem_comp_atom.pdbx_leaving_atom_flag", "N").upper()
            if el not in ("H", "D") and lv != "Y":
                return 1
        return cnt

    with components_cif_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("data_"):
                if in_wanted is not None:
                    cnt_fin = _finalize(in_wanted, atom_cnt, single_vals)
                    if cnt_fin > 0:
                        found[in_wanted] = cnt_fin
                    if len(found) == len(wanted):
                        break
                code = s[5:].strip().upper()
                in_wanted = code if code in wanted else None
                in_loop = False
                cols = []
                is_atom_loop = False
                atom_cnt = 0
                single_vals = {}
                continue
            if in_wanted is None:
                continue
            if s == "loop_":
                in_loop = True
                cols = []
                is_atom_loop = False
                continue
            if s.startswith("_chem_comp_atom."):
                if in_loop:
                    cols.append(s.split()[0])
                    is_atom_loop = True
                else:
                    parts = s.split(None, 1)
                    if len(parts) == 2:
                        single_vals[parts[0]] = parts[1].strip().strip("'\"")
                continue
            if s.startswith("_"):
                in_loop = False
                is_atom_loop = False
                cols = []
                continue
            if is_atom_loop:
                if s.startswith(";"):
                    continue
                parts = s.split()
                if len(parts) >= len(cols) and "_chem_comp_atom.type_symbol" in cols and "_chem_comp_atom.pdbx_leaving_atom_flag" in cols:
                    ti = cols.index("_chem_comp_atom.type_symbol")
                    li = cols.index("_chem_comp_atom.pdbx_leaving_atom_flag")
                    el = parts[ti].strip("'\"").upper()
                    lv = parts[li].strip("'\"").upper()
                    if el not in ("H", "D") and lv != "Y":
                        atom_cnt += 1
    if in_wanted is not None and in_wanted not in found:
        cnt_fin = _finalize(in_wanted, atom_cnt, single_vals)
        if cnt_fin > 0:
            found[in_wanted] = cnt_fin
    return found


def fetch_rcsb_historical_80_metadata(
    transport: Callable[..., Any],
    *,
    historical_80_validated: Dict[str, Any],
    batch_size: int = 40,
    max_requests: int = 10,
    audit_log: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Strictly isolated RCSB GraphQL fetch for the frozen 80 historical PDB IDs (`#1 §403.3 #3`, `#1 §405.3 #3`, `#2 §243 III`).
    NEVER mixed into post-cutoff `RCSB_SEARCH` / `RCSB_GRAPHQL` window denominator `n_tot`!
    Distinguishes planned batches, batches attempted, HTTP attempts (including retries from `audit_log`),
    batches succeeded, entries fetched, entities verified, and actual HTTP response `raw_sha256` digests —
    preserving partial batch 1 counts if batch 2 fails!
    """
    h80_ids = sorted(historical_80_validated["historical_ids"])
    expected_seq_shas = historical_80_validated["entity_to_prot_seq_sha256"]
    expected_ent_map = historical_80_validated["entry_to_protein_entities"]
    if len(h80_ids) != 80:
        raise Gate0AInputError(f"ERR_HIST80_FETCH_NOT_80:{len(h80_ids)}")

    entity_prot_seq_can: Dict[str, str] = {}
    entity_uniprots: Dict[str, List[str]] = {}
    entity_cluster30s: Dict[str, List[str]] = {}
    entity_pfams: Dict[str, List[str]] = {}
    fetched_ids: Set[str] = set()
    seq_sha_mismatches: List[Dict[str, Any]] = []
    n_batches_planned = (len(h80_ids) + batch_size - 1) // batch_size
    n_batches_attempted = 0
    n_batches_aborted_pre_send = 0
    n_batches_succeeded = 0
    has_audit_log = isinstance(audit_log, list)
    n_http_attempts_logged = 0
    n_transport_calls_returned = 0
    response_body_sha256_list: List[str] = []
    batch_content_digests: List[str] = []
    batch_error: Optional[str] = None
    proxy_hard_stopped = False

    for b_idx, i in enumerate(range(0, len(h80_ids), batch_size)):
        if n_batches_attempted >= max_requests:
            batch_error = f"ERR_HIST80_REQUEST_BUDGET_EXCEEDED:{max_requests}"
            n_batches_aborted_pre_send += 1
            break
        chunk = h80_ids[i : i + batch_size]
        log_before = len(audit_log) if has_audit_log else 0
        n_batches_attempted += 1
        try:
            resp = transport(RCSB_GRAPHQL_URL, {"query": RCSB_HISTORICAL_80_PROT_GQL, "variables": {"ids": chunk}})
        except Exception as exc:
            err_s = str(exc)
            if "ERR_CLASH_PROXY" in err_s:
                proxy_hard_stopped = True
            if has_audit_log:
                new_evs = audit_log[log_before:]
                n_http_attempts_logged += len(new_evs)
                if len(new_evs) == 0:
                    n_batches_aborted_pre_send += 1
                for ev in new_evs:
                    if isinstance(ev.get("raw_sha256"), str) and SHA256_HEX_RE.fullmatch(ev["raw_sha256"]):
                        response_body_sha256_list.append(ev["raw_sha256"])
            else:
                is_after_resp = ("ERR_WALL_TIME_BUDGET_EXCEEDED_AFTER_RESPONSE" in err_s) or ("ERR_CLASH_PROXY_CONNECTION_REFUSED" in err_s)
                if (not is_after_resp) and any(tok in err_s for tok in ("ERR_HTTP_TOTAL_REQUEST_BUDGET_EXCEEDED", "ERR_WALL_TIME_BUDGET_EXCEEDED", "ERR_CLASH_PROXY")):
                    n_batches_aborted_pre_send += 1
            batch_error = f"BATCH_{b_idx}_TRANSPORT_ERROR:{exc}"
            break

        n_transport_calls_returned += 1
        if has_audit_log:
            new_evs = audit_log[log_before:]
            n_http_attempts_logged += len(new_evs)
            for ev in new_evs:
                if isinstance(ev.get("raw_sha256"), str) and SHA256_HEX_RE.fullmatch(ev["raw_sha256"]):
                    response_body_sha256_list.append(ev["raw_sha256"])

        if not isinstance(resp, dict) or (
            "errors" in resp and (resp["errors"] is None or not isinstance(resp["errors"], list) or len(resp["errors"]) > 0)
        ):
            batch_error = f"ERR_HIST80_GQL_ERROR:batch={b_idx}"
            break
        ents = ((resp.get("data") or {}).get("entries"))
        if not isinstance(ents, list) or len(ents) != len(chunk):
            batch_error = f"ERR_HIST80_GQL_COUNT_MISMATCH:batch={b_idx},chunk={len(chunk)},got={len(ents) if isinstance(ents, list) else None}"
            break
        batch_content_digests.append(sha256_canonical(ents))
        seen_chunk: Set[str] = set()
        chunk_bad = False
        for ge in ents:
            if not isinstance(ge, dict) or not isinstance(ge.get("rcsb_id"), str):
                batch_error = f"ERR_HIST80_GQL_BAD_ELEMENT:batch={b_idx}"
                chunk_bad = True
                break
            rid = ge["rcsb_id"].strip().upper()
            if rid in seen_chunk:
                batch_error = f"ERR_HIST80_GQL_DUP_ID:{rid}"
                chunk_bad = True
                break
            seen_chunk.add(rid)
            fetched_ids.add(rid)
            for pe in (ge.get("polymer_entities") or []):
                if not isinstance(pe, dict):
                    continue
                ep = pe.get("entity_poly") or {}
                if str(ep.get("type") or "").strip() != "polypeptide(L)":
                    continue
                pe_ids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
                ent_id = str(pe_ids.get("entity_id") or "").strip().upper()
                if not ent_id:
                    continue
                ek = f"{rid}_{ent_id}"
                seq_raw = ep.get("pdbx_seq_one_letter_code_can")
                if not isinstance(seq_raw, str) or not seq_raw.strip():
                    seq_sha_mismatches.append({"entity_key": ek, "reason": "MISSING_CANONICAL_SEQ"})
                    continue
                seq_clean = re.sub(r"\s+", "", seq_raw.strip().upper())
                actual_sha = hashlib.sha256(seq_clean.encode("utf-8")).hexdigest()
                if ek in expected_seq_shas:
                    if actual_sha != expected_seq_shas[ek]:
                        seq_sha_mismatches.append({"entity_key": ek, "reason": "SEQ_SHA_MISMATCH", "actual": actual_sha, "expected": expected_seq_shas[ek]})
                else:
                    seq_sha_mismatches.append({"entity_key": ek, "reason": "UNEXPECTED_EXTRA_PROT_ENTITY"})
                entity_prot_seq_can[ek] = seq_clean
                ups = sorted({str(u).strip().upper() for u in (pe_ids.get("uniprot_ids") or []) if isinstance(u, str) and u.strip()})
                if ups:
                    entity_uniprots[ek] = ups
                c30s = sorted({f"C30_{cm['cluster_id']}" for cm in (pe.get("rcsb_cluster_membership") or []) if isinstance(cm, dict) and cm.get("identity") == 30 and cm.get("cluster_id") is not None})
                if c30s:
                    entity_cluster30s[ek] = c30s
                pfs = sorted({str(ann.get("annotation_id")).strip().upper() for ann in (pe.get("rcsb_polymer_entity_annotation") or []) if isinstance(ann, dict) and str(ann.get("type") or "").strip().lower() == "pfam" and str(ann.get("annotation_id") or "").strip()})
                if pfs:
                    entity_pfams[ek] = pfs
        if chunk_bad:
            break
        if seen_chunk != set(chunk):
            batch_error = f"ERR_HIST80_GQL_ID_SET_MISMATCH:batch={b_idx}"
            break
        n_batches_succeeded += 1

    missing_eks = sorted(set(expected_seq_shas.keys()) - set(entity_prot_seq_can.keys()))
    for mek in missing_eks:
        seq_sha_mismatches.append({"entity_key": mek, "reason": "MISSING_EXPECTED_PROT_ENTITY"})

    n_verified = sum(
        1 for ek, want_s in expected_seq_shas.items()
        if ek in entity_prot_seq_can and hashlib.sha256(entity_prot_seq_can[ek].encode("utf-8")).hexdigest() == want_s
    )
    n_http_attempts_out: Optional[int] = n_http_attempts_logged if has_audit_log else None
    if has_audit_log:
        requests_used_out: Optional[int] = n_http_attempts_logged
    elif batch_error is not None:
        # Without audit_log on failure, exact HTTP attempts cannot be verified; never fabricate a guessed count (`#2 §245`).
        requests_used_out = None
    else:
        requests_used_out = n_transport_calls_returned
    all_ok = (
        batch_error is None
        and n_batches_succeeded == n_batches_planned
        and len(fetched_ids) == 80
        and sorted(fetched_ids) == h80_ids
        and len(seq_sha_mismatches) == 0
        and n_verified == len(expected_seq_shas)
        and (requests_used_out is not None and requests_used_out <= max_requests)
    )
    if response_body_sha256_list:
        payload_sha = sha256_canonical({"response_body_sha256_list": response_body_sha256_list})
        payload_kind = "HTTP_RESPONSE_RAW_BYTES_SHA256_LIST"
    elif batch_content_digests:
        payload_sha = sha256_canonical({"parsed_batch_content_digests": batch_content_digests})
        payload_kind = "MOCK_PARSED_CONTENT_DIGESTS_NO_HTTP_LOG"
    else:
        payload_sha = None
        payload_kind = "NO_RESPONSE_BODY_RECEIVED"

    receipt = {
        "status": ("COMPLETE_80" if all_ok else "FAILED"),
        "isolated_from_window_denominator_n_tot": True,
        "n_requested": 80,
        "n_fetched": len(fetched_ids),
        "unique_keys_sha256": (sha256_canonical(sorted(fetched_ids)) if fetched_ids else None),
        "n_batches_planned": n_batches_planned,
        "n_batches_attempted": n_batches_attempted,
        "n_batches_aborted_pre_send": n_batches_aborted_pre_send,
        "n_batches_succeeded": n_batches_succeeded,
        "n_http_attempts": n_http_attempts_out,
        "n_http_attempts_known": has_audit_log,
        "requests_used": requests_used_out,
        "proxy_hard_stopped": proxy_hard_stopped,
        "max_requests": max_requests,
        "n_entities_expected": len(expected_seq_shas),
        "n_entities_verified": n_verified,
        "seq_sha_mismatches": seq_sha_mismatches,
        "response_body_sha256_list": response_body_sha256_list,
        "payload_sha256": payload_sha,
        "payload_sha256_kind": payload_kind,
        "error": batch_error,
    }
    return {
        "entry_to_protein_entities": expected_ent_map,
        "entity_prot_seq_can": entity_prot_seq_can,
        "entity_uniprots": entity_uniprots,
        "entity_cluster30s": entity_cluster30s,
        "entity_pfams": entity_pfams,
    }, receipt


def build_protein_sp_edges_and_run_mmseqs(
    *,
    all_entity_prot_seqs: Dict[str, str],
    all_entity_uniprots: Dict[str, Sequence[str]],
    all_entity_cluster30s: Dict[str, Sequence[str]],
    all_entity_pfams: Dict[str, Sequence[str]],
    mmseqs_bin: Path,
    mmseqs_sha256: str,
    work_dir: Path,
    timeout_s: float = 1200.0,
    max_seqs_cap: int = 10000,
    drop_to_nobody_if_root: bool = False,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], bool, Dict[str, Any]]:
    """
    Build exact `#7B` protein S edges (`MMseqs2 ∪ UniProt ∪ cluster30`) and P edges (`Pfam`)
    using `#7B`-exact `mmseqs easy-search` flags and full-length self-hit + cap verification!
    """
    s_edges: Set[Tuple[str, str]] = set()
    p_edges: Set[Tuple[str, str]] = set()

    def _add_shared_feature_edges(feat_map: Dict[str, Sequence[str]], target_set: Set[Tuple[str, str]]) -> None:
        by_feat: Dict[str, Set[str]] = defaultdict(set)
        for ek, vals in feat_map.items():
            ek_u = str(ek).strip().upper()
            for v in (vals or ()):
                vs = str(v).strip().upper()
                if vs:
                    by_feat[vs].add(ek_u)
        for mems in by_feat.values():
            ms = sorted(mems)
            for i in range(len(ms)):
                for j in range(i + 1, len(ms)):
                    target_set.add((ms[i], ms[j]))

    _add_shared_feature_edges(all_entity_uniprots, s_edges)
    _add_shared_feature_edges(all_entity_cluster30s, s_edges)
    _add_shared_feature_edges(all_entity_pfams, p_edges)

    # Deduplicate alignable sequences (`#7B` exact PSEQ_<sha16> policy)
    uid_to_seq: Dict[str, str] = {}
    uid_to_eks: Dict[str, List[str]] = defaultdict(list)
    unalignable_all_xuo: List[str] = []
    illegal_aa_entities: List[str] = []

    for ek, raw_s in sorted(all_entity_prot_seqs.items()):
        ek_u = str(ek).strip().upper()
        s = re.sub(r"\s+", "", str(raw_s)).upper()
        if not s or any(ch not in _MMSEQS_LEGAL_PROT_AA for ch in s):
            illegal_aa_entities.append(ek_u)
            continue
        if not any(ch in _MMSEQS_BLOSUM_POS_AA for ch in s):
            if set(s).issubset(_MMSEQS_PURE_XUO_AA):
                unalignable_all_xuo.append(ek_u)
            else:
                illegal_aa_entities.append(ek_u)
            continue
        uid = "PSEQ_" + hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
        if uid in uid_to_seq and uid_to_seq[uid] != s:
            raise Gate0AInputError(f"ERR_MMSEQS_UID_COLLISION:{uid}")
        uid_to_seq[uid] = s
        uid_to_eks[uid].append(ek_u)

    # Identical sequences form S edges directly
    for eks in uid_to_eks.values():
        es = sorted(set(eks))
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                s_edges.add((es[i], es[j]))

    if illegal_aa_entities:
        return sorted(s_edges), sorted(p_edges), False, {
            "status": "FAILED", "returncode": 1, "asset_sha256": mmseqs_sha256,
            "output_sha256": sha256_canonical({"illegal_aa_entities": illegal_aa_entities}),
            "error": f"ERR_MMSEQS_ILLEGAL_AA:{illegal_aa_entities[:5]}",
        }

    if not uid_to_seq:
        return sorted(s_edges), sorted(p_edges), True, {
            "status": "COMPLETED", "returncode": 0, "asset_sha256": mmseqs_sha256,
            "output_sha256": sha256_canonical({"n_unique_prots": 0}),
            "n_unique_prots": 0, "n_mmseqs_edges": 0, "unalignable_all_xuo": unalignable_all_xuo,
        }

    mm_dir = work_dir / "mmseqs_run"
    mm_dir.mkdir(parents=True, exist_ok=True)
    fa_path = mm_dir / "all_prots.fa"
    out_tsv = mm_dir / "mmseqs_hits.tsv"
    tmp_sub = mm_dir / "tmp"
    tmp_sub.mkdir(exist_ok=True)
    fa_lines: List[str] = []
    for uid in sorted(uid_to_seq.keys()):
        fa_lines.append(f">{uid}\n{uid_to_seq[uid]}\n")
    fa_path.write_text("".join(fa_lines), encoding="utf-8")

    proc_rec = run_isolated_local_tool_subprocess(
        tool_name="mmseqs_protein_graph",
        binary_path=mmseqs_bin,
        expected_binary_sha256=mmseqs_sha256,
        argv_args=[
            "easy-search", str(fa_path), str(fa_path), str(out_tsv), str(tmp_sub),
            "--threads", "1", "--prefilter-mode", "1", "--min-ungapped-score", "1",
            "-e", "1e9", "--max-seqs", str(max_seqs_cap), "--mask", "0", "--comp-bias-corr", "0",
            "--format-output", "query,target,fident,alnlen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits",
        ],
        expected_output_path=out_tsv,
        timeout_s=timeout_s,
        drop_to_nobody_if_root=drop_to_nobody_if_root,
    )
    if proc_rec["returncode"] != 0 or not proc_rec["output_exists"]:
        return sorted(s_edges), sorted(p_edges), False, {
            "status": "FAILED", "returncode": proc_rec["returncode"],
            "asset_sha256": mmseqs_sha256,
            "output_sha256": proc_rec["output_sha256"] or proc_rec["stderr_sha256"],
            "stderr_sha256": proc_rec["stderr_sha256"],
            "error": "ERR_MMSEQS_NONZERO_OR_NO_OUTPUT",
        }

    uid_edges, parse_meta = parse_mmseqs_bilateral_hits(
        out_tsv.read_text(encoding="utf-8").splitlines(),
        valid_entity_ids=set(uid_to_seq.keys()),
        max_seqs_cap=max_seqs_cap,
        seq_by_entity_id=uid_to_seq,
    )
    for ua, ub in uid_edges:
        for ea in uid_to_eks[ua]:
            for eb in uid_to_eks[ub]:
                if ea != eb:
                    s_edges.add((min(ea, eb), max(ea, eb)))

    ok = bool(parse_meta["complete"])
    return sorted(s_edges), sorted(p_edges), ok, {
        "status": ("COMPLETED" if ok else "FAILED"),
        "returncode": (0 if ok else 2),
        "asset_sha256": mmseqs_sha256,
        "output_sha256": proc_rec["output_sha256"],
        "query_fa_sha256": _sha256_file(fa_path),
        "n_unique_prots": len(uid_to_seq),
        "unalignable_all_xuo_count": len(unalignable_all_xuo),
        "mmseqs_parse_meta": parse_meta,
    }


def run_cmscan_rfam_for_in_frame_rnas(
    *,
    in_frame_entry_rna_seqs: Dict[str, Sequence[Tuple[str, str]]],
    cmscan_bin: Path,
    cmscan_sha256: str,
    rfam_cm_path: Path,
    work_dir: Path,
    timeout_s: float = 1200.0,
    drop_to_nobody_if_root: bool = False,
) -> Tuple[Dict[str, List[str]], Dict[str, str], List[str], Dict[str, Any]]:
    """
    Run `#7B`-exact `cmscan` against pinned `Rfam 14.9` for all `in_frame` RNA entities >= 10 nt;
    entries with any `< 10 nt` RNA are explicitly tagged `RFAM_UNSCREENED_TOO_SHORT_LT_10NT`.
    """
    uid_to_seq: Dict[str, str] = {}
    entry_to_uids: Dict[str, List[str]] = defaultdict(list)
    short_rna_entries: Set[str] = set()
    sanitizations: List[Dict[str, Any]] = []

    for eid, rna_list in sorted(in_frame_entry_rna_seqs.items()):
        eid_u = str(eid).strip().upper()
        for ent_key, raw_seq in rna_list:
            s = re.sub(r"\s+", "", str(raw_seq)).upper().replace("T", "U")
            if len(s) < 10:
                short_rna_entries.add(eid_u)
                continue
            chars = list(s)
            reps = []
            for idx_c, ch in enumerate(chars):
                if ch not in _CMSCAN_IUPAC_RNA:
                    reps.append({"pos": idx_c, "orig": ch, "mapped": "N"})
                    chars[idx_c] = "N"
            s_clean = "".join(chars)
            if reps:
                sanitizations.append({"entry_id": eid_u, "entity_key": ent_key, "n_replacements": len(reps)})
            uid = "RSEQ_" + hashlib.sha256(s_clean.encode("utf-8")).hexdigest()[:16]
            uid_to_seq[uid] = s_clean
            entry_to_uids[eid_u].append(uid)

    entry_rfam_families: Dict[str, List[str]] = {}
    rna_rfam_status_by_entry: Dict[str, str] = {}

    if not uid_to_seq:
        for eid in sorted(in_frame_entry_rna_seqs.keys()):
            eid_u = str(eid).strip().upper()
            if eid_u in short_rna_entries:
                rna_rfam_status_by_entry[eid_u] = "RFAM_UNSCREENED_TOO_SHORT_LT_10NT"
            else:
                entry_rfam_families[eid_u] = []
                rna_rfam_status_by_entry[eid_u] = "RFAM_NO_HIT"
        return entry_rfam_families, rna_rfam_status_by_entry, sorted(short_rna_entries), {
            "status": "COMPLETED", "returncode": 0, "asset_sha256": cmscan_sha256,
            "output_sha256": sha256_canonical({"n_unique_rnas_queried": 0, "short": sorted(short_rna_entries)}),
            "n_unique_rnas_queried": 0, "n_sanitized": len(sanitizations),
        }

    cm_dir = work_dir / "cmscan_run"
    cm_dir.mkdir(parents=True, exist_ok=True)
    fa_path = cm_dir / "in_frame_rnas.fa"
    tbl_path = cm_dir / "rfam.tblout"
    fa_lines = [f">{uid}\n{uid_to_seq[uid]}\n" for uid in sorted(uid_to_seq.keys())]
    fa_path.write_text("".join(fa_lines), encoding="utf-8")

    proc_rec = run_isolated_local_tool_subprocess(
        tool_name="cmscan_rfam_14_9",
        binary_path=cmscan_bin,
        expected_binary_sha256=cmscan_sha256,
        argv_args=[
            "--rfam", "--nohmmonly", "--cpu", "1",
            "--mxsize", "2048", "--smxsize", "2048",
            "-E", "1e-5", "--incE", "1e-5", "--tblout", str(tbl_path),
            str(rfam_cm_path), str(fa_path),
        ],
        expected_output_path=tbl_path,
        timeout_s=timeout_s,
        drop_to_nobody_if_root=drop_to_nobody_if_root,
    )
    if proc_rec["returncode"] != 0 or not proc_rec["output_exists"]:
        for eid in sorted(in_frame_entry_rna_seqs.keys()):
            rna_rfam_status_by_entry[str(eid).strip().upper()] = "RFAM_NOT_RUN_OR_FAILED"
        return {}, rna_rfam_status_by_entry, sorted(short_rna_entries), {
            "status": "FAILED", "returncode": proc_rec["returncode"],
            "asset_sha256": cmscan_sha256,
            "output_sha256": proc_rec["output_sha256"] or proc_rec["stderr_sha256"],
            "stderr_sha256": proc_rec["stderr_sha256"],
            "error": "ERR_CMSCAN_NONZERO_OR_NO_OUTPUT",
        }

    uid_hits, parse_meta = parse_cmscan_rfam_tblout(tbl_path.read_text(encoding="utf-8").splitlines(), max_evalue=1e-5)
    for eid in sorted(in_frame_entry_rna_seqs.keys()):
        eid_u = str(eid).strip().upper()
        if eid_u in short_rna_entries:
            # Explicit conservative rule: if ANY RNA chain in entry is <10 nt unscreened, mark entry unscreened (do not claim complete!)
            rna_rfam_status_by_entry[eid_u] = "RFAM_UNSCREENED_TOO_SHORT_LT_10NT"
        else:
            fams: Set[str] = set()
            for uid in entry_to_uids.get(eid_u, ()):
                fams.update(uid_hits.get(uid.upper(), ()))
            entry_rfam_families[eid_u] = sorted(fams)
            rna_rfam_status_by_entry[eid_u] = ("RFAM_HIT" if fams else "RFAM_NO_HIT")

    return entry_rfam_families, rna_rfam_status_by_entry, sorted(short_rna_entries), {
        "status": "COMPLETED", "returncode": 0,
        "asset_sha256": cmscan_sha256,
        "output_sha256": proc_rec["output_sha256"],
        "query_fa_sha256": _sha256_file(fa_path),
        "n_unique_rnas_queried": len(uid_to_seq),
        "n_sanitized": len(sanitizations),
        "cmscan_parse_meta": parse_meta,
    }
