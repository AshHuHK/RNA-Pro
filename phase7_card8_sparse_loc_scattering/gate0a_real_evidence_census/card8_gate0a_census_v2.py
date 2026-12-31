#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A RC2 / v2`) Metadata-Only Real-Evidence Census Engine,
Exact `#7B` `R1–R4` De-Exposure, Strict Schema Validators, Isolated Local Tool Wrappers,
& Hardened Clash Firewall (`card8_gate0a_census_v2.py`).

Closes 100% of Codex #1 (§389.4.1–5, §389.5) and Codex #2 (§227 #1, #2, #3, #4):
  1. Strict `snapshot_date_iso` validation up front (`YYYY-MM-DD`, `>= 2025-07-01`,
     `<= authorized_capture_date_iso`), rejecting invalid snapshots immediately.
  2. Explicit per-source, per-entry, per-modality `retrieval_completeness_ledger` — missing,
     unqueried, failed, or page-capped retrieval NEVER collapses to `absent`, `UNEXPOSED`, or
     `EMPTY_REAL_ESTIMAND`!
  3. Exact `#7B Pre-Lock v2.0` protein de-exposure rules (`R1 ⊆ R2 ⊆ R3 ⊆ R4`) on unified
     entity-level `S` (sequence/identity) and `P` (direct Pfam) edges:
       - `R1`: `S(H) ∪ P(H)`
       - `R2` (locked primary): `S(H) ∪ S(P(S(H)))`
       - `R3`: full entity `S ∪ P` connected components touching `H`
       - `R4`: same-snapshot whole-PDB projection sensitivity on identical `S ∪ P` edges
     with tri-state exposure (`EXPOSED` / `UNEXPOSED` / `EXPOSURE_UNKNOWN`), completely separate
     RNA `Rfam 14.9` audit (`RFAM_HIT / RFAM_NO_HIT / RFAM_UNSCREENED_TOO_SHORT_LT_10NT /
     RFAM_NOT_RUN_OR_FAILED`), and frozen `historical_80_canonical` binding (`80` unique IDs) with
     `9U47` disclosed separately as a prior metadata encounter (NEVER silently inflating `80 -> 81`!).
  4. Feature-group membership builder (`confirmed_feature_groups`) preserving shared protein S-CC,
     Pfam `P`, `Rfam 14.9`, and same-complex memberships across every stratum/question/scenario
     without chain-splitting or false mixed-feature transitive closure!
  5. Hardened RCSB Search/GraphQL, BA1 `pdbx_struct_assembly_gen` cross-check, NCBI parent-chain
     root/cycle validator, pre-normalization raw method multiplicity check, Europe PMC cursor
     pagination (`nextCursorMark` + `hitCount` check), and strict SASBDB/BMRB type validators
     (rejecting string-instead-of-list, joining SASBDB across `pdb/uniprot/doi/pmid` with `match_basis`).
  6. Conservative automated auxiliary extraction: NMR+BMRB cross-refs stay `E3_unverified` pending
     usage adjudication (never auto-disqualified by cross-ref alone!); SASBDB `q_min/q_max` summary
     metadata NEVER proves `auditable_continuous_q_block = True`; same-publication SASBDB stays
     `E3_unverified` with overlap flag; complete worklist covers ALL unresolved records, edges,
     constraints, unknown controls, and unscreened short RNAs!
  7. Strict Clash endpoint+method allowlist, no-dup strict JSON parsing, non-timeout `URLError`
     excluded from retries, `Retry-After` cap, per-attempt raw SHA-256 audit log, and isolated
     read-only subprocess wrappers for `mmseqs` & `cmscan` (tested offline with mock substitutes).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import ssl
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from card8_gate0a_registry_v2 import (
    ALLOWED_GRAPH_RULES,
    ALLOWED_METHODS,
    Gate0ARegistryError,
    build_cartesian_registry,
    canonical_json_bytes,
    route_gate0a_question,
    sha256_canonical,
    solve_four_denominators_for_question,
)

# ============================================================================
# Pinned Constants, Endpoint Whitelist, & Schema Contracts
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
SASBDB_ALL_SUMMARY_URL: str = "https://www.sasbdb.org/rest-api/entry/summary/all.json"
BMRB_PDB_MAP_URL: str = "https://api.bmrb.io/v2/mappings/pdb/bmrb?match_type=exact"
EPMC_SEARCH_BASE_URL: str = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

# Strict (method, host, exact_path) endpoint whitelist (`Codex #1 §389.5`)
ALLOWED_METADATA_ENDPOINTS: Tuple[Tuple[str, str, str], ...] = (
    ("POST", "search.rcsb.org", "/rcsbsearch/v2/query"),
    ("POST", "data.rcsb.org", "/graphql"),
    ("GET", "www.sasbdb.org", "/rest-api/entry/summary/all.json"),
    ("GET", "api.bmrb.io", "/v2/mappings/pdb/bmrb"),
    ("GET", "www.ebi.ac.uk", "/europepmc/webservices/rest/search"),
)

FORBIDDEN_RAW_DATA_EXTENSIONS: Tuple[str, ...] = (
    ".cif", ".cif.gz", ".pdb", ".pdb.gz", ".bcif", ".bcif.gz", ".ent", ".ent.gz",
    ".map", ".map.gz", ".mrc", ".mrc.gz", ".ccp4", ".dat", ".sub", ".out",
    ".h5", ".hdf5", ".pt", ".pth", ".npz", ".npy", ".a3m", ".sto", ".fasta", ".fa",
)

TRANSIENT_HTTP_RETRY_CODES = frozenset({429, 500, 502, 503, 504})
MAX_HTTP_RESPONSE_BYTES: int = 64 * 1024 * 1024
MAX_HTTP_ATTEMPTS: int = 3
MAX_RETRY_AFTER_S: float = 15.0
DEFAULT_MAX_TOTAL_REQUESTS: int = 4000
DEFAULT_MAX_WORKLIST_ITEMS: int = 2000

CANONICAL_AA_20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
CANONICAL_RNA_4 = frozenset("ACGU")
PFAM_RE = re.compile(r"^PF[0-9]{5}$", re.ASCII)
UNIPROT_RE = re.compile(r"^[A-Z0-9]{6,10}$", re.ASCII)
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$", re.ASCII)

ADJUDICATION_MANIFEST_SCHEMA: str = "phase7_card8_gate0a_adjudication_manifest_v2"
HISTORICAL_80_MANIFEST_SCHEMA: str = "phase7_card8_gate0a_historical80_manifest_v2"
LOCAL_ASSETS_MANIFEST_SCHEMA: str = "phase7_card8_gate0a_local_assets_manifest_v2"

# Versioned offline API schema contracts (`Codex #1 §389.4.2`)
API_SCHEMA_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "RCSB_SEARCH_V2": {
        "endpoint": RCSB_SEARCH_URL, "method": "POST", "schema_version": "rcsbsearch_v2_2026_12",
        "required_top_keys": ["total_count"], "valid_zero_shape": {"total_count": 0, "result_set": []},
        "sort_key": "rcsb_id:asc", "pagination": "start+rows_with_zero_drift_check",
    },
    "RCSB_GRAPHQL_V1": {
        "endpoint": RCSB_GRAPHQL_URL, "method": "POST", "schema_version": "rcsb_graphql_v1_2026_12",
        "reject_nonempty_errors": True, "require_exact_id_set_match": True,
        "required_entry_subtrees": ["rcsb_id", "rcsb_accession_info", "exptl", "assemblies", "polymer_entities"],
    },
    "SASBDB_REST_SUMMARY": {
        "endpoint": SASBDB_ALL_SUMMARY_URL, "method": "GET", "schema_version": "sasbdb_summary_all_json_2026_12",
        "top_type": "list_of_objects", "paginated": False,
        "join_keys": ["pdb_ids", "uniprot_ids", "dois", "pmids"],
    },
    "BMRB_PDB_MAP_V2": {
        "endpoint": BMRB_PDB_MAP_URL, "method": "GET", "schema_version": "bmrb_v2_pdb_exact_2026_12",
        "top_type": "list_of_objects", "paginated": False, "cardinality": "1_pdb_to_many_bmrb",
    },
    "EUROPEPMC_REST_SEARCH": {
        "endpoint": EPMC_SEARCH_BASE_URL, "method": "GET", "schema_version": "epmc_rest_core_cursor_2026_12",
        "required_top_keys": ["hitCount", "resultList"], "pagination": "cursorMark_to_exhaustion_or_cap",
        "stable_record_key": "id_or_pmid_or_doi",
    },
}

PINNED_LOCAL_ASSETS_DECLARATION: Dict[str, Dict[str, str]] = {
    "nodes_dmp": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate1_ncbi_taxonomy_ref/nodes.dmp",
        "sha256": "8730c6884e1264b128b9b6c273a0529e0dea4483a150a105d5c662497988ea96",
    },
    "mmseqs_bin": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/openfold3/bin/mmseqs",
        "sha256": "d6d1bf1b50c095eb0cb66f685a7fb1d9b8b69497e1e88416fd48f28e313cc773",
    },
    "cmscan_bin": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/builds/infernal-1.1.3-native/bin/cmscan",
        "sha256": "e66dfff14a8398ff5c9c358984a31f45d673ffd469a7db79799e244f49755b23",
    },
    "rfam14_9_ledger": {
        "path": "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card5_rna_msa_2d_directx0/gate2_rfam14_9_provenance_ledger.json",
        "sha256": "3d2889549d36d41ce2d37f988f07a5a6adfa9f6d6c5c46a0d9acee0a74039a92",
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
    """Validate strict YYYY-MM-DD snapshot date >= 2025-07-01 and <= authorized_capture_date_iso."""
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
# Hardened Clash Proxy, Endpoint+Method Whitelist, & Per-Attempt Audit Transport
# ============================================================================

def validate_metadata_only_request(url: str, *, method: str) -> str:
    """
    Hard firewall: ONLY approved `(HTTP_METHOD, HTTPS_HOST, EXACT_PATH)` metadata endpoints,
    with ZERO raw coordinate/map/curve extensions or file-download hosts!
    """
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
    if (m_up, host, path) not in ALLOWED_METADATA_ENDPOINTS:
        raise Gate0ATransportError(f"ERR_ENDPOINT_OR_METHOD_NOT_ALLOWLISTED:method={m_up},host={host},path={path}")
    return url.strip()


def verify_clash_proxy_env(
    env_map: Optional[Dict[str, str]] = None,
    *,
    probe_tcp: bool = True,
) -> Dict[str, str]:
    """Mandatory AGENTS.md Clash enforcement (never falls back to direct internet!)."""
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
    timeout_s: float = 30.0,
    max_total_requests: int = DEFAULT_MAX_TOTAL_REQUESTS,
    min_interval_per_host_s: float = 0.0,
    audit_log: Optional[List[Dict[str, Any]]] = None,
    proxy_check_fn: Callable[..., Dict[str, str]] = verify_clash_proxy_env,
    sleep_fn: Callable[[float], None] = time.sleep,
    opener_open_fn: Optional[Callable[..., Any]] = None,
) -> Callable[..., Any]:
    """
    Create a Clash-pinned, TLS-verified, no-redirect, strict-JSON metadata transport with:
      - Exact `(method, host, path)` allowlist;
      - Strict `application/json` MIME check, strict UTF-8 / no-dup / finite JSON parsing, 64 MiB cap;
      - Retries ONLY on `{429, 500, 502, 503, 504}` and explicit timeouts (NEVER generic DNS/TLS `URLError`!),
        capped at `MAX_HTTP_ATTEMPTS = 3` with capped `Retry-After` and Clash re-check before every retry;
      - Full per-attempt audit record (canonical URL, request body SHA-256, batch/page key, UTC, status/error,
        retry reason, raw byte length, raw SHA-256, truncation flag, parsed count).
    """
    proxy_check_fn(probe_tcp=True)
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

    state = {"total_requests": 0, "last_host_ts": {}}

    def _fetch_json(url: str, post_payload: Optional[Dict[str, Any]] = None, *, batch_key: str = "") -> Any:
        method = "POST" if post_payload is not None else "GET"
        clean_url = validate_metadata_only_request(url, method=method)
        host = (urllib.parse.urlparse(clean_url).hostname or "").lower()
        data = canonical_json_bytes(post_payload) if post_payload is not None else None
        req_body_sha = hashlib.sha256(data).hexdigest() if data is not None else None
        headers = {"Accept": "application/json", "User-Agent": "TFG-RNP-Card8-Gate0A-MetadataCensus/2.0"}
        if data is not None:
            headers["Content-Type"] = "application/json"

        last_err: Optional[Exception] = None
        for attempt in range(1, MAX_HTTP_ATTEMPTS + 1):
            state["total_requests"] += 1
            if state["total_requests"] > max_total_requests:
                raise Gate0ATransportError(f"ERR_HTTP_TOTAL_REQUEST_BUDGET_EXCEEDED:{max_total_requests}")
            if min_interval_per_host_s > 0.0:
                prev = state["last_host_ts"].get(host)
                now = time.monotonic()
                if prev is not None and (now - prev) < min_interval_per_host_s:
                    sleep_fn(min_interval_per_host_s - (now - prev))
                state["last_host_ts"][host] = time.monotonic()

            if attempt > 1:
                proxy_check_fn(probe_tcp=True)

            req = urllib.request.Request(clean_url, data=data, headers=headers, method=method)
            utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            try:
                with open_call(req, timeout=timeout_s) as resp:
                    status = int(getattr(resp, "status", 200))
                    raw_ctype = str(resp.headers.get("Content-Type", ""))
                    media_type = raw_ctype.split(";")[0].strip().lower()
                    raw = resp.read(MAX_HTTP_RESPONSE_BYTES + 1)
                    truncated = len(raw) > MAX_HTTP_RESPONSE_BYTES
                    raw_sha = hashlib.sha256(raw).hexdigest()
                    if status != 200:
                        if audit_log is not None:
                            audit_log.append({
                                "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                                "utc": utc_now, "req_body_sha256": req_body_sha, "status": status,
                                "error_class": "NON_200_STATUS", "retry_reason": None,
                                "raw_bytes": len(raw), "raw_sha256": raw_sha, "truncated": truncated, "parsed_ok": False,
                            })
                        raise Gate0ATransportError(f"ERR_HTTP_STATUS_NOT_200:{status}:{clean_url}")
                    if media_type != "application/json":
                        if audit_log is not None:
                            audit_log.append({
                                "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                                "utc": utc_now, "req_body_sha256": req_body_sha, "status": status,
                                "error_class": "NON_JSON_MEDIA_TYPE", "retry_reason": None,
                                "raw_bytes": len(raw), "raw_sha256": raw_sha, "truncated": truncated, "parsed_ok": False,
                            })
                        raise Gate0ATransportError(f"ERR_NON_JSON_CONTENT_TYPE:{raw_ctype!r}:{clean_url}")
                    if truncated:
                        if audit_log is not None:
                            audit_log.append({
                                "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                                "utc": utc_now, "req_body_sha256": req_body_sha, "status": status,
                                "error_class": "RESPONSE_TRUNCATED_OVER_MAX_BYTES", "retry_reason": None,
                                "raw_bytes": len(raw), "raw_sha256": raw_sha, "truncated": True, "parsed_ok": False,
                            })
                        raise Gate0ATransportError(f"ERR_HTTP_RESPONSE_EXCEEDS_MAX_BYTES:{clean_url}")
                    parsed = strict_json_loads_no_dup(raw)
                    p_count = len(parsed) if isinstance(parsed, (list, dict)) else 1
                    if audit_log is not None:
                        audit_log.append({
                            "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                            "utc": utc_now, "req_body_sha256": req_body_sha, "status": status,
                            "error_class": None, "retry_reason": None,
                            "raw_bytes": len(raw), "raw_sha256": raw_sha, "truncated": False,
                            "parsed_ok": True, "parsed_top_len": p_count,
                        })
                    return parsed
            except urllib.error.HTTPError as he:
                last_err = he
                retryable = (he.code in TRANSIENT_HTTP_RETRY_CODES) and (attempt < MAX_HTTP_ATTEMPTS)
                if audit_log is not None:
                    audit_log.append({
                        "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                        "utc": utc_now, "req_body_sha256": req_body_sha, "status": he.code,
                        "error_class": "HTTP_ERROR", "retry_reason": (f"TRANSIENT_HTTP_{he.code}" if retryable else None),
                        "raw_bytes": 0, "raw_sha256": None, "truncated": False, "parsed_ok": False,
                    })
                if retryable:
                    sleep_fn(_parse_retry_after_capped(getattr(he, "headers", None), float(attempt)))
                    continue
                raise Gate0ATransportError(f"ERR_HTTP_ERROR:code={he.code},url={clean_url}") from he
            except Exception as exc:
                if isinstance(exc, Gate0ATransportError):
                    raise
                last_err = exc
                is_to = _is_explicit_timeout_exc(exc)
                retryable = is_to and (attempt < MAX_HTTP_ATTEMPTS)
                if audit_log is not None:
                    audit_log.append({
                        "url": clean_url, "method": method, "batch_key": batch_key, "attempt": attempt,
                        "utc": utc_now, "req_body_sha256": req_body_sha, "status": None,
                        "error_class": ("TIMEOUT" if is_to else type(exc).__name__),
                        "retry_reason": ("EXPLICIT_TIMEOUT" if retryable else None),
                        "raw_bytes": 0, "raw_sha256": None, "truncated": False, "parsed_ok": False,
                    })
                if retryable:
                    sleep_fn(float(attempt))
                    continue
                raise Gate0ATransportError(f"ERR_NON_RETRYABLE_TRANSPORT:{type(exc).__name__}:{clean_url}:{exc}") from exc
        raise Gate0ATransportError(f"ERR_HTTP_EXHAUSTED:{clean_url}:{last_err}")

    return _fetch_json


# ============================================================================
# Hardened Taxonomy, BA1 Operator Parser, & Eligibility Frame (`§389.4.3`)
# ============================================================================

def parse_ncbi_nodes_lines(lines: Iterable[str]) -> Dict[int, int]:
    parents: Dict[int, int] = {}
    for line in lines:
        parts = line.split("\t|\t")
        if len(parts) >= 2:
            parents[int(parts[0].strip())] = int(parts[1].strip())
    return parents


def validate_taxid_lineage(tid: Any, parents: Dict[int, int]) -> Tuple[str, Optional[bool]]:
    """
    Validate full NCBI parent chain to unique root `1` (`Codex #1 §389.4.3`):
      - Rejects bools, non-ints, <= 0, missing taxids;
      - Rejects broken parent chains (parent missing from `parents`) AND cycles not at root `1`!
      - Returns `("OK", is_viral)` or `("ERR_...", None)`.
    """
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
            # Self-loop at non-root node!
            return "NCBI_NONROOT_SELF_LOOP", None
        cur = nxt


def normalize_experimental_method(raw_methods: Sequence[Any]) -> Tuple[Optional[str], Optional[str]]:
    """
    Check raw experimental method multiplicity BEFORE normalizing (`Codex #1 §389.4.3`):
      - `["SOLUTION NMR", "SOLID-STATE NMR"]` -> `EXCLUDED_HYBRID_MULTI_METHOD`!
      - Empty or non-string -> excluded.
    """
    raw_clean: List[str] = []
    for m in raw_methods:
        if not isinstance(m, str) or not m.strip():
            return None, "EXCLUDED_INVALID_METHOD_VALUE"
        raw_clean.append(m.strip().upper())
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
    """
    Exact parser for mmCIF `pdbx_struct_assembly_gen.oper_expression` returning the SET of unique
    operator tuples (deduplicating overlapping ranges like `1-2,2-3` -> `{"1","2","3"}` and
    computing Cartesian products like `(1-2)(3,4)` -> 4 unique operator tuples!).
    Returns `None` if unparseable (fail-closed!).
    """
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
    """Compute exact Protenix BA1 token count; rejects boolean CCD counts & unresolved monomers."""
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
    """
    Strictly evaluate ONE structural entry against the `Pre-Lock v1.0 §5.1` common eligibility frame.
    Separates `PROTOCOL_EXCLUSION` from `RETRIEVAL_OR_PARSE_FAILURE`!
    """
    d_snap = validate_snapshot_date_strict(snapshot_date_iso, authorized_capture_date_iso=authorized_capture_date_iso)
    d_start = date.fromisoformat(WINDOW_START_DATE)
    eid = str(raw_entry["entry_id"]).upper()
    exclusions: List[str] = []
    retrieval_parse_errors: List[str] = list(raw_entry.get("parse_errors") or [])

    rel_date = str(raw_entry.get("release_date") or "").strip()[:10]
    if not ISO_DATE_RE.fullmatch(rel_date):
        retrieval_parse_errors.append(f"PARSE_INVALID_RELEASE_DATE:{rel_date!r}")
    else:
        try:
            d_rel = date.fromisoformat(rel_date)
            if d_rel < d_start or d_rel > d_snap:
                exclusions.append(f"EXCLUDED_OUTSIDE_RELEASE_WINDOW:{rel_date}")
        except ValueError:
            retrieval_parse_errors.append(f"PARSE_INVALID_RELEASE_DATE:{rel_date!r}")

    method, m_err = normalize_experimental_method(raw_entry.get("exptl_methods") or [])
    if m_err is not None:
        exclusions.append(m_err)

    entities = list(raw_entry.get("ba1_polymer_entities") or [])
    n_prot_L = 0
    n_rna = 0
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

    ba1_tokens: Optional[int] = None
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
        "release_date": rel_date,
        "exact_ba1_tokens": ba1_tokens,
        "n_prot_L_entities": n_prot_L,
        "n_rna_entities": n_rna,
    }


# ============================================================================
# Exact `#7B Pre-Lock v2.0` Protein De-Exposure (`R1–R4`) & Separate RNA Audit
# ============================================================================

def validate_historical_80_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """
    Freeze & validate `historical_80_canonical` (`Codex #1 §389.5`):
      - Strict schema, exactly `80` unique canonical uppercase PDB IDs, ZERO duplicates,
        explicit entity-mapping coverage for every H80 entry, and explicit separation of
        `9U47` (disclosed as prior metadata encounter, NEVER mixed into H80 -> stays 80!).
    """
    if not isinstance(manifest, dict) or manifest.get("schema") != HISTORICAL_80_MANIFEST_SCHEMA:
        raise Gate0AInputError(f"ERR_BAD_HISTORICAL80_SCHEMA:{manifest.get('schema') if isinstance(manifest, dict) else None}")
    raw_ids = manifest.get("historical_80_pdb_ids")
    if not isinstance(raw_ids, list):
        raise Gate0AInputError("ERR_HISTORICAL80_IDS_NOT_LIST")
    norm_ids = [str(x).strip().upper() for x in raw_ids]
    if len(norm_ids) != len(set(norm_ids)):
        raise Gate0AInputError("ERR_HISTORICAL80_DUPLICATE_IDS")
    if len(norm_ids) != 80 and not bool(manifest.get("allow_synthetic_non80_for_offline_ut", False)):
        raise Gate0AInputError(f"ERR_HISTORICAL80_COUNT_NOT_80:{len(norm_ids)}")
    if "9U47" in set(norm_ids):
        raise Gate0AInputError("ERR_9U47_MUST_NOT_BE_MIXED_INTO_H80")
    ent_map = manifest.get("entry_to_protein_entities")
    if not isinstance(ent_map, dict):
        raise Gate0AInputError("ERR_HISTORICAL80_ENTITY_MAP_MISSING")
    missing_map = [pid for pid in norm_ids if pid not in {str(k).upper() for k in ent_map.keys()}]
    if missing_map:
        raise Gate0AInputError(f"ERR_HISTORICAL80_MISSING_ENTITY_MAPPING:{missing_map[:5]}")
    return {
        "n_historical_entries": len(norm_ids),
        "historical_ids": sorted(norm_ids),
        "prior_metadata_encounters_separate": list(PRIOR_METADATA_ENCOUNTERS),
        "manifest_sha256": sha256_canonical(manifest),
    }


def compute_exact_card7b_r1_to_r4_exposure(
    *,
    target_entry_ids: Sequence[str],
    entry_prot_entities: Dict[str, Sequence[str]],
    historical_entry_ids: Sequence[str],
    s_entity_edges: Sequence[Tuple[str, str]],
    p_entity_edges: Sequence[Tuple[str, str]],
    protein_graph_complete: bool = True,
) -> Dict[str, Any]:
    """
    EXACT `#7B Pre-Lock v2.0` (`§2.2–2.3`) operational protein de-exposure rules `R1–R4` on the
    identical unified entity-level `S` (sequence/identity equivalence) and `P` (direct Pfam) graph
    (`Codex #2 §227 #3`, `Codex #1 §389.4.5`):
      - `S(X)` = union of all `S`-connected components intersecting entity set `X`;
      - `P(X)` = entities directly connected by a `P`-edge to at least one entity in `X` (1-hop, NOT iterated);
      - **`R1`**: `S(H) ∪ P(H)` (entries touching `H` or having `>= 1` entity in `S(H) ∪ P(H)`);
      - **`R2`** *(locked primary)*: **`S(H) ∪ S(P(S(H)))`** (entries touching `H` or having `>= 1` entity in `S(H) ∪ S(P(S(H)))`);
      - **`R3`**: Full entity-level `S ∪ P` connected components touching `H` (`R1 ⊆ R2 ⊆ R3` ALWAYS holds!);
      - **`R4`**: Same-snapshot whole-PDB projection sensitivity on identical `S ∪ P` edges (`R3 ⊆ R4` ALWAYS holds!).
    Tri-state per entry (`EXPOSED` / `UNEXPOSED` / `EXPOSURE_UNKNOWN`): missing `H`, missing entity
    mapping for a target entry, or `protein_graph_complete == False` -> **`EXPOSURE_UNKNOWN`** (NEVER
    silently defaulted to `UNEXPOSED`!). RNA homology is strictly OUTSIDE `R1–R4`!
    """
    h_set = {str(x).strip().upper() for x in historical_entry_ids if str(x).strip()}
    ent_to_prots: Dict[str, Set[str]] = {str(k).strip().upper(): {str(p).strip() for p in v if str(p).strip()} for k, v in entry_prot_entities.items()}
    t_ids = sorted({str(x).strip().upper() for x in target_entry_ids})

    if not protein_graph_complete or len(h_set) == 0:
        per_e = {eid: {f"{r}_status": "EXPOSURE_UNKNOWN" for r in ALLOWED_GRAPH_RULES} for eid in t_ids}
        return {
            "protein_graph_complete": False,
            "per_entry_exposure": per_e,
            "counts_by_rule": {r: {"EXPOSED": 0, "UNEXPOSED": 0, "EXPOSURE_UNKNOWN": len(t_ids)} for r in ALLOWED_GRAPH_RULES},
            "graph_definition_note": "Protein de-exposure graph incomplete or H empty; all entries recorded EXPOSURE_UNKNOWN (never defaulted to UNEXPOSED).",
        }

    adj_s: Dict[str, Set[str]] = defaultdict(set)
    adj_p: Dict[str, Set[str]] = defaultdict(set)
    adj_sp: Dict[str, Set[str]] = defaultdict(set)
    for a, b in s_entity_edges:
        sa, sb = str(a).strip(), str(b).strip()
        if sa and sb and sa != sb:
            adj_s[sa].add(sb); adj_s[sb].add(sa)
            adj_sp[sa].add(sb); adj_sp[sb].add(sa)
    for a, b in p_entity_edges:
        sa, sb = str(a).strip(), str(b).strip()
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
        h_prots |= ent_to_prots.get(he, set())

    # Exact #7B definitions:
    s_of_h = _closure(h_prots, adj_s)
    p_of_h = _one_hop_p(h_prots)
    r1_prots = s_of_h | p_of_h                                 # R1: S(H) U P(H)
    r2_prots = s_of_h | _closure(_one_hop_p(s_of_h), adj_s)    # R2: S(H) U S(P(S(H)))
    r3_prots = _closure(h_prots, adj_sp)                       # R3: Entity S U P full CC

    # R4: Whole-PDB projection on identical S U P edge set (jumping across co-complex protein chains!)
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
                # Traverse full S U P component of p and jump to all entries owning any protein in that component
                comp_p = _closure({p}, adj_sp)
                visited_prots_r4 |= comp_p
                for cp in comp_p:
                    for nb_e in prot_to_entries.get(cp, ()):
                        if nb_e not in r4_entries:
                            r4_entries.add(nb_e)
                            dq_e.append(nb_e)

    per_entry: Dict[str, Dict[str, str]] = {}
    counts: Dict[str, Dict[str, int]] = {r: {"EXPOSED": 0, "UNEXPOSED": 0, "EXPOSURE_UNKNOWN": 0} for r in ALLOWED_GRAPH_RULES}

    for eid in t_ids:
        if eid not in ent_to_prots:
            per_entry[eid] = {f"{r}_status": "EXPOSURE_UNKNOWN" for r in ALLOWED_GRAPH_RULES}
            for r in ALLOWED_GRAPH_RULES:
                counts[r]["EXPOSURE_UNKNOWN"] += 1
            continue
        ps = ent_to_prots[eid]
        e_r1 = (eid in h_set) or bool(ps & r1_prots)
        e_r2 = (eid in h_set) or bool(ps & r2_prots)
        e_r3 = (eid in h_set) or bool(ps & r3_prots)
        e_r4 = (eid in r4_entries)
        # Invariant assert: R1 <= R2 <= R3 <= R4!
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

    return {
        "protein_graph_complete": True,
        "per_entry_exposure": per_entry,
        "counts_by_rule": counts,
        "monotonic_hierarchy_verified": True,
        "graph_definition_note": "Exact #7B Pre-Lock v2.0 protein-only rules (R1=S(H)∪P(H), R2=S(H)∪S(P(S(H))), R3=entity S∪P CC, R4=whole-PDB projection on identical S∪P edges; R1⊆R2⊆R3⊆R4). RNA Rfam homology audited separately.",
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
    Emit COMPLETE feature-group member sets (`confirmed_feature_groups`) so filtering by stratum,
    question (`E1`/`E2`), or active scenario NEVER splits a shared protein S-CC, Pfam `P`, `Rfam 14.9`,
    or same-complex family AND NEVER creates false transitive closure across distinct features!
    """
    in_set = {str(x).strip().upper() for x in in_frame_entry_ids}
    adj_s: Dict[str, Set[str]] = defaultdict(set)
    for a, b in s_entity_edges:
        sa, sb = str(a).strip(), str(b).strip()
        if sa and sb and sa != sb:
            adj_s[sa].add(sb); adj_s[sb].add(sa)

    all_prots: Set[str] = set()
    for eid in in_set:
        for p in entry_prot_entities.get(eid, ()):
            all_prots.add(str(p).strip())

    # 1. Protein S-connected-component feature groups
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
        for p in entry_prot_entities.get(eid, ()):
            scc_to_entries[prot_to_scc[str(p).strip()]].add(eid)

    feature_groups: List[Dict[str, Any]] = []
    for cid, mems in sorted(scc_to_entries.items()):
        if len(mems) >= 2:
            feature_groups.append({"group_id": f"PROT_SCC_{cid}", "feature_kind": "protein_S_component", "members": sorted(mems)})

    # 2. Direct Pfam P-edge pairwise links (direct P-edges between entries' protein entities)
    prot_to_in_entries: Dict[str, Set[str]] = defaultdict(set)
    for eid in in_set:
        for p in entry_prot_entities.get(eid, ()):
            prot_to_in_entries[str(p).strip()].add(eid)
    conf_pairs: Set[Tuple[str, str]] = set()
    for a, b in p_entity_edges:
        sa, sb = str(a).strip(), str(b).strip()
        for ea in prot_to_in_entries.get(sa, ()):
            for eb in prot_to_in_entries.get(sb, ()):
                if ea != eb:
                    conf_pairs.add((min(ea, eb), max(ea, eb)))

    # 3. Rfam 14.9 RNA feature groups (complete member sets!)
    rfam_to_entries: Dict[str, Set[str]] = defaultdict(set)
    for eid in sorted(in_set):
        for rf in (entry_rfam_families or {}).get(eid, ()):
            srf = str(rf).strip().upper()
            if srf:
                rfam_to_entries[srf].add(eid)
    for rf, mems in sorted(rfam_to_entries.items()):
        if len(mems) >= 2:
            feature_groups.append({"group_id": f"RFAM_{rf}", "feature_kind": "rfam_14_9_family", "members": sorted(mems)})

    # 4. Explicit same-complex / multi-conformer feature groups
    for idx_g, g in enumerate(same_complex_groups or ()):
        mems = sorted({str(m).strip().upper() for m in (g.get("members") or []) if str(m).strip().upper() in in_set})
        if len(mems) >= 2:
            feature_groups.append({"group_id": str(g.get("group_id") or f"COMPLEX_{idx_g}"), "feature_kind": str(g.get("feature_kind") or "same_complex"), "members": mems})

    # 5. Extra pairwise confirmed & unresolved edges
    for u_r, v_r in (extra_confirmed_pairwise_edges or ()):
        u, v = str(u_r).strip().upper(), str(v_r).strip().upper()
        if u != v and u in in_set and v in in_set:
            conf_pairs.add((min(u, v), max(u, v)))

    # Collect all confirmed pairs from feature_groups to avoid duplicating in unresolved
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
# Conservative Automated Auxiliary Metadata Extraction (`§389.4.4`, `#2 #2`)
# ============================================================================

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
    """
    Strictly conservative automated candidate extraction:
      - NEVER produces `verified` (always `adjudication_mode == "automated_metadata_only"`).
      - NMR + BMRB cross-ref stays `E3_unverified` (`forward_circular = None`,
        `same_deposition_bmrb_link = (method == "NMR")`) pending explicit usage adjudication!
      - SASBDB summary `q_min/q_max` NEVER sets `auditable_continuous_q_block = True` (leaves `None`,
        records `has_q_range_summary_metadata` separately!); same-citation overlap stays `E3_unverified`
        with `same_deposition_citation_overlap = True`.
      - Every record carries a stable deterministic `stable_record_key`, `source_db`, and `source_timestamp`.
    """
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
            "forward_circular": None,  # Cross-ref alone NEVER proves used-in-solve (`Codex #1 §389.4.4`, `#2 #2`)!
            "reverse_circular": None,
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
            "auditable_continuous_q_block": None,  # Summary q_min/q_max metadata NEVER proves continuous q-block!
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
# End-to-End Deterministic Gate 0A Census Core (`v2`)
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
    protein_graph_complete: bool = True,
    entry_rfam_families: Optional[Dict[str, Sequence[str]]] = None,
    rna_rfam_status_by_entry: Optional[Dict[str, str]] = None,
    unscreened_short_rna_entries: Optional[Sequence[str]] = None,
    same_complex_groups: Optional[Sequence[Dict[str, Any]]] = None,
    extra_confirmed_pairwise_edges: Optional[Sequence[Tuple[str, str]]] = None,
    extra_unresolved_pairwise_edges: Optional[Sequence[Tuple[str, str]]] = None,
    scenario_constraints: Optional[Sequence[Dict[str, Any]]] = None,
    allowed_control_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    forbidden_control_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    conditional_independence_justified_e1: bool = False,
    conditional_independence_justified_e2: bool = False,
    nonstd_ccd_heavy_atom_counts: Optional[Dict[str, int]] = None,
    adjudication_manifest: Optional[Dict[str, Any]] = None,
    authorized_capture_date_iso: Optional[str] = None,
    max_worklist_items: int = DEFAULT_MAX_WORKLIST_ITEMS,
) -> Dict[str, Any]:
    """
    Pure deterministic Gate 0A census core shared identically between `--mode offline_ut`
    and future authorized `--mode live_metadata_only`!
    """
    validate_snapshot_date_strict(snapshot_date_iso, authorized_capture_date_iso=authorized_capture_date_iso)

    # Validate required completeness ledger structure (NEVER defaults to complete!)
    if not isinstance(retrieval_completeness, dict):
        raise Gate0AInputError("ERR_RETRIEVAL_COMPLETENESS_REQUIRED")
    frame_complete = retrieval_completeness.get("frame_complete")
    if not isinstance(frame_complete, bool):
        raise Gate0AInputError("ERR_FRAME_COMPLETE_MUST_BE_BOOL")
    queried_sources = retrieval_completeness.get("queried_sources")
    if not isinstance(queried_sources, dict):
        raise Gate0AInputError("ERR_QUERIED_SOURCES_MUST_BE_DICT")
    per_entry_aux_comp: Dict[str, Dict[str, Any]] = dict(retrieval_completeness.get("per_entry_modality_complete") or {})
    global_loc_complete = bool(retrieval_completeness.get("global_loc_sources_complete", False))
    global_scat_complete = bool(retrieval_completeness.get("global_scat_sources_complete", False))

    # Parse & index audited adjudication manifest (track orphan/out-of-frame records explicitly!)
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

    # 1. Evaluate common eligibility frame for every entry
    elig_by_id: Dict[str, Dict[str, Any]] = {}
    for raw in sorted(raw_entries, key=lambda x: str(x["entry_id"]).upper()):
        elig = evaluate_entry_eligibility_frame(
            raw,
            snapshot_date_iso=snapshot_date_iso,
            ncbi_parents=ncbi_parents,
            nonstd_ccd_heavy_atom_counts=nonstd_ccd_heavy_atom_counts,
            authorized_capture_date_iso=authorized_capture_date_iso,
        )
        elig_by_id[elig["entry_id"]] = elig

    in_frame_raw_ids = sorted(eid for eid, el in elig_by_id.items() if el["in_frame"])
    in_frame_raw_set = set(in_frame_raw_ids)

    # Track orphan or out-of-frame adjudication records (NEVER silently dropped!)
    orphan_or_out_of_frame_adjudications = [
        {"entry_id": str(r["entry_id"]).upper(), "modality": r["modality"], "stable_record_key": r.get("stable_record_key") or r.get("record_id"),
         "reason": ("ENTRY_NOT_IN_RAW_INPUT" if str(r["entry_id"]).upper() not in elig_by_id else "ENTRY_OUT_OF_FRAME")}
        for r in all_adj_records
        if str(r["entry_id"]).upper() not in in_frame_raw_set
    ]

    # 2. Exact `#7B` protein de-exposure `R1–R4` (strictly protein-only; RNA audited separately!)
    exposure_audit = compute_exact_card7b_r1_to_r4_exposure(
        target_entry_ids=in_frame_raw_ids,
        entry_prot_entities=entry_prot_entities,
        historical_entry_ids=historical_entry_ids,
        s_entity_edges=s_entity_edges,
        p_entity_edges=p_entity_edges,
        protein_graph_complete=protein_graph_complete,
    )
    per_entry_exp = exposure_audit["per_entry_exposure"]

    # 3. Separate RNA Rfam 14.9 homology audit
    h_set_upper = {str(x).upper() for x in historical_entry_ids}
    h_rfams: Set[str] = set()
    for he in h_set_upper:
        for rf in (entry_rfam_families or {}).get(he, ()):
            h_rfams.add(str(rf).strip().upper())
    short_rna_set = {str(x).strip().upper() for x in (unscreened_short_rna_entries or ())}
    rna_audit_by_entry: Dict[str, Dict[str, Any]] = {}
    for eid in in_frame_raw_ids:
        rfams = sorted({str(rf).strip().upper() for rf in (entry_rfam_families or {}).get(eid, ()) if str(rf).strip()})
        explicit_st = (rna_rfam_status_by_entry or {}).get(eid)
        if explicit_st is None:
            if eid in short_rna_set:
                explicit_st = "RFAM_UNSCREENED_TOO_SHORT_LT_10NT"
            elif entry_rfam_families is None:
                explicit_st = "RFAM_NOT_RUN_OR_FAILED"
            elif rfams:
                explicit_st = "RFAM_HIT"
            else:
                explicit_st = "RFAM_NO_HIT"
        rna_audit_by_entry[eid] = {
            "rfam_status": explicit_st,
            "rfam_families": rfams,
            "shares_rfam_with_historical_80": sorted(set(rfams) & h_rfams),
            "has_unscreened_short_rna": (eid in short_rna_set or explicit_st == "RFAM_UNSCREENED_TOO_SHORT_LT_10NT"),
        }

    # 4. Prepare entries for 4x4 Cartesian registry with explicit per-entry completeness & tri-state control!
    prepared_entries: List[Dict[str, Any]] = []
    any_in_frame_loc_incomplete = (not global_loc_complete)
    any_in_frame_scat_incomplete = (not global_scat_complete)

    for raw in sorted(raw_entries, key=lambda x: str(x["entry_id"]).upper()):
        eid = str(raw["entry_id"]).upper()
        elig = elig_by_id[eid]
        if elig["in_frame"]:
            pe_c = per_entry_aux_comp.get(eid) or {}
            loc_c = global_loc_complete and bool(pe_c.get("localization_complete", True))
            scat_c = global_scat_complete and bool(pe_c.get("scattering_complete", True))
            loc_inc_srcs = list(pe_c.get("localization_incomplete_sources") or ([] if global_loc_complete else ["GLOBAL_LOC_SOURCE_INCOMPLETE"]))
            scat_inc_srcs = list(pe_c.get("scattering_incomplete_sources") or ([] if global_scat_complete else ["GLOBAL_SCAT_SOURCE_INCOMPLETE"]))
            if not loc_c:
                any_in_frame_loc_incomplete = True
            if not scat_c:
                any_in_frame_scat_incomplete = True

            auto_loc, auto_scat = extract_automated_auxiliary_records_for_entry(
                entry_id=eid,
                method=elig["method"],
                retrieval_utc=retrieval_utc,
                primary_doi=raw.get("primary_doi"),
                primary_pmid=raw.get("primary_pmid"),
                rcsb_related_dbs=raw.get("rcsb_related_dbs") or [],
                sasbdb_matches=raw.get("sasbdb_matches") or [],
                bmrb_ids=raw.get("bmrb_ids") or [],
                epmc_abstracts=raw.get("epmc_abstracts") or [],
            )
            loc_recs = list(auto_loc) + list(adj_by_entry[eid]["localization"])
            scat_recs = list(auto_scat) + list(adj_by_entry[eid]["scattering"])
        else:
            loc_c = scat_c = True
            loc_inc_srcs = scat_inc_srcs = []
            loc_recs, scat_recs = [], []

        prepared_entries.append({
            **elig,
            "loc_retrieval_complete": loc_c,
            "scat_retrieval_complete": scat_c,
            "loc_incomplete_sources": loc_inc_srcs,
            "scat_incomplete_sources": scat_inc_srcs,
            "graph_exposure_by_rule": per_entry_exp.get(eid, {f"{r}_status": "EXPOSURE_UNKNOWN" for r in ALLOWED_GRAPH_RULES}),
            "rna_rfam_audit": rna_audit_by_entry.get(eid),
            # STRICTLY NO DEFAULTS FOR CONTROL! Missing -> None / "UNKNOWN"!
            "control_cluster_id": raw.get("control_cluster_id"),
            "loc_control_state": raw.get("loc_control_state"),
            "scat_control_state": raw.get("scat_control_state"),
            "representative_sort_key": raw.get("representative_sort_key") or eid,
            "localization_records": loc_recs,
            "scattering_records": scat_recs,
        })

    registry = build_cartesian_registry(prepared_entries)
    in_frame_recs = registry["in_frame_records"]
    in_frame_ids = [r["entry_id"] for r in in_frame_recs]

    # 5. Build complete feature-group member sets + pairwise conflict edges ONCE on full in-frame cohort
    feat_groups, conf_pairs, unres_pairs = build_conflict_feature_groups_and_edges(
        in_frame_entry_ids=in_frame_ids,
        entry_prot_entities=entry_prot_entities,
        s_entity_edges=s_entity_edges,
        p_entity_edges=p_entity_edges,
        entry_rfam_families=entry_rfam_families,
        same_complex_groups=same_complex_groups,
        extra_confirmed_pairwise_edges=extra_confirmed_pairwise_edges,
        extra_unresolved_pairwise_edges=extra_unresolved_pairwise_edges,
    )
    sc_constraints = list(scenario_constraints or ())

    aux_e1_complete = not any_in_frame_loc_incomplete
    aux_e2_complete = (not any_in_frame_loc_incomplete) and (not any_in_frame_scat_incomplete)

    # 6. Overall denominators & deterministic routing
    overall_e1_denoms = solve_four_denominators_for_question(
        in_frame_recs, question="E1", confirmed_feature_groups=feat_groups,
        confirmed_pairwise_edges=conf_pairs, unresolved_pairwise_edges=unres_pairs,
        scenario_constraints=sc_constraints, allowed_control_pairs=allowed_control_pairs,
        forbidden_control_pairs=forbidden_control_pairs,
    )
    overall_e2_denoms = solve_four_denominators_for_question(
        in_frame_recs, question="E2", confirmed_feature_groups=feat_groups,
        confirmed_pairwise_edges=conf_pairs, unresolved_pairwise_edges=unres_pairs,
        scenario_constraints=sc_constraints, allowed_control_pairs=allowed_control_pairs,
        forbidden_control_pairs=forbidden_control_pairs,
    )
    overall_e1_route = route_gate0a_question(
        overall_e1_denoms, frame_retrieval_complete=frame_complete,
        auxiliary_retrieval_complete=aux_e1_complete,
        conditional_independence_justified=conditional_independence_justified_e1,
    )
    overall_e2_route = route_gate0a_question(
        overall_e2_denoms, frame_retrieval_complete=frame_complete,
        auxiliary_retrieval_complete=aux_e2_complete,
        conditional_independence_justified=conditional_independence_justified_e2,
    )

    # 7. Method stratification (preserving complete feature groups, bounds kinds, controllability, & routing!)
    by_method: Dict[str, Any] = {}
    for meth in ALLOWED_METHODS:
        sub_recs = [r for r in in_frame_recs if r["method"] == meth]
        sub_e1 = solve_four_denominators_for_question(
            sub_recs, question="E1", confirmed_feature_groups=feat_groups,
            confirmed_pairwise_edges=conf_pairs, unresolved_pairwise_edges=unres_pairs,
            scenario_constraints=sc_constraints, allowed_control_pairs=allowed_control_pairs,
            forbidden_control_pairs=forbidden_control_pairs,
        )
        sub_e2 = solve_four_denominators_for_question(
            sub_recs, question="E2", confirmed_feature_groups=feat_groups,
            confirmed_pairwise_edges=conf_pairs, unresolved_pairwise_edges=unres_pairs,
            scenario_constraints=sc_constraints, allowed_control_pairs=allowed_control_pairs,
            forbidden_control_pairs=forbidden_control_pairs,
        )
        by_method[meth] = {
            "n_in_frame_entries": len(sub_recs),
            "decision_authority": "STRATIFIED_DESCRIPTIVE_ONLY_NEVER_SUMMED_ACROSS_METHODS",
            "E1_denominators": sub_e1,
            "E2_denominators": sub_e2,
            "E1_routing": route_gate0a_question(
                sub_e1, frame_retrieval_complete=frame_complete,
                auxiliary_retrieval_complete=aux_e1_complete,
                conditional_independence_justified=conditional_independence_justified_e1,
            ),
            "E2_routing": route_gate0a_question(
                sub_e2, frame_retrieval_complete=frame_complete,
                auxiliary_retrieval_complete=aux_e2_complete,
                conditional_independence_justified=conditional_independence_justified_e2,
            ),
        }

    # 8. Protein de-exposure stratification R1..R4 (tri-state EXPOSED / UNEXPOSED / EXPOSURE_UNKNOWN!)
    by_deexposure_rule: Dict[str, Any] = {}
    for rule in ALLOWED_GRAPH_RULES:
        st_key = f"{rule}_status"
        unexp_recs = [r for r in in_frame_recs if r["graph_exposure_by_rule"].get(st_key) == "UNEXPOSED"]
        exp_recs = [r for r in in_frame_recs if r["graph_exposure_by_rule"].get(st_key) == "EXPOSED"]
        unk_recs = [r for r in in_frame_recs if r["graph_exposure_by_rule"].get(st_key) not in ("UNEXPOSED", "EXPOSED")]
        # Unexposed-only verified denominators vs. conservative unexposed+unknown upper bound!
        rule_graph_complete = protein_graph_complete and (len(unk_recs) == 0)
        sub_e1 = solve_four_denominators_for_question(
            unexp_recs, question="E1", confirmed_feature_groups=feat_groups,
            confirmed_pairwise_edges=conf_pairs, unresolved_pairwise_edges=unres_pairs,
            scenario_constraints=sc_constraints, allowed_control_pairs=allowed_control_pairs,
            forbidden_control_pairs=forbidden_control_pairs,
        )
        sub_e2 = solve_four_denominators_for_question(
            unexp_recs, question="E2", confirmed_feature_groups=feat_groups,
            confirmed_pairwise_edges=conf_pairs, unresolved_pairwise_edges=unres_pairs,
            scenario_constraints=sc_constraints, allowed_control_pairs=allowed_control_pairs,
            forbidden_control_pairs=forbidden_control_pairs,
        )
        by_deexposure_rule[rule] = {
            "decision_authority": ("PRIMARY_DEEXPOSURE_RULE" if rule == "R2" else "SENSITIVITY_COMPARATOR_NEVER_SUMMED"),
            "n_in_frame_unexposed_entries": len(unexp_recs),
            "n_in_frame_exposed_entries": len(exp_recs),
            "n_in_frame_exposure_unknown_entries": len(unk_recs),
            "exposure_unknown_entry_ids": [r["entry_id"] for r in unk_recs],
            "unexposed_E1_denominators": sub_e1,
            "unexposed_E2_denominators": sub_e2,
            "unexposed_E1_routing": route_gate0a_question(
                sub_e1, frame_retrieval_complete=(frame_complete and rule_graph_complete),
                auxiliary_retrieval_complete=aux_e1_complete,
                conditional_independence_justified=conditional_independence_justified_e1,
            ),
            "unexposed_E2_routing": route_gate0a_question(
                sub_e2, frame_retrieval_complete=(frame_complete and rule_graph_complete),
                auxiliary_retrieval_complete=aux_e2_complete,
                conditional_independence_justified=conditional_independence_justified_e2,
            ),
        }

    # 9. COMPLETE bounded adjudication worklist (`Codex #1 §389.4.5`, `Codex #2 #2`)
    worklist_items: List[Dict[str, Any]] = []
    # (a) ALL unresolved evidence records (even when another record on the same entry already won `verified`!)
    for r in in_frame_recs:
        eid = r["entry_id"]
        for mod_key, mod_lbl, q_aff in (("localization_adjudication", "localization", ["E1", "E2"]), ("scattering_adjudication", "scattering", ["E2"])):
            for u_item in r[mod_key]["unresolved_evidence_items"]:
                worklist_items.append({
                    "item_kind": "UNRESOLVED_EVIDENCE_RECORD",
                    "entry_id": eid, "method": r["method"], "modality": mod_lbl,
                    "stable_record_key": u_item["stable_record_key"],
                    "quarantined_conflict": bool(u_item.get("quarantined_conflict", False)),
                    "reason": u_item["reason"],
                    "affected_questions": q_aff,
                    "entry_winning_status": r["localization_status"] if mod_lbl == "localization" else r["scattering_status"],
                })
        if r["localization_status"] == "E1_verified" and r["scattering_status"] == "E2_scat_verified" and not r["e2_cross_modality_compatible_verified"]:
            worklist_items.append({
                "item_kind": "UNVERIFIED_E2_CROSS_MODALITY_COMPATIBILITY",
                "entry_id": eid, "method": r["method"], "modality": "E2_joint",
                "affected_questions": ["E2"], "reason": "E2_CROSS_MODALITY_SAME_OBJECT_STATE_UNVERIFIED",
            })
        # (b) UNKNOWN controllability or UNKNOWN cluster ID on any verified/unresolved entry!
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
        # (c) Unscreened short RNAs or failed Rfam scans
        ra = r.get("rna_rfam_audit") or {}
        if ra.get("has_unscreened_short_rna") or ra.get("rfam_status") == "RFAM_NOT_RUN_OR_FAILED":
            worklist_items.append({
                "item_kind": "UNSCREENED_RNA_HOMOLOGY",
                "entry_id": eid, "method": r["method"], "rfam_status": ra.get("rfam_status"),
                "affected_questions": ["E1", "E2"], "reason": "RNA_CONFLICT_UNSCREENED_SHORT_OR_FAILED",
            })
    # (d) ALL unresolved conflict edges & scenario constraints (even when 0 unresolved nodes!)
    for u, v in unres_pairs:
        worklist_items.append({
            "item_kind": "UNRESOLVED_CONFLICT_EDGE",
            "edge": [u, v], "affected_questions": ["E1", "E2"],
            "reason": "UNRESOLVED_CONFLICT_OR_SOURCE_EDGE",
        })
    for idx_c, sc in enumerate(sc_constraints):
        worklist_items.append({
            "item_kind": "SCENARIO_COUPLING_CONSTRAINT",
            "constraint_index": idx_c, "constraint_kind": sc.get("kind"),
            "affected_questions": ["E1", "E2"],
        })

    worklist_truncated = len(worklist_items) > max_worklist_items
    worklist_emitted = worklist_items[:max_worklist_items]

    return {
        "schema": "phase7_card8_gate0a_census_v2",
        "window_start_date": WINDOW_START_DATE,
        "snapshot_date_iso": snapshot_date_iso,
        "authorized_capture_date_iso": authorized_capture_date_iso,
        "retrieval_utc": retrieval_utc,
        "prior_metadata_encounters_separate": list(PRIOR_METADATA_ENCOUNTERS),
        "retrieval_completeness_ledger": {
            "frame_complete": frame_complete,
            "global_loc_sources_complete": global_loc_complete,
            "global_scat_sources_complete": global_scat_complete,
            "all_in_frame_e1_aux_complete": aux_e1_complete,
            "all_in_frame_e2_aux_complete": aux_e2_complete,
            "protein_graph_complete": protein_graph_complete,
            "queried_sources": queried_sources,
        },
        "scope_statement": "Counts and bounds apply strictly to the queried window and verified-complete databases as observed at retrieval UTC; missing/unretrieved records NEVER count as zero; Track 2B permanently excluded.",
        "exposure_audit_protein_only_R1_to_R4": exposure_audit,
        "separate_rna_rfam_audit": {
            "n_in_frame_entries": len(in_frame_raw_ids),
            "n_rfam_hit": sum(1 for v in rna_audit_by_entry.values() if v["rfam_status"] == "RFAM_HIT"),
            "n_rfam_no_hit": sum(1 for v in rna_audit_by_entry.values() if v["rfam_status"] == "RFAM_NO_HIT"),
            "n_unscreened_short_rna_lt_10nt": sum(1 for v in rna_audit_by_entry.values() if v["rfam_status"] == "RFAM_UNSCREENED_TOO_SHORT_LT_10NT"),
            "n_rfam_not_run_or_failed": sum(1 for v in rna_audit_by_entry.values() if v["rfam_status"] == "RFAM_NOT_RUN_OR_FAILED"),
            "per_entry": rna_audit_by_entry,
        },
        "orphan_or_out_of_frame_adjudications": orphan_or_out_of_frame_adjudications,
        "conflict_graph_summary": {
            "n_in_frame_entries": len(in_frame_ids),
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
            "E1_denominators": overall_e1_denoms,
            "E2_denominators": overall_e2_denoms,
            "E1_routing": overall_e1_route,
            "E2_routing": overall_e2_route,
        },
        "stratified_by_method": by_method,
        "stratified_by_deexposure_rule_R1_to_R4": by_deexposure_rule,
        "bounded_unresolved_adjudication_worklist": {
            "total_items": len(worklist_items),
            "max_worklist_items_cap": max_worklist_items,
            "truncated": worklist_truncated,
            "termination_criterion": "Exhaustive adjudication of all emitted unresolved evidence records, edges, constraints, unknown controls, and unscreened RNAs.",
            "items": worklist_emitted,
        },
    }


# ============================================================================
# Hardened Mockable REST / GraphQL Fetchers (`§389.4.2–3`)
# ============================================================================

RCSB_ENTRY_METADATA_GQL: str = """
query($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_accession_info { initial_release_date }
    exptl { method }
    rcsb_primary_citation { pdbx_database_id_DOI pdbx_database_id_PubMed title }
    pdbx_database_related { db_name db_id content_type }
    assemblies {
      rcsb_assembly_container_identifiers { assembly_id }
      rcsb_assembly_info { polymer_entity_instance_count }
      pdbx_struct_assembly_gen { asym_id_list oper_expression }
      polymer_entity_instances {
        rcsb_polymer_entity_instance_container_identifiers { entity_id asym_id auth_asym_id }
      }
    }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers { entity_id uniprot_ids }
      entity_poly { type pdbx_seq_one_letter_code }
      rcsb_entity_source_organism { ncbi_taxonomy_id }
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
    """
    Exhaustively paginate RCSB Search v2 using half-open `[WINDOW_START_DATE, next_day(snapshot_date_iso))`
    UTC range (strictly matching `Codex #1 §389.5`), rejecting missing `total_count` `{}` while
    accepting explicit zero `{"total_count": 0, "result_set": []}`!
    """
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
                "type": "group",
                "logical_operator": "and",
                "nodes": [
                    {
                        "type": "terminal", "service": "text",
                        "parameters": {
                            "attribute": "rcsb_accession_info.initial_release_date",
                            "operator": "range",
                            "value": {
                                "from": f"{WINDOW_START_DATE}T00:00:00Z",
                                "include_lower": True,
                                "to": f"{next_day}T00:00:00Z",
                                "include_upper": False,
                            },
                        },
                    },
                    {
                        "type": "terminal", "service": "text",
                        "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "greater_or_equal", "value": 1},
                    },
                    {
                        "type": "terminal", "service": "text",
                        "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_RNA", "operator": "greater_or_equal", "value": 1},
                    },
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

    uniq = sorted(set(ids))
    if len(uniq) != total_count:
        raise Gate0ATransportError(f"ERR_RCSB_SEARCH_COUNT_MISMATCH:unique={len(uniq)},raw={len(ids)},expected={total_count}")
    return uniq, {
        "status": ("COMPLETE_ZERO" if total_count == 0 else "COMPLETE_HITS"),
        "total_count": total_count, "pages": pages,
        "window_half_open_utc": [f"{WINDOW_START_DATE}T00:00:00Z", f"{next_day}T00:00:00Z"],
    }


def parse_rcsb_graphql_entry_to_raw(gql_entry: Dict[str, Any]) -> Dict[str, Any]:
    """
    Hardened RCSB GraphQL normalizer (`Codex #1 §389.4.3`):
      - Validates required subtrees;
      - Requires UNIQUE `assembly_id == "1"`;
      - Requires `pdbx_struct_assembly_gen` (`asym_id_list` + unique parsed `oper_expression`)
        AND verifies bidirectional polymer entity/instance coverage AND cross-checks total computed
        polymer copies against `rcsb_assembly_info.polymer_entity_instance_count` (never silently
        falling back to AU instance count when symmetry expansion is missing!);
      - Rejects missing/partial source organism slots rather than silently dropping them!
    """
    if not isinstance(gql_entry, dict) or not isinstance(gql_entry.get("rcsb_id"), str) or not gql_entry["rcsb_id"].strip():
        raise Gate0ATransportError(f"ERR_RCSB_GQL_BAD_ENTRY:{gql_entry!r}")
    for req_k in ("rcsb_accession_info", "exptl", "assemblies", "polymer_entities"):
        if gql_entry.get(req_k) is None:
            raise Gate0ATransportError(f"ERR_RCSB_GQL_MISSING_SUBTREE:{gql_entry['rcsb_id']}:{req_k}")

    eid = gql_entry["rcsb_id"].strip().upper()
    parse_errors: List[str] = []
    rel = str(((gql_entry.get("rcsb_accession_info") or {}).get("initial_release_date")) or "")[:10]
    methods = [x.get("method") for x in (gql_entry.get("exptl") or []) if isinstance(x, dict)]
    cit = gql_entry.get("rcsb_primary_citation") or {}
    rel_dbs = [
        {"db_name": str(x.get("db_name", "")), "db_id": str(x.get("db_id", "")), "content_type": str(x.get("content_type", ""))}
        for x in (gql_entry.get("pdbx_database_related") or []) if isinstance(x, dict)
    ]

    # Map polymer_entities by entity_id first
    pe_by_id: Dict[str, Dict[str, Any]] = {}
    uniprot_ids: Set[str] = set()
    for pe in (gql_entry.get("polymer_entities") or []):
        if not isinstance(pe, dict):
            parse_errors.append("PARSE_NON_DICT_POLYMER_ENTITY")
            continue
        pe_ids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        ent_id = str(pe_ids.get("entity_id") or "").strip()
        if not ent_id or ent_id in pe_by_id:
            parse_errors.append(f"PARSE_MISSING_OR_DUP_ENTITY_ID:{ent_id!r}")
            continue
        pe_by_id[ent_id] = pe
        for up in (pe_ids.get("uniprot_ids") or []):
            if isinstance(up, str) and up.strip():
                uniprot_ids.add(up.strip().upper())

    # Require UNIQUE assembly_id == "1"
    ba1_list = [
        asm for asm in (gql_entry.get("assemblies") or [])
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

        gens = asm.get("pdbx_struct_assembly_gen")
        if not isinstance(gens, list) or len(gens) == 0:
            parse_errors.append("PARSE_BA1_MISSING_ASSEMBLY_GEN")
        else:
            # Deduplicate (asym_id, operator_tuple) pairs across assembly_gen rows!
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
                    # Non-polymer asym_ids in asym_id_list are explicitly allowed and separated from polymer instances!
            # Bidirectional check: every BA1 polymer instance asym_id MUST be generated by assembly_gen!
            uncovered = sorted(set(asym_to_entity.keys()) - set(asym_ops.keys()))
            if uncovered:
                parse_errors.append(f"PARSE_BA1_POLYMER_ASYMS_NOT_IN_GEN:{uncovered}")
            for asym_id, op_set in asym_ops.items():
                ba1_copies[asym_to_entity[asym_id]] += len(op_set)

            # Cross-check against declared `rcsb_assembly_info.polymer_entity_instance_count`!
            declared_cnt = (asm.get("rcsb_assembly_info") or {}).get("polymer_entity_instance_count")
            total_computed_copies = sum(ba1_copies.values())
            if declared_cnt is not None:
                if not isinstance(declared_cnt, int) or isinstance(declared_cnt, bool) or declared_cnt != total_computed_copies:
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
        "exptl_methods": methods,
        "primary_doi": cit.get("pdbx_database_id_DOI"),
        "primary_pmid": (str(cit["pdbx_database_id_PubMed"]) if cit.get("pdbx_database_id_PubMed") is not None else None),
        "primary_title": cit.get("title"),
        "uniprot_ids": sorted(uniprot_ids),
        "rcsb_related_dbs": rel_dbs,
        "ba1_polymer_entities": ba1_entities,
        "parse_errors": sorted(set(parse_errors)),
    }


def fetch_rcsb_entries_metadata(
    transport: Callable[..., Any],
    entry_ids: Sequence[str],
    *,
    batch_size: int = 50,
) -> List[Dict[str, Any]]:
    """Strict GraphQL batch fetcher rejecting `errors`, null entries, duplicates, & mismatched IDs."""
    out: List[Dict[str, Any]] = []
    ordered = sorted({str(x).strip().upper() for x in entry_ids})
    for i in range(0, len(ordered), batch_size):
        chunk = ordered[i : i + batch_size]
        resp = transport(RCSB_GRAPHQL_URL, {"query": RCSB_ENTRY_METADATA_GQL, "variables": {"ids": chunk}})
        if not isinstance(resp, dict):
            raise Gate0ATransportError("ERR_RCSB_GQL_NON_DICT_RESPONSE")
        if resp.get("errors"):
            raise Gate0ATransportError(f"ERR_RCSB_GQL_ERRORS_PRESENT:{resp['errors']!r}")
        ents = ((resp.get("data") or {}).get("entries"))
        if not isinstance(ents, list) or len(ents) != len(chunk):
            raise Gate0ATransportError(f"ERR_RCSB_GQL_COUNT_MISMATCH:chunk={len(chunk)},got={len(ents) if isinstance(ents, list) else None}")
        seen_batch: Set[str] = set()
        for ge in ents:
            if not isinstance(ge, dict) or not isinstance(ge.get("rcsb_id"), str):
                raise Gate0ATransportError(f"ERR_RCSB_GQL_NULL_OR_BAD_ELEMENT:{ge!r}")
            rid = ge["rcsb_id"].strip().upper()
            if rid in seen_batch:
                raise Gate0ATransportError(f"ERR_RCSB_GQL_DUPLICATE_ID:{rid}")
            seen_batch.add(rid)
            out.append(parse_rcsb_graphql_entry_to_raw(ge))
        if seen_batch != set(chunk):
            raise Gate0ATransportError(f"ERR_RCSB_GQL_ID_SET_MISMATCH:expected={chunk},got={sorted(seen_batch)}")
    return out


def _require_str_list(val: Any, field: str) -> List[str]:
    """Strict list-of-str validator (prevents string `"P11111"` from being iterated as characters!)."""
    if val is None:
        return []
    if not isinstance(val, list):
        raise Gate0ATransportError(f"ERR_EXPECTED_LIST_OF_STR:{field}:got={type(val).__name__}")
    out: List[str] = []
    for item in val:
        if not isinstance(item, str):
            raise Gate0ATransportError(f"ERR_NON_STR_ELEMENT_IN_LIST:{field}:{item!r}")
        if item.strip():
            out.append(item.strip())
    return out


def index_sasbdb_summaries_metadata(
    transport: Callable[..., Any],
) -> Dict[str, Any]:
    """Strict SASBDB summary indexer rejecting malformed rows & string-as-list bugs."""
    raw = transport(SASBDB_ALL_SUMMARY_URL, None)
    if not isinstance(raw, list):
        raise Gate0ATransportError("ERR_SASBDB_SUMMARY_NOT_LIST")
    by_pdb: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_uniprot: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_doi: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_pmid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_codes: Set[str] = set()
    for idx_i, item in enumerate(raw):
        if not isinstance(item, dict) or not isinstance(item.get("code"), str) or not item["code"].strip():
            raise Gate0ATransportError(f"ERR_SASBDB_MALFORMED_ROW:idx={idx_i}")
        code = item["code"].strip().upper()
        if code in seen_codes:
            raise Gate0ATransportError(f"ERR_SASBDB_DUPLICATE_CODE:{code}")
        seen_codes.add(code)
        pdbs = sorted({x.upper() for x in _require_str_list(item.get("pdb_ids"), "pdb_ids")})
        ups = sorted({x.upper() for x in _require_str_list(item.get("uniprot_ids"), "uniprot_ids")})
        dois = sorted({x.lower() for x in _require_str_list(item.get("dois"), "dois")})
        pmids = sorted(set(_require_str_list(item.get("pmids"), "pmids")))
        rec = {
            "code": code, "experiment_type": str(item.get("experiment_type") or ""),
            "pdb_ids": pdbs, "uniprot_ids": ups, "dois": dois, "pmids": pmids,
            "has_q_range_metadata": bool(item.get("q_min") is not None and item.get("q_max") is not None),
        }
        for p in pdbs:
            by_pdb[p].append(rec)
        for u in ups:
            by_uniprot[u].append(rec)
        for d in dois:
            by_doi[d].append(rec)
        for pm in pmids:
            by_pmid[pm].append(rec)
    return {"status": "COMPLETE", "n_sasbdb_entries": len(seen_codes), "by_pdb": dict(by_pdb), "by_uniprot": dict(by_uniprot), "by_doi": dict(by_doi), "by_pmid": dict(by_pmid)}


def match_sasbdb_for_entry(entry_raw: Dict[str, Any], sas_index: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Join SASBDB on ALL locked keys (`pdb_ids`, `uniprot_ids`, `dois`, `pmids`) & record exact `match_basis`!"""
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
    doi = str(entry_raw.get("primary_doi") or "").strip().lower()
    if doi:
        _add(sas_index["by_doi"].get(doi, ()), f"doi:{doi}")
    pmid = str(entry_raw.get("primary_pmid") or "").strip()
    if pmid:
        _add(sas_index["by_pmid"].get(pmid, ()), f"pmid:{pmid}")

    return [{**hits_by_code[c], "match_basis": sorted(basis_by_code[c])} for c in sorted(hits_by_code.keys())]


def fetch_bmrb_pdb_mapping(transport: Callable[..., Any]) -> Dict[str, List[str]]:
    raw = transport(BMRB_PDB_MAP_URL, None)
    if not isinstance(raw, list):
        raise Gate0ATransportError("ERR_BMRB_MAP_NOT_LIST")
    by_pdb: Dict[str, Set[str]] = defaultdict(set)
    for idx_i, row in enumerate(raw):
        if not isinstance(row, dict) or not isinstance(row.get("pdb_id"), str) or not row["pdb_id"].strip():
            raise Gate0ATransportError(f"ERR_BMRB_MALFORMED_ROW:idx={idx_i}")
        pid = row["pdb_id"].strip().upper()
        bids = _require_str_list(row.get("bmrb_ids"), "bmrb_ids")
        for bid in bids:
            by_pdb[pid].add(bid)
    return {k: sorted(v) for k, v in sorted(by_pdb.items())}


def fetch_epmc_mentions_for_pdb(
    transport: Callable[..., Any],
    entry_id: str,
    primary_doi: Optional[str] = None,
    *,
    page_size: int = 25,
    max_pages: int = 20,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Full cursor-paginated Europe PMC metadata fetcher (`Codex #1 §389.4.2`):
      - Rejects missing `hitCount` or missing `resultList`;
      - Paginates via `cursorMark` / `nextCursorMark` until exhaustion (`nextCursorMark == cursor` or
        `len(results) == 0` or `max_pages` reached);
      - Deduplicates by stable key (`id` / `pmid` / `doi`) and verifies `hitCount` reconciliation
        (reporting `TRUNCATED_PAGE_CAP` if capped -> prevents false `absent`!).
    """
    q_parts = [f'"{entry_id.upper()}"']
    if primary_doi and str(primary_doi).strip():
        q_parts.append(f'DOI:"{str(primary_doi).strip()}"')
    q_str = urllib.parse.quote(" OR ".join(q_parts))

    cursor = "*"
    pages = 0
    hit_count: Optional[int] = None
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
        rl = resp["resultList"]
        if not isinstance(rl, dict) or not isinstance(rl.get("result"), list):
            raise Gate0ATransportError(f"ERR_EPMC_BAD_RESULT_LIST:{entry_id}")
        rows = rl["result"]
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

    if not truncated and hit_count is not None and len(by_key) < hit_count:
        raise Gate0ATransportError(f"ERR_EPMC_COUNT_SHORTFALL:{entry_id}:got={len(by_key)},hitCount={hit_count}")

    status = "TRUNCATED_PAGE_CAP" if truncated else ("COMPLETE_ZERO" if hit_count == 0 else "COMPLETE_HITS")
    return [by_key[k] for k in sorted(by_key.keys())], {
        "status": status, "complete": (not truncated), "hit_count": hit_count,
        "n_unique_records": len(by_key), "pages": pages,
    }


# ============================================================================
# Isolated Read-Only Subprocess Wrappers for Local `mmseqs` & `cmscan` (`§389.5`)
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
    """
    Isolated read-only subprocess runner for local bioinformatics tools (`mmseqs`, `cmscan`) per
    `Codex #1 §389.5`:
      - Verifies exact absolute path + SHA-256 of pinned binary BEFORE execution;
      - Runs with `shell=False`, fixed `argv`, clean allowlisted env (`CUDA_VISIBLE_DEVICES=""`,
        single-thread CPU, `HF_HUB_OFFLINE=1`, `PATH=/usr/bin:/bin`), optional `nobody` drop via
        `setpriv --reuid=65534 --regid=65534 --clear-groups` when running as root;
      - Captures complete stdout/stderr + SHA-256, exit code, output file SHA-256, and line count!
    """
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

    proc = subprocess.run(
        exec_argv,
        shell=False,
        env=clean_env,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    out_exists = expected_output_path.is_file()
    out_sha = _sha256_file(expected_output_path) if out_exists else None
    out_lines = len(expected_output_path.read_bytes().splitlines()) if out_exists else 0
    return {
        "tool_name": tool_name,
        "binary_path": str(bin_p),
        "binary_sha256": actual_sha,
        "argv": full_argv,
        "dropped_to_nobody": bool(drop_to_nobody_if_root and os.geteuid() == 0),
        "env_allowlist_keys": sorted(clean_env.keys()),
        "timeout_s": timeout_s,
        "returncode": proc.returncode,
        "stdout_bytes": len(proc.stdout),
        "stdout_sha256": hashlib.sha256(proc.stdout).hexdigest(),
        "stderr_bytes": len(proc.stderr),
        "stderr_sha256": hashlib.sha256(proc.stderr).hexdigest(),
        "stderr_text": proc.stderr.decode("utf-8", errors="replace"),
        "output_exists": out_exists,
        "output_sha256": out_sha,
        "output_lines": out_lines,
    }


def parse_mmseqs_bilateral_hits(tsv_lines: Iterable[str], *, valid_entity_ids: Set[str]) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """
    Exact `#7B Pre-Lock v2.0` MMseqs2 parser:
      - `fident >= 0.30` AND exact integer bilateral coverage `(qend-qstart+1)*2 >= qlen` AND
        `(tend-tstart+1)*2 >= tlen` on the SAME alignment row, symmetrized `(u->v) OR (v->u)`;
      - Verifies every expected entity has a self-hit (completion reconciliation!).
    """
    edges: Set[Tuple[str, str]] = set()
    self_hits: Set[str] = set()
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
        if q == t:
            if q in valid_entity_ids:
                self_hits.add(q)
            continue
        if q in valid_entity_ids and t in valid_entity_ids:
            q_cov_ok = (qend - qstart + 1) * 2 >= qlen
            t_cov_ok = (tend - tstart + 1) * 2 >= tlen
            if fident >= 0.30 and q_cov_ok and t_cov_ok:
                edges.add((min(q, t), max(q, t)))
    missing_self = sorted(valid_entity_ids - self_hits)
    return sorted(edges), {"n_rows": n_rows, "n_edges": len(edges), "missing_self_hits": missing_self, "complete": (len(missing_self) == 0)}


def parse_cmscan_rfam_tblout(tblout_lines: Iterable[str], *, max_evalue: float = 1e-5) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Parse Infernal `cmscan --tblout` (E <= 1e-5) mapping `query_name -> sorted unique Rfam accessions`."""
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
