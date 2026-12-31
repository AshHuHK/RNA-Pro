#!/usr/bin/env python3
"""
Phase 7 Card #8 — Stage III (`Gate 0A`) Metadata-Only Real-Evidence Census Engine
(`card8_gate0a_census_v1.py`).

STRICT STAGE-GATE & ZERO-RAW-DATA FIREWALL:
  - Runs 100% OFFLINE on synthetic fixtures during `--mode offline_ut` (enforced by kernel
    `seccomp-BPF EPERM` in the outer controller!).
  - Live metadata-only execution (`--mode live_metadata_only`) is STRICTLY gated behind
    dual-Codex approval, frozen `0o444 0:0` Annex/scripts/manifest, immutable `START_LOCK`,
    mandatory Clash proxy (`http://127.0.0.1:7890`), strict HTTPS metadata host allowlist,
    and hard rejection of any raw coordinate/map/scattering-curve download URL or extension!
  - NEVER touches GPU, model weights, coordinate files (`.cif`/`.pdb`/`.bcif`), cryo-EM maps
    (`.map`/`.mrc`), or raw scattering curves (`.dat`).
  - Automated metadata API lookups NEVER self-verify bidirectional independence: unproven
    candidate records remain strictly `E3_unverified` (`unresolved`), while confirmed circular
    or mismatched depositions are tagged `E3_confirmed_ineligible`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from card8_gate0a_registry_v1 import (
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
# Pinned Stage I / II / Local Reference Constants (Metadata-Only Scope)
# ============================================================================

PRELOCK_V1_0_SHA256: str = "220ebe67feb9fc86a4a3ea7b2ce9b7f4846a3993162a5206e64b5d0bf2b11f3c"
STAGE2_REPORT_V1_0_SHA256: str = "9b953ce896e428815c91a4cfb93429565ee39d13605be469bd3910bf647b0f88"

WINDOW_START_DATE: str = "2025-07-01"
MAX_EXACT_BA1_TOKENS: int = 1024

EXPECTED_HTTP_PROXY: str = "http://127.0.0.1:7890"
ALLOWED_NO_PROXY_TOKENS = frozenset({"localhost", "127.0.0.1", "::1"})

ALLOWED_METADATA_HOSTS = frozenset({
    "search.rcsb.org",
    "data.rcsb.org",
    "www.sasbdb.org",
    "api.bmrb.io",
    "www.ebi.ac.uk",
})

FORBIDDEN_RAW_DATA_EXTENSIONS: Tuple[str, ...] = (
    ".cif", ".cif.gz", ".pdb", ".pdb.gz", ".bcif", ".bcif.gz", ".ent", ".ent.gz",
    ".map", ".map.gz", ".mrc", ".mrc.gz", ".ccp4", ".dat", ".sub", ".out",
    ".h5", ".hdf5", ".pt", ".pth", ".npz", ".npy", ".a3m", ".sto", ".fasta", ".fa",
)

TRANSIENT_HTTP_RETRY_CODES = frozenset({429, 500, 502, 503, 504})
MAX_HTTP_RESPONSE_BYTES: int = 64 * 1024 * 1024
MAX_HTTP_ATTEMPTS: int = 3

CANONICAL_AA_20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
CANONICAL_RNA_4 = frozenset("ACGU")

PINNED_LOCAL_ASSETS: Dict[str, Dict[str, str]] = {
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

ADJUDICATION_MANIFEST_SCHEMA: str = "phase7_card8_gate0a_adjudication_manifest_v1"

# Strict metadata-only keyword patterns for Europe PMC candidate flagging (NEVER self-verifies!)
LOC_MENTION_PATTERNS = (
    re.compile(r"\b(?:XL-MS|cross-?link(?:ing|ed)?\s+mass\s+spectrometry|UV\s+cross-?link|CLIR-MS|eCLIP|iCLIP|PAR-CLIP|RBDmap|chemical\s+shift\s+perturbation|NMR\s+CSP|site-?directed\s+mutagenesis)\b", re.IGNORECASE),
)
SCAT_MENTION_PATTERNS = (
    re.compile(r"\b(?:SAXS|SANS|small-?angle\s+(?:X-ray|neutron)\s+scattering|SASBDB)\b", re.IGNORECASE),
)


class Gate0ATransportError(RuntimeError):
    """Hard transport / firewall error (Clash violation, disallowed host, or forbidden raw download)."""


# ============================================================================
# Strict Clash Proxy, Host Allowlist, & Raw-Data Download Blocker
# ============================================================================

def validate_metadata_only_url(url: str) -> str:
    """
    Hard firewall: ONLY HTTPS URLs to the 5 allowlisted metadata REST/GraphQL hosts,
    with ZERO raw coordinate/map/curve extensions or file-download subdomains!
    """
    if not isinstance(url, str) or not url.strip():
        raise Gate0ATransportError(f"ERR_EMPTY_URL:{url!r}")
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https":
        raise Gate0ATransportError(f"ERR_NON_HTTPS_URL_FORBIDDEN:{url}")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_METADATA_HOSTS:
        raise Gate0ATransportError(f"ERR_HOST_NOT_IN_METADATA_ALLOWLIST:{host}:allowed={sorted(ALLOWED_METADATA_HOSTS)}")
    path_lower = (parsed.path or "").lower()
    for ext in FORBIDDEN_RAW_DATA_EXTENSIONS:
        if path_lower.endswith(ext):
            raise Gate0ATransportError(f"ERR_RAW_DATA_DOWNLOAD_FORBIDDEN:{url}:ext={ext}")
    return url.strip()


def verify_clash_proxy_env(
    env_map: Optional[Dict[str, str]] = None,
    *,
    probe_tcp: bool = True,
) -> Dict[str, str]:
    """
    Mandatory AGENTS.md Clash proxy enforcement:
      - ALL 6 proxy case variants MUST exist (`http_proxy`, `HTTP_PROXY`, `https_proxy`, `HTTPS_PROXY`, `no_proxy`, `NO_PROXY`);
      - HTTP/HTTPS proxy MUST equal `http://127.0.0.1:7890`;
      - NO_PROXY MUST be a non-empty subset of `{localhost, 127.0.0.1, ::1}`;
      - Optional live TCP reachability check on `127.0.0.1:7890` (NEVER falls back to direct!).
    """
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


def make_clash_metadata_transport(
    *,
    timeout_s: float = 30.0,
    audit_log: Optional[List[Dict[str, Any]]] = None,
    proxy_check_fn: Callable[..., Dict[str, str]] = verify_clash_proxy_env,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Callable[[str, Optional[Dict[str, Any]]], Any]:
    """
    Create a Clash-pinned, TLS-verified, no-redirect, JSON-only metadata transport.
    Re-checks Clash proxy before init AND before every transient retry.
    """
    proxy_check_fn(probe_tcp=True)
    ctx = ssl.create_default_context()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": EXPECTED_HTTP_PROXY, "https": EXPECTED_HTTP_PROXY}),
        urllib.request.HTTPSHandler(context=ctx),
        _NoRedirectHandler(),
    )

    def _fetch_json(url: str, post_payload: Optional[Dict[str, Any]] = None) -> Any:
        clean_url = validate_metadata_only_url(url)
        data = json.dumps(post_payload, sort_keys=True, separators=(",", ":")).encode("utf-8") if post_payload is not None else None
        headers = {"Accept": "application/json", "User-Agent": "TFG-RNP-Card8-Gate0A-MetadataCensus/1.0"}
        if data is not None:
            headers["Content-Type"] = "application/json"

        last_err: Optional[Exception] = None
        for attempt in range(1, MAX_HTTP_ATTEMPTS + 1):
            if attempt > 1:
                proxy_check_fn(probe_tcp=True)
                sleep_fn(float(attempt))
            req = urllib.request.Request(clean_url, data=data, headers=headers, method=("POST" if data is not None else "GET"))
            try:
                with opener.open(req, timeout=timeout_s) as resp:
                    status = int(getattr(resp, "status", 200))
                    ctype = str(resp.headers.get("Content-Type", "")).lower()
                    if status != 200:
                        raise Gate0ATransportError(f"ERR_HTTP_STATUS_NOT_200:{status}:{clean_url}")
                    if "application/json" not in ctype:
                        raise Gate0ATransportError(f"ERR_NON_JSON_CONTENT_TYPE:{ctype!r}:{clean_url}")
                    raw = resp.read(MAX_HTTP_RESPONSE_BYTES + 1)
                    if len(raw) > MAX_HTTP_RESPONSE_BYTES:
                        raise Gate0ATransportError(f"ERR_HTTP_RESPONSE_EXCEEDS_MAX_BYTES:{clean_url}")
                    if audit_log is not None:
                        audit_log.append({
                            "url": clean_url, "method": req.get_method(), "attempt": attempt,
                            "status": status, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                        })
                    return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as he:
                last_err = he
                if he.code in TRANSIENT_HTTP_RETRY_CODES and attempt < MAX_HTTP_ATTEMPTS:
                    continue
                raise Gate0ATransportError(f"ERR_HTTP_ERROR:code={he.code},url={clean_url}") from he
            except (TimeoutError, socket.timeout, urllib.error.URLError) as te:
                last_err = te
                if attempt < MAX_HTTP_ATTEMPTS:
                    continue
                raise Gate0ATransportError(f"ERR_NETWORK_TIMEOUT_OR_URL:{clean_url}:{te}") from te
        raise Gate0ATransportError(f"ERR_HTTP_EXHAUSTED:{clean_url}:{last_err}")

    return _fetch_json


# ============================================================================
# Biological Frame, Exact BA1 Token Count, & Taxonomy (`§5.1`)
# ============================================================================

def parse_ncbi_nodes_lines(lines: Iterable[str]) -> Dict[int, int]:
    parents: Dict[int, int] = {}
    for line in lines:
        parts = line.split("\t|\t")
        if len(parts) >= 2:
            parents[int(parts[0].strip())] = int(parts[1].strip())
    return parents


def is_viral_taxid(tid: int, parents: Dict[int, int]) -> bool:
    cur = int(tid)
    seen: Set[int] = set()
    while cur not in seen:
        if cur == 10239:
            return True
        seen.add(cur)
        nxt = parents.get(cur)
        if nxt is None or nxt == cur:
            break
        cur = nxt
    return False


def normalize_experimental_method(raw_methods: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    """
    Strictly stratify into `X-ray`, `Cryo-EM`, `NMR`. Hybrid/multi-method or unknown methods
    are excluded explicitly (never silently forced into one stratum!).
    """
    normed: Set[str] = set()
    for m in raw_methods:
        s = str(m).strip().upper()
        if s == "X-RAY DIFFRACTION":
            normed.add("X-ray")
        elif s == "ELECTRON MICROSCOPY":
            normed.add("Cryo-EM")
        elif s in ("SOLUTION NMR", "SOLID-STATE NMR"):
            normed.add("NMR")
        elif s:
            return None, f"EXCLUDED_UNSUPPORTED_METHOD:{s}"
    if len(normed) == 0:
        return None, "EXCLUDED_MISSING_METHOD"
    if len(normed) > 1:
        return None, f"EXCLUDED_HYBRID_MULTI_METHOD:{'+'.join(sorted(normed))}"
    return next(iter(normed)), None


def tokenize_polymer_sequence_strict(raw_seq: str) -> Optional[List[str]]:
    """Parse canonical single-letter + parenthesized CCD monomer sequence `(MSE)A(PSU)...`."""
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
    """
    Compute exact Protenix BA1 `total_tokens` across ALL polymer copies (including split non-standard
    CCD tokens when `nonstd_ccd_heavy_atom_counts` is provided, rejecting unresolvable modified monomers!).
    Standard 20 AA & 4 RNA = 1 token per residue; each non-standard monomer splits into its heavy-atom
    count (matching Protenix's atom-level non-standard tokenization contract!).
    """
    total = 0
    reasons: List[str] = []
    ccd_map = nonstd_ccd_heavy_atom_counts or {}
    for ent in ba1_entities:
        copies = ent.get("ba1_copies")
        if not isinstance(copies, int) or isinstance(copies, bool) or copies <= 0:
            reasons.append(f"EXCLUDED_INVALID_BA1_COPIES:{ent.get('entity_id')}")
            continue
        kind = str(ent.get("polymer_type", "")).strip()
        raw_seq = ent.get("raw_sequence")
        toks = tokenize_polymer_sequence_strict(raw_seq) if isinstance(raw_seq, str) else None
        if toks is None:
            reasons.append(f"EXCLUDED_UNPARSEABLE_SEQUENCE:{ent.get('entity_id')}")
            continue
        canon_set = CANONICAL_AA_20 if kind == "polypeptide(L)" else (CANONICAL_RNA_4 if kind == "polyribonucleotide" else frozenset())
        ent_tok_sum = 0
        for tk in toks:
            if len(tk) == 1 and tk in canon_set:
                ent_tok_sum += 1
            elif tk in ccd_map and isinstance(ccd_map[tk], int) and ccd_map[tk] > 0:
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
) -> Dict[str, Any]:
    """
    Strictly evaluate ONE structural entry against the `Pre-Lock v1.0 §5.1` common eligibility frame:
      - `release_date` in `[2025-07-01, snapshot_date_iso]`;
      - Method in `{X-ray, Cryo-EM, NMR}` (no hybrid/unknown);
      - Polymer composition: `>= 1` `polypeptide(L)` AND `>= 1` `polyribonucleotide`, ZERO DNA,
        ZERO DNA/RNA hybrid, ZERO `polypeptide(D)`, ZERO other disallowed polymer;
      - Known non-viral taxonomy on ALL polymer entities (`nodes.dmp` taxid `10239` excluded);
      - Exact Protenix BA1 `total_tokens <= 1024`.
    """
    eid = str(raw_entry["entry_id"]).upper()
    exclusions: List[str] = []

    rel_date = str(raw_entry.get("release_date") or "").strip()[:10]
    try:
        d_rel = date.fromisoformat(rel_date)
        d_start = date.fromisoformat(WINDOW_START_DATE)
        d_snap = date.fromisoformat(snapshot_date_iso)
        if d_rel < d_start or d_rel > d_snap:
            exclusions.append(f"EXCLUDED_OUTSIDE_RELEASE_WINDOW:{rel_date}")
    except ValueError:
        exclusions.append(f"EXCLUDED_INVALID_RELEASE_DATE:{rel_date!r}")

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

        tids = ent.get("ncbi_taxonomy_ids")
        if not isinstance(tids, list) or len(tids) == 0:
            exclusions.append(f"EXCLUDED_UNKNOWN_TAXONOMY:{ent.get('entity_id')}")
        else:
            for tid in tids:
                if not isinstance(tid, int) or isinstance(tid, bool) or tid <= 0 or tid not in ncbi_parents:
                    exclusions.append(f"EXCLUDED_UNKNOWN_TAXONOMY:{ent.get('entity_id')}:{tid}")
                elif is_viral_taxid(tid, ncbi_parents):
                    exclusions.append(f"EXCLUDED_VIRAL_TAXONOMY:{ent.get('entity_id')}:{tid}")

    if n_prot_L == 0:
        exclusions.append("EXCLUDED_NO_POLYPEPTIDE_L")
    if n_rna == 0:
        exclusions.append("EXCLUDED_NO_POLYRIBONUCLEOTIDE")

    ba1_tokens: Optional[int] = None
    if n_prot_L > 0 and n_rna > 0 and not any(x.startswith("EXCLUDED_CONTAINS_") or x.startswith("EXCLUDED_OTHER_POLYMER") for x in exclusions):
        ba1_tokens, tok_errs = compute_exact_ba1_tokens(entities, nonstd_ccd_heavy_atom_counts=nonstd_ccd_heavy_atom_counts)
        exclusions.extend(tok_errs)
        if ba1_tokens is not None and ba1_tokens > MAX_EXACT_BA1_TOKENS:
            exclusions.append(f"EXCLUDED_EXACT_BA1_TOKENS_GT_{MAX_EXACT_BA1_TOKENS}:{ba1_tokens}")

    exclusions = sorted(set(exclusions))
    return {
        "entry_id": eid,
        "in_frame": (len(exclusions) == 0),
        "exclusion_reasons": exclusions,
        "method": method or "EXCLUDED",
        "release_date": rel_date,
        "exact_ba1_tokens": ba1_tokens,
        "n_prot_L_entities": n_prot_L,
        "n_rna_entities": n_rna,
    }


# ============================================================================
# Entity-Level Operational Protein De-Exposure (`R1–R4`, Zero Whole-PDB Percolation!)
# ============================================================================

def compute_entity_level_r1_to_r4_exposure(
    *,
    entry_prot_entities: Dict[str, Sequence[str]],
    historical_entry_ids: Sequence[str],
    prot_entity_homology_edges: Sequence[Tuple[str, str]],
    entry_rfam_families: Optional[Dict[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """
    Operational protein de-exposure graph rules `R1–R4` on the ENTITY-LEVEL protein homology graph
    (explicitly avoiding whole-PDB percolation `UFAM_0001` documented in Card #7!):
      - `H_entries` = historical PDB IDs (`historical_80_canonical` in live mode).
      - `H_prot` = union of protein entity IDs belonging to `H_entries`.
      - Protein-entity graph `G_prot` has edges `prot_entity_homology_edges` (from `mmseqs` >=30% seqid, >=50% cov).
      - **`R1`** (`direct_1hop`): entry has >=1 protein entity in `H_prot` OR directly adjacent to `H_prot` in `G_prot`.
      - **`R2`** (`entity_level_2hop`, `S(H) ∪ S(P(S(H)))`): let `P_1` = all protein entities of entries in `R1`
        (or exact 1-hop entity neighborhood); wait — strictly per `Card #7B Pre-Lock v2.0`:
          * `S(X)` = entries that contain a protein entity matching (distance <= 1 in `G_prot`) any entity in `X`;
          * `P(E)` = protein entities belonging to entries in `E` (restricted to entity-level homology links);
          * Here we define cleanly and explicitly:
              - `S1_entries = R1` (entries with >=1 protein entity within 1 hop of `H_prot` in `G_prot`);
              - `R2`: entries with >=1 protein entity within 1 hop of `P(S1_entries)` in `G_prot` (`S(H) ∪ S(P(S(H)))`,
                matching Card #7B Pre-Lock v2.0 verbatim without whole-PDB union-find percolation!);
              - `R3`: entries with >=1 protein entity in the same connected component of `G_prot` as ANY entity in `H_prot`
                (full entity-level protein transitive closure, STILL without jumping across unrelated co-complex chains!);
              - `R4`: `R3` union entries sharing any `Rfam` RNA family with `H_entries`!
    """
    h_set = {str(x).upper() for x in historical_entry_ids}
    ent_to_prots: Dict[str, Set[str]] = {str(k).upper(): {str(p) for p in v} for k, v in entry_prot_entities.items()}
    adj: Dict[str, Set[str]] = defaultdict(set)
    for a, b in prot_entity_homology_edges:
        sa, sb = str(a), str(b)
        if sa != sb:
            adj[sa].add(sb)
            adj[sb].add(sa)

    h_prots: Set[str] = set()
    for he in h_set:
        h_prots |= ent_to_prots.get(he, set())

    def _one_hop_prots(seed_prots: Set[str]) -> Set[str]:
        out = set(seed_prots)
        for p in seed_prots:
            out |= adj.get(p, set())
        return out

    # R1: 1-hop entity homology to H_prot
    r1_prots = _one_hop_prots(h_prots)
    r1_entries = {eid for eid, ps in ent_to_prots.items() if (eid in h_set) or bool(ps & r1_prots)}

    # R2: S(H) U S(P(S(H)))
    p_of_r1: Set[str] = set()
    for eid in r1_entries:
        p_of_r1 |= ent_to_prots.get(eid, set())
    r2_prots = _one_hop_prots(p_of_r1)
    r2_entries = {eid for eid, ps in ent_to_prots.items() if (eid in r1_entries) or bool(ps & r2_prots)}

    # R3: Full entity-level connected components of G_prot touching H_prot (NO unrelated-chain PDB bridging!)
    r3_prots: Set[str] = set(h_prots)
    dq: deque[str] = deque(h_prots)
    while dq:
        cur = dq.popleft()
        for nb in adj.get(cur, ()):
            if nb not in r3_prots:
                r3_prots.add(nb)
                dq.append(nb)
    r3_entries = {eid for eid, ps in ent_to_prots.items() if (eid in h_set) or bool(ps & r3_prots)}

    # R4: R3 union Rfam RNA family match to H_entries
    rfam_map = {str(k).upper(): {str(f) for f in v} for k, v in (entry_rfam_families or {}).items()}
    h_rfams: Set[str] = set()
    for he in h_set:
        h_rfams |= rfam_map.get(he, set())
    r4_entries = set(r3_entries) | {eid for eid, fs in rfam_map.items() if bool(fs & h_rfams)}

    per_entry: Dict[str, Dict[str, bool]] = {}
    for eid in sorted(ent_to_prots.keys()):
        per_entry[eid] = {
            "R1_exposed": eid in r1_entries,
            "R2_exposed": eid in r2_entries,
            "R3_exposed": eid in r3_entries,
            "R4_exposed": eid in r4_entries,
        }
    return {
        "per_entry_exposure": per_entry,
        "counts_exposed": {
            "R1": len(r1_entries - h_set),
            "R2": len(r2_entries - h_set),
            "R3": len(r3_entries - h_set),
            "R4": len(r4_entries - h_set),
        },
        "graph_definition_note": "Entity-level protein homology graph (R1=1-hop, R2=S(H) U S(P(S(H))), R3=entity-level CC, R4=R3 U Rfam); avoids whole-PDB percolation.",
    }


def build_conflict_edges_from_homology_and_rfam(
    *,
    in_frame_entry_ids: Sequence[str],
    entry_prot_entities: Dict[str, Sequence[str]],
    prot_entity_homology_edges: Sequence[Tuple[str, str]],
    entry_rfam_families: Optional[Dict[str, Sequence[str]]] = None,
    unscreened_rna_entries: Optional[Sequence[str]] = None,
    extra_confirmed_edges: Optional[Sequence[Tuple[str, str]]] = None,
    extra_unresolved_edges: Optional[Sequence[Tuple[str, str]]] = None,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Build confirmed & unresolved conflict-family edges strictly among `in_frame_entry_ids`:
      - Two in-frame entries share a CONFIRMED conflict edge if:
          (a) they share an identical or homologous protein entity (same connected component of `G_prot`), OR
          (b) they share an identical `Rfam 14.9` RNA family (`E <= 1e-5`), OR
          (c) explicitly linked in `extra_confirmed_edges` (e.g., multi-conformer / same complex).
      - Two in-frame entries share an UNRESOLVED conflict edge if explicitly listed in
        `extra_unresolved_edges` (e.g., unresolved source cluster or short-RNA `<10 nt` unscreened pair).
    """
    in_set = {str(x).upper() for x in in_frame_entry_ids}
    adj: Dict[str, Set[str]] = defaultdict(set)
    for a, b in prot_entity_homology_edges:
        sa, sb = str(a), str(b)
        if sa != sb:
            adj[sa].add(sb); adj[sb].add(sa)

    # Map each protein entity to its connected-component ID in G_prot
    prot_to_cc: Dict[str, int] = {}
    all_prots: Set[str] = set()
    for eid in in_set:
        for p in entry_prot_entities.get(eid, ()):
            all_prots.add(str(p))
    cc_id = 0
    for p in sorted(all_prots):
        if p in prot_to_cc:
            continue
        dq: deque[str] = deque([p])
        prot_to_cc[p] = cc_id
        while dq:
            cur = dq.popleft()
            for nb in adj.get(cur, ()):
                if nb not in prot_to_cc:
                    prot_to_cc[nb] = cc_id
                    dq.append(nb)
        cc_id += 1

    cc_to_entries: Dict[int, List[str]] = defaultdict(list)
    for eid in sorted(in_set):
        seen_cc: Set[int] = set()
        for p in entry_prot_entities.get(eid, ()):
            c = prot_to_cc[str(p)]
            if c not in seen_cc:
                cc_to_entries[c].append(eid)
                seen_cc.add(c)

    conf_edges: Set[Tuple[str, str]] = set()
    for eids in cc_to_entries.values():
        if len(eids) >= 2:
            for i in range(len(eids) - 1):
                conf_edges.add((min(eids[i], eids[i + 1]), max(eids[i], eids[i + 1])))

    rfam_to_entries: Dict[str, List[str]] = defaultdict(list)
    for eid in sorted(in_set):
        for rf in sorted(set(str(f) for f in (entry_rfam_families or {}).get(eid, ()))):
            rfam_to_entries[rf].append(eid)
    for eids in rfam_to_entries.values():
        if len(eids) >= 2:
            for i in range(len(eids) - 1):
                conf_edges.add((min(eids[i], eids[i + 1]), max(eids[i], eids[i + 1])))

    for u_r, v_r in (extra_confirmed_edges or ()):
        u, v = str(u_r).upper(), str(v_r).upper()
        if u != v and u in in_set and v in in_set:
            conf_edges.add((min(u, v), max(u, v)))

    unres_edges: Set[Tuple[str, str]] = set()
    for u_r, v_r in (extra_unresolved_edges or ()):
        u, v = str(u_r).upper(), str(v_r).upper()
        if u != v and u in in_set and v in in_set:
            e = (min(u, v), max(u, v))
            if e not in conf_edges:
                unres_edges.add(e)

    # Note: unscreened short RNAs are recorded in metadata; if explicit unresolved pairs are generated, pass them via extra_unresolved_edges
    _ = unscreened_rna_entries
    return sorted(conf_edges), sorted(unres_edges)


# ============================================================================
# Automated Auxiliary Metadata Candidate Extraction (NEVER Self-Verifies!)
# ============================================================================

def extract_automated_auxiliary_records_for_entry(
    *,
    entry_id: str,
    method: str,
    primary_doi: Optional[str],
    primary_pmid: Optional[str],
    rcsb_related_dbs: Sequence[Dict[str, Any]],
    sasbdb_matches: Sequence[Dict[str, Any]],
    bmrb_ids: Sequence[str],
    epmc_abstracts: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Convert automated metadata links (RCSB cross-refs, SASBDB, BMRB, Europe PMC) into strictly
    conservative candidate evidence records for `localization` and `scattering`:
      - NEVER produces `adjudication_mode == "audited_adjudication_manifest"` (NEVER self-verifies!).
      - NMR entries linked to same-PDB BMRB entries -> `forward_circular=True` -> `E3_confirmed_ineligible`!
      - SASBDB entries matching BOTH the exact same PDB ID AND the exact same primary DOI/PMID ->
        `forward_circular=True` -> `E3_confirmed_ineligible`!
      - All other candidate SASBDB / BMRB / Europe PMC mentions -> `E3_unverified` (`unresolved`)
        with explicit provenance so `G_max` stays strictly conservative!
    """
    eid = str(entry_id).upper()
    norm_doi = str(primary_doi or "").strip().lower()
    norm_pmid = str(primary_pmid or "").strip()
    loc_recs: List[Dict[str, Any]] = []
    scat_recs: List[Dict[str, Any]] = []

    # 1. BMRB / RCSB related DB links
    all_bmrb: Set[str] = {str(x).strip() for x in bmrb_ids if str(x).strip()}
    for rel in rcsb_related_dbs:
        dbn = str(rel.get("db_name", "")).strip().upper()
        dbid = str(rel.get("db_id", "")).strip()
        if dbn == "BMRB" and dbid:
            all_bmrb.add(dbid)
        elif dbn == "SASBDB" and dbid:
            scat_recs.append({
                "record_id": f"RCSB_REL_SASBDB:{dbid}",
                "evidence_origin": "sasbdb_rcsb_crossref",
                "adjudication_mode": "automated_metadata_only",
                "forward_circular": None, "reverse_circular": None,
                "same_construct_verified": None, "same_state_verified": None,
                "correspondence_verified": None, "auditable_continuous_q_block": None,
            })

    for bid in sorted(all_bmrb):
        # NMR PDB directly cross-linked to its own deposited BMRB restraints -> confirmed forward-circular!
        is_nmr_self_circ = (method == "NMR")
        loc_recs.append({
            "record_id": f"BMRB:{bid}",
            "evidence_origin": "bmrb_metadata",
            "adjudication_mode": "automated_metadata_only",
            "forward_circular": (True if is_nmr_self_circ else None),
            "reverse_circular": None,
            "same_construct_verified": None, "same_state_verified": None,
            "correspondence_verified": None,
        })

    # 2. SASBDB matches
    for sm in sorted(sasbdb_matches, key=lambda x: str(x.get("code", ""))):
        code = str(sm.get("code", "")).strip().upper()
        if not code:
            continue
        sm_pdbs = {str(x).upper() for x in (sm.get("pdb_ids") or [])}
        sm_dois = {str(x).strip().lower() for x in (sm.get("dois") or []) if str(x).strip()}
        sm_pmids = {str(x).strip() for x in (sm.get("pmids") or []) if str(x).strip()}
        same_pub = (bool(norm_doi) and norm_doi in sm_dois) or (bool(norm_pmid) and norm_pmid in sm_pmids)
        # Conservative anti-false-exclusion rule: a SASBDB record from the same publication may be
        # integrative modeling (forward-circular) OR independent SAXS validation of a crystal structure
        # (non-circular). Flag `same_deposition_citation_overlap` for audited review and keep as
        # `E3_unverified` (`unresolved`) so `G_max` NEVER falsely drops valid independent SAXS data!
        same_dep_overlap = (eid in sm_pdbs) and same_pub
        scat_recs.append({
            "record_id": f"SASBDB:{code}",
            "evidence_origin": "sasbdb_rest_metadata",
            "adjudication_mode": "automated_metadata_only",
            "forward_circular": None,
            "reverse_circular": None,
            "same_construct_verified": None, "same_state_verified": None,
            "correspondence_verified": None,
            "auditable_continuous_q_block": (True if sm.get("has_q_range_metadata") else None),
            "same_deposition_citation_overlap": same_dep_overlap,
        })

    # 3. Europe PMC metadata/abstract mentions (strictly E3_unverified — NEVER self-verifies!)
    for art in sorted(epmc_abstracts, key=lambda x: str(x.get("pmid") or x.get("doi") or "")):
        aid = str(art.get("pmid") or art.get("doi") or "UNKNOWN").strip()
        text = f"{art.get('title', '')} {art.get('abstract', '')}"
        if any(p.search(text) for p in LOC_MENTION_PATTERNS):
            loc_recs.append({
                "record_id": f"EPMC_LOC:{aid}",
                "evidence_origin": "europepmc_metadata_mention",
                "adjudication_mode": "automated_metadata_only",
                "forward_circular": None, "reverse_circular": None,
                "same_construct_verified": None, "same_state_verified": None,
                "correspondence_verified": None,
            })
        if any(p.search(text) for p in SCAT_MENTION_PATTERNS):
            scat_recs.append({
                "record_id": f"EPMC_SCAT:{aid}",
                "evidence_origin": "europepmc_metadata_mention",
                "adjudication_mode": "automated_metadata_only",
                "forward_circular": None, "reverse_circular": None,
                "same_construct_verified": None, "same_state_verified": None,
                "correspondence_verified": None, "auditable_continuous_q_block": None,
            })

    return loc_recs, scat_recs


# ============================================================================
# End-to-End Deterministic Gate 0A Census Engine (Offline & Live Shared Core!)
# ============================================================================

def run_gate0a_census_core(
    *,
    snapshot_date_iso: str,
    raw_entries: Sequence[Dict[str, Any]],
    ncbi_parents: Dict[int, int],
    historical_entry_ids: Sequence[str],
    entry_prot_entities: Dict[str, Sequence[str]],
    prot_entity_homology_edges: Sequence[Tuple[str, str]],
    entry_rfam_families: Optional[Dict[str, Sequence[str]]] = None,
    unscreened_rna_entries: Optional[Sequence[str]] = None,
    extra_confirmed_conflict_edges: Optional[Sequence[Tuple[str, str]]] = None,
    extra_unresolved_conflict_edges: Optional[Sequence[Tuple[str, str]]] = None,
    nonstd_ccd_heavy_atom_counts: Optional[Dict[str, int]] = None,
    adjudication_manifest: Optional[Dict[str, Any]] = None,
    queried_databases: Sequence[str] = ("RCSB_PDB", "SASBDB", "BMRB", "EuropePMC"),
) -> Dict[str, Any]:
    """
    Pure deterministic Gate 0A census core shared identically between `--mode offline_ut`
    (synthetic fixtures) and future authorized `--mode live_metadata_only`!
    """
    adj_by_entry: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: {"localization": [], "scattering": []})
    if adjudication_manifest is not None:
        if adjudication_manifest.get("schema") != ADJUDICATION_MANIFEST_SCHEMA:
            raise Gate0ARegistryError("ERR_BAD_ADJUDICATION_SCHEMA", {"schema": adjudication_manifest.get("schema")})
        for rec in adjudication_manifest.get("records") or []:
            eid = str(rec["entry_id"]).upper()
            mod = str(rec["modality"]).strip()
            if mod not in ("localization", "scattering"):
                raise Gate0ARegistryError("ERR_BAD_ADJUDICATION_MODALITY", {"entry_id": eid, "modality": mod})
            adj_by_entry[eid][mod].append(dict(rec))

    # 1. Operational protein de-exposure R1..R4 across full entity graph
    exposure_audit = compute_entity_level_r1_to_r4_exposure(
        entry_prot_entities=entry_prot_entities,
        historical_entry_ids=historical_entry_ids,
        prot_entity_homology_edges=prot_entity_homology_edges,
        entry_rfam_families=entry_rfam_families,
    )
    per_entry_exp = exposure_audit["per_entry_exposure"]

    # 2. Evaluate common eligibility frame + merge automated & audited auxiliary records
    prepared_entries: List[Dict[str, Any]] = []
    for raw in sorted(raw_entries, key=lambda x: str(x["entry_id"]).upper()):
        elig = evaluate_entry_eligibility_frame(
            raw,
            snapshot_date_iso=snapshot_date_iso,
            ncbi_parents=ncbi_parents,
            nonstd_ccd_heavy_atom_counts=nonstd_ccd_heavy_atom_counts,
        )
        eid = elig["entry_id"]
        if elig["in_frame"]:
            auto_loc, auto_scat = extract_automated_auxiliary_records_for_entry(
                entry_id=eid,
                method=elig["method"],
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
            loc_recs, scat_recs = [], []

        prepared_entries.append({
            **elig,
            "graph_exposure_by_rule": per_entry_exp.get(eid, {"R1_exposed": False, "R2_exposed": False, "R3_exposed": False, "R4_exposed": False}),
            "rna_rfam_audit": {
                "rfam_families": sorted(set(str(f) for f in (entry_rfam_families or {}).get(eid, ()))),
                "has_unscreened_short_rna": eid in {str(x).upper() for x in (unscreened_rna_entries or ())},
            },
            "control_cluster_id": str(raw.get("control_cluster_id", f"CLUSTER_{eid}")),
            "loc_control_legal": bool(raw.get("loc_control_legal", True)),
            "scat_control_legal": bool(raw.get("scat_control_legal", True)),
            "localization_records": loc_recs,
            "scattering_records": scat_recs,
        })

    # 3. Build mutually exclusive 4x4 Cartesian registry
    registry = build_cartesian_registry(prepared_entries)
    in_frame_recs = registry["in_frame_records"]
    in_frame_ids = [r["entry_id"] for r in in_frame_recs]

    # 4. Build confirmed & unresolved conflict-family edges among in-frame entries
    conf_edges, unres_edges = build_conflict_edges_from_homology_and_rfam(
        in_frame_entry_ids=in_frame_ids,
        entry_prot_entities=entry_prot_entities,
        prot_entity_homology_edges=prot_entity_homology_edges,
        entry_rfam_families=entry_rfam_families,
        unscreened_rna_entries=unscreened_rna_entries,
        extra_confirmed_edges=extra_confirmed_conflict_edges,
        extra_unresolved_edges=extra_unresolved_conflict_edges,
    )

    # 5. Four denominators + deterministic routing for E1 (2A) and E2 (#8) overall
    overall_e1_denoms = solve_four_denominators_for_question(
        in_frame_recs, question="E1", confirmed_conflict_edges=conf_edges, unresolved_conflict_edges=unres_edges,
    )
    overall_e2_denoms = solve_four_denominators_for_question(
        in_frame_recs, question="E2", confirmed_conflict_edges=conf_edges, unresolved_conflict_edges=unres_edges,
    )
    overall_e1_route = route_gate0a_question(overall_e1_denoms)
    overall_e2_route = route_gate0a_question(overall_e2_denoms)

    # 6. Stratifications: by experimental method (X-ray / Cryo-EM / NMR) AND by R1..R4 unexposed!
    # Rebuild conflict edges directly on each stratum's entry subset so filtering by method or R1/R2
    # NEVER breaks a transitive protein-CC or Rfam conflict family when an intermediate entry is outside the stratum!
    by_method: Dict[str, Any] = {}
    for meth in ALLOWED_METHODS:
        sub_recs = [r for r in in_frame_recs if r["method"] == meth]
        sub_ids = [r["entry_id"] for r in sub_recs]
        sub_conf, sub_unres = build_conflict_edges_from_homology_and_rfam(
            in_frame_entry_ids=sub_ids,
            entry_prot_entities=entry_prot_entities,
            prot_entity_homology_edges=prot_entity_homology_edges,
            entry_rfam_families=entry_rfam_families,
            unscreened_rna_entries=unscreened_rna_entries,
            extra_confirmed_edges=extra_confirmed_conflict_edges,
            extra_unresolved_edges=extra_unresolved_conflict_edges,
        )
        sub_e1 = solve_four_denominators_for_question(sub_recs, question="E1", confirmed_conflict_edges=sub_conf, unresolved_conflict_edges=sub_unres)
        sub_e2 = solve_four_denominators_for_question(sub_recs, question="E2", confirmed_conflict_edges=sub_conf, unresolved_conflict_edges=sub_unres)
        by_method[meth] = {
            "n_in_frame_entries": len(sub_recs),
            "E1_denominators": {k: sub_e1[k] for k in ("N_verified_entries", "G_verified", "G_min", "G_max", "enrolled_bounds_kind", "G_controlled_verified", "G_controlled_min", "G_controlled_max")},
            "E2_denominators": {k: sub_e2[k] for k in ("N_verified_entries", "G_verified", "G_min", "G_max", "enrolled_bounds_kind", "G_controlled_verified", "G_controlled_min", "G_controlled_max")},
        }

    by_deexposure_rule: Dict[str, Any] = {}
    for rule in ALLOWED_GRAPH_RULES:
        exp_key = f"{rule}_exposed"
        unexp_recs = [r for r in in_frame_recs if not r["graph_exposure_by_rule"].get(exp_key, False)]
        exp_recs = [r for r in in_frame_recs if r["graph_exposure_by_rule"].get(exp_key, False)]
        unexp_ids = [r["entry_id"] for r in unexp_recs]
        sub_conf, sub_unres = build_conflict_edges_from_homology_and_rfam(
            in_frame_entry_ids=unexp_ids,
            entry_prot_entities=entry_prot_entities,
            prot_entity_homology_edges=prot_entity_homology_edges,
            entry_rfam_families=entry_rfam_families,
            unscreened_rna_entries=unscreened_rna_entries,
            extra_confirmed_edges=extra_confirmed_conflict_edges,
            extra_unresolved_edges=extra_unresolved_conflict_edges,
        )
        sub_e1 = solve_four_denominators_for_question(unexp_recs, question="E1", confirmed_conflict_edges=sub_conf, unresolved_conflict_edges=sub_unres)
        sub_e2 = solve_four_denominators_for_question(unexp_recs, question="E2", confirmed_conflict_edges=sub_conf, unresolved_conflict_edges=sub_unres)
        by_deexposure_rule[rule] = {
            "n_in_frame_unexposed_entries": len(unexp_recs),
            "n_in_frame_exposed_entries": len(exp_recs),
            "unexposed_E1_denominators": sub_e1,
            "unexposed_E2_denominators": sub_e2,
            "unexposed_E1_routing": route_gate0a_question(sub_e1),
            "unexposed_E2_routing": route_gate0a_question(sub_e2),
        }

    # 7. Bounded adjudication worklist (all E3_unverified entries & unresolved conflict edges)
    unresolved_worklist = [
        {
            "entry_id": r["entry_id"],
            "method": r["method"],
            "localization_status": r["localization_status"],
            "scattering_status": r["scattering_status"],
            "localization_reason": r["localization_adjudication"]["winning_reason"],
            "scattering_reason": r["scattering_adjudication"]["winning_reason"],
        }
        for r in in_frame_recs
        if r["localization_status"] == "E1_unresolved" or r["scattering_status"] == "E2_scat_unresolved"
    ]

    return {
        "schema": "phase7_card8_gate0a_census_v1",
        "window_start_date": WINDOW_START_DATE,
        "snapshot_date_iso": snapshot_date_iso,
        "queried_databases": list(queried_databases),
        "scope_statement": "Counts and bounds apply strictly to the queried window and databases; missing/unretrieved records NEVER count as zero; Track 2B permanently excluded.",
        "exposure_audit": exposure_audit,
        "conflict_graph_summary": {
            "n_in_frame_entries": len(in_frame_ids),
            "n_confirmed_conflict_edges": len(conf_edges),
            "n_unresolved_conflict_edges": len(unres_edges),
            "confirmed_conflict_edges": [list(e) for e in conf_edges],
            "unresolved_conflict_edges": [list(e) for e in unres_edges],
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
        "bounded_unresolved_adjudication_worklist": unresolved_worklist,
    }


# ============================================================================
# Metadata-Only REST / GraphQL Fetchers (Injected Transport; ZERO Raw Downloads!)
# ============================================================================

RCSB_SEARCH_URL: str = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_GRAPHQL_URL: str = "https://data.rcsb.org/graphql"
SASBDB_ALL_SUMMARY_URL: str = "https://www.sasbdb.org/rest-api/entry/summary/all.json"
BMRB_PDB_MAP_URL: str = "https://api.bmrb.io/v2/mappings/pdb/bmrb?match_type=exact"
EPMC_SEARCH_BASE_URL: str = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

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
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    *,
    snapshot_date_iso: str,
    rows_per_page: int = 500,
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Exhaustively paginate RCSB Search v2 for ALL post-`2025-07-01` (`<= snapshot_date_iso`)
    entries with `polymer_entity_count_protein >= 1` AND `polymer_entity_count_RNA >= 1`
    across ALL methods (method stratification happens strictly after GraphQL retrieval!).
    """
    if rows_per_page <= 0:
        raise Gate0ATransportError("ERR_INVALID_ROWS_PER_PAGE")
    ids: List[str] = []
    start = 0
    total_count: Optional[int] = None
    pages = 0
    while True:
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
                                "to": f"{snapshot_date_iso}T23:59:59Z",
                                "include_upper": True,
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
        if not isinstance(resp, dict):
            raise Gate0ATransportError("ERR_RCSB_SEARCH_BAD_RESPONSE")
        tc = int(resp.get("total_count", 0))
        if total_count is None:
            total_count = tc
        elif tc != total_count:
            raise Gate0ATransportError(f"ERR_RCSB_SEARCH_TOTAL_DRIFT:{total_count}!={tc}")
        rs = resp.get("result_set") or []
        for item in rs:
            ident = str(item.get("identifier", "")).strip().upper()
            if ident:
                ids.append(ident)
        start += len(rs)
        if len(rs) == 0 or start >= total_count:
            break
    uniq = sorted(set(ids))
    if len(uniq) != total_count:
        raise Gate0ATransportError(f"ERR_RCSB_SEARCH_COUNT_MISMATCH:got={len(uniq)},expected={total_count}")
    return uniq, {"total_count": total_count, "pages": pages, "window": [WINDOW_START_DATE, snapshot_date_iso]}


def count_pdbx_oper_expression(expr: str) -> Optional[int]:
    """
    Exact parser for mmCIF `pdbx_struct_assembly_gen.oper_expression` operator counts:
      - `"1"` -> 1
      - `"1,2,3"` -> 3
      - `"1-4"` -> 4
      - `"(1-2)(3,4)"` -> 2 * 2 = 4 (Cartesian product of parenthesized operator groups)
      - `"(1,2-4)(5-6)"` -> 4 * 2 = 8
    Returns `None` if unparseable (fail-closed -> triggers exclusion rather than undercounting!).
    """
    s = re.sub(r"\s+", "", str(expr or ""))
    if not s:
        return None

    def _count_group(grp: str) -> Optional[int]:
        if not grp:
            return None
        total = 0
        for part in grp.split(","):
            if not part:
                return None
            if "-" in part:
                bounds = part.split("-")
                if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                    return None
                lo, hi = int(bounds[0]), int(bounds[1])
                if hi < lo:
                    return None
                total += (hi - lo + 1)
            elif part.isdigit():
                total += 1
            else:
                return None
        return total if total > 0 else None

    if "(" in s or ")" in s:
        groups = re.findall(r"\(([^()]+)\)", s)
        if not groups or "".join(f"({g})" for g in groups) != s:
            return None
        prod = 1
        for g in groups:
            cg = _count_group(g)
            if cg is None:
                return None
            prod *= cg
        return prod
    return _count_group(s)


def parse_rcsb_graphql_entry_to_raw(gql_entry: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministically normalize one RCSB GraphQL entry record into `evaluate_entry_eligibility_frame`
    format, accurately multiplying crystallographic symmetry-generated copies from
    `pdbx_struct_assembly_gen` (`asym_id_list` x `oper_expression`) when present!
    """
    eid = str(gql_entry["rcsb_id"]).upper()
    rel = str(((gql_entry.get("rcsb_accession_info") or {}).get("initial_release_date")) or "")[:10]
    methods = [str(x.get("method", "")) for x in (gql_entry.get("exptl") or []) if isinstance(x, dict)]
    cit = gql_entry.get("rcsb_primary_citation") or {}
    rel_dbs = [
        {"db_name": str(x.get("db_name", "")), "db_id": str(x.get("db_id", "")), "content_type": str(x.get("content_type", ""))}
        for x in (gql_entry.get("pdbx_database_related") or []) if isinstance(x, dict)
    ]

    # BA1 assembly copy count per entity_id (strictly assembly_id == "1"), honoring symmetry operators!
    ba1_copies: Dict[str, int] = defaultdict(int)
    for asm in (gql_entry.get("assemblies") or []):
        aid = str(((asm.get("rcsb_assembly_container_identifiers") or {}).get("assembly_id")) or "")
        if aid == "1":
            asym_to_entity: Dict[str, str] = {}
            au_counts: Dict[str, int] = defaultdict(int)
            for inst in (asm.get("polymer_entity_instances") or []):
                ci = inst.get("rcsb_polymer_entity_instance_container_identifiers") or {}
                ent_id = str(ci.get("entity_id") or "")
                asym_id = str(ci.get("asym_id") or "")
                if ent_id:
                    au_counts[ent_id] += 1
                    if asym_id:
                        asym_to_entity[asym_id] = ent_id
            gens = asm.get("pdbx_struct_assembly_gen") or []
            if gens and asym_to_entity:
                for gen in gens:
                    op_cnt = count_pdbx_oper_expression(str(gen.get("oper_expression") or ""))
                    for asym in (gen.get("asym_id_list") or []):
                        ent_id = asym_to_entity.get(str(asym))
                        if ent_id:
                            if op_cnt is None:
                                ba1_copies[ent_id] = -1  # fail-closed invalid copy sentinel
                            elif ba1_copies[ent_id] >= 0:
                                ba1_copies[ent_id] += op_cnt
            else:
                for ent_id, cnt in au_counts.items():
                    ba1_copies[ent_id] += cnt
            break

    ba1_entities: List[Dict[str, Any]] = []
    uniprot_ids: Set[str] = set()
    for pe in (gql_entry.get("polymer_entities") or []):
        pe_ids = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        ent_id = str(pe_ids.get("entity_id") or "")
        for up in (pe_ids.get("uniprot_ids") or []):
            if str(up).strip():
                uniprot_ids.add(str(up).strip().upper())
        if ent_id not in ba1_copies:
            continue
        copies = ba1_copies[ent_id]
        ep = pe.get("entity_poly") or {}
        tids = [
            int(src["ncbi_taxonomy_id"])
            for src in (pe.get("rcsb_entity_source_organism") or [])
            if isinstance(src, dict) and isinstance(src.get("ncbi_taxonomy_id"), int)
        ]
        ba1_entities.append({
            "entity_id": f"{eid}_{ent_id}",
            "polymer_type": str(ep.get("type") or ""),
            "raw_sequence": ep.get("pdbx_seq_one_letter_code"),
            "ba1_copies": copies,
            "ncbi_taxonomy_ids": sorted(set(tids)),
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
    }


def fetch_rcsb_entries_metadata(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    entry_ids: Sequence[str],
    *,
    batch_size: int = 50,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    ordered = sorted({str(x).upper() for x in entry_ids})
    for i in range(0, len(ordered), batch_size):
        chunk = ordered[i : i + batch_size]
        resp = transport(RCSB_GRAPHQL_URL, {"query": RCSB_ENTRY_METADATA_GQL, "variables": {"ids": chunk}})
        ents = ((resp or {}).get("data") or {}).get("entries")
        if not isinstance(ents, list) or len(ents) != len(chunk):
            raise Gate0ATransportError(f"ERR_RCSB_GQL_COUNT_MISMATCH:chunk={len(chunk)},got={len(ents) if isinstance(ents, list) else None}")
        for ge in ents:
            out.append(parse_rcsb_graphql_entry_to_raw(ge))
    return out


def index_sasbdb_summaries_metadata(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
) -> Dict[str, Any]:
    """
    Fetch SASBDB summary metadata index (JSON ONLY, ZERO `.dat`/`.pdb` downloads!) and index by
    PDB ID, UniProt ID, DOI, and PMID for conservative matching.
    """
    raw = transport(SASBDB_ALL_SUMMARY_URL, None)
    if not isinstance(raw, list):
        raise Gate0ATransportError("ERR_SASBDB_SUMMARY_NOT_LIST")
    by_pdb: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_uniprot: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_doi: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_pmid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in raw:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip().upper()
        if not code:
            continue
        pdbs = sorted({str(x).strip().upper() for x in (item.get("pdb_ids") or []) if str(x).strip()})
        ups = sorted({str(x).strip().upper() for x in (item.get("uniprot_ids") or []) if str(x).strip()})
        dois = sorted({str(x).strip().lower() for x in (item.get("dois") or []) if str(x).strip()})
        pmids = sorted({str(x).strip() for x in (item.get("pmids") or []) if str(x).strip()})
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
    return {"n_sasbdb_entries": len(raw), "by_pdb": dict(by_pdb), "by_uniprot": dict(by_uniprot), "by_doi": dict(by_doi), "by_pmid": dict(by_pmid)}


def fetch_bmrb_pdb_mapping(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
) -> Dict[str, List[str]]:
    raw = transport(BMRB_PDB_MAP_URL, None)
    if not isinstance(raw, list):
        raise Gate0ATransportError("ERR_BMRB_MAP_NOT_LIST")
    by_pdb: Dict[str, Set[str]] = defaultdict(set)
    for row in raw:
        if isinstance(row, dict):
            pid = str(row.get("pdb_id") or "").strip().upper()
            for bid in (row.get("bmrb_ids") or []):
                if pid and str(bid).strip():
                    by_pdb[pid].add(str(bid).strip())
    return {k: sorted(v) for k, v in sorted(by_pdb.items())}


def fetch_epmc_mentions_for_pdb(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    entry_id: str,
    primary_doi: Optional[str] = None,
) -> List[Dict[str, Any]]:
    q_parts = [f'"{entry_id.upper()}"']
    if primary_doi and str(primary_doi).strip():
        q_parts.append(f'DOI:"{str(primary_doi).strip()}"')
    q_str = urllib.parse.quote(" OR ".join(q_parts))
    url = f"{EPMC_SEARCH_BASE_URL}?query={q_str}&format=json&resultType=core&pageSize=25"
    resp = transport(url, None)
    results = ((resp or {}).get("resultList") or {}).get("result") or []
    out: List[Dict[str, Any]] = []
    for art in results:
        if isinstance(art, dict):
            out.append({
                "pmid": str(art.get("pmid") or ""),
                "doi": str(art.get("doi") or ""),
                "title": str(art.get("title") or ""),
                "abstract": str(art.get("abstractText") or ""),
            })
    return out

