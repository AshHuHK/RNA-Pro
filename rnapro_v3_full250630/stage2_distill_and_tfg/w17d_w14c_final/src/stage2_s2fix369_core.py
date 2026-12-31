#!/usr/bin/env python3
"""W14b S2-FIX-369.2 Authoritative Core (`stage2_s2fix369_core.py`).

100% zero-divergence implementation of:
  - Codex #2 `§369` (`CONTRACT369.md`, `spec369.json`, `RCCD369.json`, `tfg_id_crosswalk369.jsonl`,
    `metrics369.py`, `rgeom369.py`)
  - Node C `§17` (`C-S0-8` `verify_stage2_fixes_adversarial.py`)
  - Codex #2 `§377` (`VERDICT377.md` & `NEXT377.md`) full end-to-end hardening!

Key W14b Core Hardening:
  - ZERO `assert` statements (`python -O` resilient!).
  - `strict_json_loads`: rejects duplicate keys, NaN/Inf constants, AND float literal overflow (`1e400` -> `inf`)!
  - `select_xsi_bimodal_indices` & `select_deer_bimodal_indices`: explicitly reject duplicate `draw_id`s!
  - `extract_atom_keys_and_bonds_from_atom_array`: validates real `atom_array.element` against canonical
    RNA heavy-atom elements (`C/N/O/P`) AND preserves raw covalent bond multiplicity (ZERO silent dedup!)
    so duplicate/reversed edges are caught by `native_abs_geom_audit`!
  - Pinned `freeze02_3500`, `Full6107`, `OOF6107`, `W4 SHA256SUMS`, `W5 SHA256SUMS`, `MASTER_PLAN_SHA256`,
    and strict `validate_external_digest_map` (forbids partial/empty external manifest maps!).
"""
from __future__ import annotations

import datetime as _dt
import gzip
import hashlib
import io
import itertools
import json
import math
import os
import pickle
import re
import struct
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
LEGACY_ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
PHASE0 = HUB / "phase0_full250630"
C2_P348 = LEGACY_ROOT / "group_sync_20261218/work_codex2/phase0_348"
C2_P362 = LEGACY_ROOT / "group_sync_20261218/work_codex2/phase0_362"
C2_P368 = LEGACY_ROOT / "group_sync_20261218/work_codex2/phase0_368"
Q1B_DIR = HUB / "nodeA/diag_q1_le1500/q1b_physics_v3"
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W12_DIR = HUB / "node4090/w12_rfm_v4_full_stage2_3711"

# Pinned immutable external contract & reference digests (`CONTRACT369`, `spec369`, `VERDICT377`)
CONTRACT_VERSION = "S2-FIX-369.1"
PACKAGE_EDITION = "W14c_S2FIX391_W17D"
MASTER_PLAN_PATH = PHASE0 / "RNAPRO_V3_STAGE1_15_CONF_MASTER_PLAN_FINAL.md"
MASTER_PLAN_SHA256 = "af3a92a6780a6e373664cc54887f41a0de0d595a2e71478a1f8dab8a0a16fd7c"
CONTRACT369_PATH = C2_P368 / "CONTRACT369.md"
CONTRACT369_SHA256 = "30e12f1cdc6074cf219ecaeaf390731bd3567c9d2f9a77453f2e722233158d74"
SPEC369_PATH = C2_P368 / "spec369.json"
SPEC369_SHA256 = "9e7b31adf3dbb294e2b71a357aaa3344965fbe89f0095cbeacbc6483ce08dc87"
RCCD369_PATH = C2_P368 / "RCCD369.json"
RCCD369_SHA256 = "9d05790a6a8e8cf070eb3a7986140d17f81f1c4d053e7564b3919120b092a82e"
CROSSWALK369_PATH = C2_P368 / "tfg_id_crosswalk369.jsonl"
CROSSWALK369_SHA256 = "91196abcc86cc6908f56d35260bdc47e1ea63564c2391ad82e23d049ef2ee4cb"

# Pinned production frozen real-PDB replay (`freeze02_3500`, VERDICT377 §二.1)
FREEZE02_DIR = C2_P362 / "freeze02_3500"
FREEZE02_SHA256SUMS_SHA = "35949c1ddd79f50765cae8778728018abca08556e36b046a0d29a5a209603283"
FREEZE02_SCHEDULE_SHA = "ee85a78e39bfe9a7556dc30302d010f415bce6ae7f5ea9067fea6d0933b57cda"
FREEZE02_SOURCE_SHA = "515e150b6fedb3e1e00a31c6ae362c205347d07be29b1f2558bf85e0dbcba985"
FREEZE02_FOLDS_SHA = "e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438"
FREEZE02_ORDER_SHA = "8e9b008ab03310150e556d0b779421e7bda8744423754fbf75d8bbdcb4a89f25"
FREEZE02_SORTED_SHA = "62e8d7537b6a3c7b5149495aefbf5b30bfd5325d68410cfe4407842cc2071da5"

# Legacy freeze01 (ONLY allowed under explicit --allow_legacy_freeze01_replay 1)
FREEZE01_DIR = C2_P348 / "freeze01"
FREEZE01_SHA256SUMS_SHA = "aa51f8339831f05657ed996eeb975071669dad54c56983cc84ad077da51f6bfb"
FREEZE01_SCHEDULE_SHA = "aad5281883ffc46abb5baa9258587fef302260eb7ffaf2aa30bf8daf904ece5b"
FREEZE01_ORDER_SHA = "22211a6592e21b6340f9e4bd97763142d9cd03e0078264141e23b68218cd4a84"

# Pinned RFM-v4 Full / OOF / W12 & RNet2 & W4/W5 anchors
DEFAULT_W12_BINDINGS_PATH = W12_DIR / "rfm_v4_full_stage2_bindings.json"
EXPECTED_W12_BINDINGS_SHA256 = "b8ccd1e40c4ffa7e71ae110082ba6480aeeaebad95cea996004395a43906a5bf"
EXPECTED_W12_CKPT_SHA256 = "8963fbd58a1bf85b599251c6547a579aab176f20323a4cd601d227329bfeb1b7"
FULL6107_BINDINGS_PATH = HUB / "nodeC_stage0/rfm_v4_full_export/bindings_full_6107.json"
EXPECTED_FULL6107_BINDINGS_SHA256 = "05a91abd4affdeb9031e277ae67e759d38c75f6366ee6b75a8c63667dc3a60d8"
OOF6107_BINDINGS_PATH = PHASE0 / "rfm_v4_oof_export/oof_v4_bindings_6107.json"
EXPECTED_OOF6107_BINDINGS_SHA256 = "687a35247cdc03ee08d000ba1c4d9c418c91ce8fb0d65db491bad55159daabb7"

EXPECTED_HOST_SHA256 = "e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611"
EXPECTED_STEP0_CONFIDENCE_HEAD_SHA256 = "ba90f7a937d6a670ec860908e9c91e4022d19a0aeed6c7e00e941f36c23743dd"
EXPECTED_RNET2_WEIGHT_SHA256 = "06b5b78b2fef3932ec459d32839b3aeef22c7e384373fbddc2ec608b296d6128"
EXPECTED_MSA357_SHA256 = "ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb"
EXPECTED_RFAM15_INDEX_SHA256 = "71b428907924a70d0a9a4884750ce78510f762ba1b30778f0c71f1378ab00cc8"
EXPECTED_W4_SHA256SUMS_SHA = "1bc52fcc94324443f3743f46f48e2511717fa1ca0aa4b1e1c646653a2ee80a1c"
EXPECTED_TIER1_INDEX_SHA256 = "6379bea774e9473b3ff7a66dda33b90d8ddda932864c005a26e1f0551eb843d5"
EXPECTED_W5_SHA256SUMS_SHA = "547c827c21be2807fdb65d5894374fb7161d36b65ed767bd9dc2a377f957b0af"

PINNED_RNET2_DIR_ANCHORS: Dict[str, Dict[str, str]] = {
    str((HUB / "nodeA/rnet2_cache_w0_46").resolve()): {
        "manifest_name": "rnet2_cache_manifest.json",
        "manifest_sha256": "8b8c7497e0c305fdd3e1cf6599e93884fd676d703ddfcdba4cb361640086c312",
        "sums_sha256": "8245e6f8fc36aa5e42d7ee31fed8c50eebbc49ff642ede8b4383466b59b6ff78",
    },
    str((PHASE0 / "rnet2_v4_union744").resolve()): {
        "manifest_name": "manifest.json",
        "manifest_sha256": "482028363d5cb002ae036edf38144f5467215923d352b389b41a528cdcfc1cc6",
        "sums_sha256": "9df1ce52cd18ad8d7009e8512ed9f2585ead94d661fa884acc5e9e65bf2bf266",
    },
    str((W4_DIR / "rnet2_s_only").resolve()): {
        "manifest_name": "manifest.json",
        "manifest_sha256": "4cbb10131bdaf97b47ed2acb0d53df8f32a19cf9089623c4f1c5a284dd4226cc",
    },
    str((W5_DIR / "tier1_tfg_hints_pack/rnet2_s_only_backfill").resolve()): {
        "manifest_name": "manifest.json",
        "manifest_sha256": "2c47ff7f999d517463847ae857dc07f4f6efb2a5b9d23a2e7f913963444eb02f",
    },
}

DEBUG_MARKER = "NON_PRODUCTION_DEBUG"
GLOBAL_CUTOFF_DATE = "2025-06-30"

OUTCOME_ACCEPT = "ACCEPT"
OUTCOME_REJECT = "REJECT"
OUTCOME_INELIGIBLE = "INELIGIBLE"
OUTCOME_ERROR = "ERROR"
VALID_OUTCOMES: frozenset = frozenset({OUTCOME_ACCEPT, OUTCOME_REJECT, OUTCOME_INELIGIBLE, OUTCOME_ERROR})

MANDATORY_PINS: Tuple[str, ...] = (
    "parent_ema_sha256",
    "host_sha256",
    "frozen_sha256",
    "confidence_head_sha256",
    "rfm_v4_full_bindings_sha256",
    "rnet2_manifest_sha256",
    "msa_manifest_sha256",
    "selector_policy",
    "tbm_policy",
    "sampler_policy_sha256",
    "query_manifest_sha256",
    "template_sha256",
    "code_sha256",
    "contract_sha256",
)

REQUIRED_CLI_DEFAULTS: Dict[str, Any] = {
    "allow_step0_debug": 0,
    "enable_tbm": 0,
    "rfam_allow_repaired_geom_gate": 0,
    "rfam_require_geom_gate": 1,
    "smoke_relax_rfam_gate": 0,
    "unsafe_debug_only": 0,
}

RFAM_POLICY: Dict[str, Any] = {
    **REQUIRED_CLI_DEFAULTS,
    "rfam_min_plddt": 70.0,
    "rfam_min_pw_lddt": 0.65,
}

RFAM_SELECTOR_POLICY = "ranking_scores_desc_then_draw_id_asc"
TFG_SELECTOR_POLICY = "guide_only_per_mode_then_draw_id_asc"
RFAM_NATIVE_TAG = "native_unrepaired_top1"
TFG_NATIVE_TAG = "guided_unrepaired_top1"
SAMPLING_PROTOCOL = "same_trunk_multidraw"

ALL_TIER1_MODALITIES: Tuple[str, ...] = (
    "chemical_probing_multiconf_diff2d",
    "multiconf_bimodal_pr_ensemble_w2",
    "chemical_probing_1d_shape",
    "chemical_probing_1d_dual_2a3_dms",
    "chemical_probing_1d_dms",
    "chemical_probing_1d_single_archii",
    "chemical_probing_1d_rdat",
)
MULTICONF_MODALITIES: frozenset = frozenset({
    "chemical_probing_multiconf_diff2d",
    "multiconf_bimodal_pr_ensemble_w2",
})
INELIGIBLE_DEFAULT_MODALITIES: frozenset = frozenset({
    "chemical_probing_1d_rdat",
})

FORBIDDEN_SOURCE_RE = re.compile(
    r"(?:^|[^a-z0-9])(r09|sharc|tb[_-]?seq|mc[_-]?blindtest|sealed71|lockbox|d[_-]?2025h2|2025h2|e[_-]?2026|rfam[\s_-]*15\.?1)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_CCD_CACHE: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# §0: Explicit Validators (ZERO `assert`, 100% `python -O` resilient) & Strict JSON
# ---------------------------------------------------------------------------

def check(cond: bool, msg: str, exc_cls: type = ValueError) -> None:
    if not cond:
        raise exc_cls(msg)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing file for SHA-256: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def require_hex64(val: Any, *, name: str = "sha256", reject_monotone: bool = False) -> str:
    check(isinstance(val, str) and bool(HEX64_RE.fullmatch(val)), f"Invalid 64-hex {name}: {val!r}")
    if reject_monotone:
        check(len(set(val)) > 1, f"Monotone placeholder 64-hex rejected for {name}: {val!r}")
    return val


def read_verified_bytes(path: Path, expected_sha256: str, *, label: str = "") -> bytes:
    """Verify full file digest BEFORE parsing — returns exact verified bytes."""
    exp = require_hex64(expected_sha256, name=f"expected_sha256({label or Path(path).name})")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing required verified file ({label or p.name}): {p}")
    raw = p.read_bytes()
    actual = sha256_bytes(raw)
    if actual != exp:
        raise ValueError(
            f"SHA-256 mismatch ({label or p.name}) on {p}: actual={actual} != expected={exp}"
        )
    return raw


def parse_sha256sums_bytes(raw: bytes) -> Dict[str, str]:
    """Parse standard GNU `sha256sum` file into `{relpath: hex64}`, rejecting duplicates/malformed lines."""
    out: Dict[str, str] = {}
    for ln in raw.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        check(len(ln) >= 67 and ln[64:66] in ("  ", " *"), f"Malformed SHA256SUMS line: {ln[:80]!r}")
        dg = require_hex64(ln[:64], name="SHA256SUMS digest")
        rel = ln[66:].strip()
        if rel.startswith("./"):
            rel = rel[2:]
        check(bool(rel) and rel not in out, f"Duplicate or empty path in SHA256SUMS: {rel!r}")
        out[rel] = dg
    check(len(out) > 0, "Empty SHA256SUMS file")
    return out


def validate_external_digest_map(
    paths: Sequence[Path],
    expected_shas: Optional[Mapping[str, str]],
    *,
    label: str = "manifest",
) -> Dict[str, str]:
    """Enforce exact 1-to-1 key equality between requested paths and external SHA map (NO partial map fallback!)."""
    check(len(paths) > 0, f"Empty path list for {label}")
    check(
        isinstance(expected_shas, Mapping) and len(expected_shas) > 0,
        f"HARD BLOCK (§0/§三): Complete external SHA-256 map is REQUIRED for {label} (missing/empty map rejected!)",
    )
    resolved_paths: List[str] = []
    seen_p: Set[str] = set()
    for p in paths:
        rp = str(Path(p).resolve())
        check(rp not in seen_p, f"Duplicate path in {label}: {rp}")
        seen_p.add(rp)
        resolved_paths.append(rp)

    norm_map: Dict[str, str] = {}
    for k, v in expected_shas.items():
        rk = str(Path(k).resolve())
        check(rk not in norm_map, f"Duplicate resolved key in external SHA map ({label}): {rk}")
        norm_map[rk] = require_hex64(v, name=f"{label}_sha[{k}]")

    if set(norm_map.keys()) != set(resolved_paths):
        missing = sorted(set(resolved_paths) - set(norm_map.keys()))
        extra = sorted(set(norm_map.keys()) - set(resolved_paths))
        raise ValueError(
            f"HARD BLOCK (§0/§三): External SHA map key mismatch for {label}: missing={missing}, extra={extra}"
        )
    return norm_map


def _no_dup_pairs_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Strict JSON violation: duplicate key {k!r}")
        out[k] = v
    return out


def _reject_nonfinite_const(token: str) -> Any:
    raise ValueError(f"Strict JSON violation: non-finite constant {token!r}")


def _parse_finite_float(token: str) -> float:
    """Fix VERDICT377 §四.5: reject overflow float literals such as `1e400` / `-1e400` that parse to `inf`!"""
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"Strict JSON violation: non-finite float literal overflow {token!r}")
    return val


def strict_json_loads(raw: bytes | str) -> Any:
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    return json.loads(
        text,
        object_pairs_hook=_no_dup_pairs_hook,
        parse_constant=_reject_nonfinite_const,
        parse_float=_parse_finite_float,
    )


def strict_json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return json.dumps(obj, indent=indent, sort_keys=True, ensure_ascii=False, allow_nan=False)


def canonical_json_sha256(obj: Any) -> str:
    return sha256_bytes(strict_json_dumps(obj).encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = (strict_json_dumps(obj, indent=2) + "\n").encode("utf-8")
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return sha256_bytes(raw)


def atomic_write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [(strict_json_dumps(r) + "\n").encode("utf-8") for r in rows]
    payload = b"".join(lines)
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return sha256_bytes(payload)


def require_real(x: Any, lo: float = -math.inf, hi: float = math.inf, *, name: str = "numeric") -> float:
    check(
        type(x) in (int, float, np.float32, np.float64) and math.isfinite(float(x)) and lo <= float(x) <= hi,
        f"Invalid {name}: {x!r} (expected finite real in [{lo}, {hi}])",
    )
    return float(x)


def require_bool(x: Any, *, name: str = "bool") -> bool:
    check(type(x) is bool, f"Invalid {name}: {x!r} (expected strict Python bool)")
    return x


def require_int(x: Any, *, lo: Optional[int] = None, hi: Optional[int] = None, name: str = "int") -> int:
    check(
        isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)),
        f"Invalid {name}: {x!r} (expected strict integer)",
    )
    v = int(x)
    if lo is not None:
        check(v >= lo, f"Invalid {name}: {v} < {lo}")
    if hi is not None:
        check(v <= hi, f"Invalid {name}: {v} > {hi}")
    return v


def require_valid_cutoff_date(release_date: Any, *, ctx: str = "") -> str:
    check(isinstance(release_date, str) and bool(ISO_DATE_RE.match(release_date)), f"Invalid ISO date ({ctx}): {release_date!r}")
    y, m, d = map(int, release_date.split("-"))
    _dt.date(y, m, d)
    check(release_date <= GLOBAL_CUTOFF_DATE, f"Cutoff violation ({ctx}): {release_date} > {GLOBAL_CUTOFF_DATE}")
    return release_date


def assert_no_forbidden_source(text: str, *, context: str = "") -> None:
    m = FORBIDDEN_SOURCE_RE.search(str(text or ""))
    if m is not None:
        raise ValueError(f"FORBIDDEN_SOURCE_GUARD ({context}): matched '{m.group(0)}' in '{text}'")


def sha256_seq_rna(seq: str) -> str:
    return hashlib.sha256(str(seq).strip().upper().replace("T", "U").encode("utf-8")).hexdigest()


def check_canonical_rna_eligibility(
    seqs: Sequence[str],
    *,
    min_len: int = 30,
    max_len: int = 1500,
) -> Tuple[bool, Optional[str]]:
    if not seqs:
        return False, "empty_sequences"
    norm = [str(s).strip().upper() for s in seqs]
    tot_l = sum(len(s) for s in norm)
    if tot_l < min_len or tot_l > max_len:
        return False, f"length_out_of_range_{min_len}_{max_len}(L={tot_l})"
    for idx, s in enumerate(norm):
        if len(s) == 0:
            return False, f"empty_chain_{idx}"
        bad = sorted(set(s) - {"A", "C", "G", "U"})
        if bad:
            return False, f"non_canonical_acgu_bases(chain={idx},bad={''.join(bad)})"
    return True, None


def compute_rfm_layout_len(chain_lengths: Sequence[int]) -> int:
    lens = [require_int(l, lo=1, name="chain_length") for l in chain_lengths]
    check(len(lens) >= 1, "Empty chain_lengths")
    return sum(lens) + 8 * (len(lens) - 1)


def classify_rfm_route_and_view(chain_lengths: Sequence[int]) -> Tuple[str, str, int]:
    layout_len = compute_rfm_layout_len(chain_lengths)
    if layout_len <= 1024:
        return "full", "full", layout_len
    if layout_len <= 1500:
        return "full", "window_1024_512_right", layout_len
    return "OFF", "OFF", layout_len


def verify_tbm_approval_artifact(
    approval_json: Optional[Path],
    expected_sha256: Optional[str],
) -> Dict[str, Any]:
    """External TBM authorization verifier (`VERDICT377 §二.2`): TBM is locked OFF unless signed approval verified."""
    check(
        approval_json is not None and bool(str(approval_json).strip()) and bool(str(expected_sha256 or "").strip()),
        "HARD BLOCK (§二.2): TBM is locked OFF in main comparison; enabling TBM requires signed --tbm_approval_json and --expected_tbm_approval_sha256!",
        RuntimeError,
    )
    raw = read_verified_bytes(Path(approval_json), str(expected_sha256).strip(), label="tbm_approval_json")
    doc = strict_json_loads(raw)
    check(isinstance(doc, Mapping) and doc.get("tbm_authorized") is True, "TBM approval artifact does not set tbm_authorized=True", RuntimeError)
    acc_dir = str(doc.get("tbm_accepted_dir", "")).strip()
    check(bool(acc_dir), "TBM approval missing tbm_accepted_dir", ValueError)
    check(
        "freeze01/tbm/accepted" not in acc_dir.replace("\\", "/"),
        f"HARD BLOCK (§二.2): Legacy freeze01/tbm/accepted is forbidden in production TBM approval: {acc_dir}",
        RuntimeError,
    )
    require_hex64(doc.get("tbm_build_id"), name="tbm_build_id")
    require_hex64(doc.get("tbm_catalog_sha256"), name="tbm_catalog_sha256")
    require_hex64(doc.get("tbm_bridge_weights_sha256"), name="tbm_bridge_weights_sha256")
    return dict(doc)


def verify_a3m_bytes_and_query(
    raw: bytes,
    expected_seq: str,
    *,
    label: str = "a3m",
) -> Dict[str, Any]:
    """Parse already-verified A3M bytes and enforce query-sequence exact match (after gap/lowercase normalization)."""
    check(len(raw) > 0, f"Empty A3M file: {label}")
    lines = raw.decode("utf-8").splitlines()
    seqs: List[str] = []
    cur: List[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur:
                seqs.append("".join(cur))
                cur = []
        else:
            cur.append(s)
    if cur:
        seqs.append("".join(cur))
    check(len(seqs) >= 1, f"No sequences parsed in A3M: {label}")
    q_norm = "".join(ch for ch in seqs[0] if not ch.islower() and ch != "-").upper().replace("T", "U")
    exp_norm = str(expected_seq).strip().upper().replace("T", "U")
    check(q_norm == exp_norm, f"A3M query sequence mismatch on {label}: got_len={len(q_norm)} vs exp_len={len(exp_norm)}")
    return {
        "a3m_sha256": sha256_bytes(raw),
        "n_raw_a3m_seqs": len(seqs),
        "is_query_only": len(seqs) == 1,
        "query_seq_sha256": sha256_seq_rna(q_norm),
    }


# ---------------------------------------------------------------------------
# §1: S2-FIX-1 Exact Native Gate, Per-Atom Binary64 pLDDT, Canonical Bytes, Weights
# ---------------------------------------------------------------------------

def gate_defaults() -> Dict[str, Any]:
    return dict(RFAM_POLICY)


def gate(pl: Any, pw: Any, sup: Any, geom: Any) -> bool:
    p = require_real(pl, 0.0, 100.0, name="rna_mean_plddt_raw")
    w = require_real(pw, 0.0, 1.0, name="sym_pairwise_c1_lddt_mean_raw")
    u = require_real(sup, 0.0, 1.0, name="top1_support_sym_lddt_mean_raw")
    g = require_bool(geom, name="native_geom_hard_ok")
    return bool(p >= 70.0 and w >= 0.65 and u >= 0.65 and g)


def evaluate_rfam_gates_exact(
    *,
    plddt_raw: Any,
    sym_pairwise_c1_lddt_mean_raw: Any,
    top1_support_sym_lddt_mean_raw: Any,
    native_geom_hard_ok: Any,
) -> Dict[str, Any]:
    reasons: List[str] = []
    g1 = g2 = g3 = g4 = False
    try:
        p_v = require_real(plddt_raw, 0.0, 100.0, name="rna_mean_plddt_raw")
        g1 = p_v >= 70.0
        if not g1:
            reasons.append(f"rna_mean_plddt_raw_below_70({p_v.hex()})")
    except ValueError as e:
        reasons.append(f"invalid_plddt({e})")
    try:
        w_v = require_real(sym_pairwise_c1_lddt_mean_raw, 0.0, 1.0, name="sym_pairwise_c1_lddt_mean_raw")
        g2 = w_v >= 0.65
        if not g2:
            reasons.append(f"sym_pairwise_c1_lddt_mean_raw_below_065({w_v.hex()})")
    except ValueError as e:
        reasons.append(f"invalid_sym_pairwise({e})")
    try:
        u_v = require_real(top1_support_sym_lddt_mean_raw, 0.0, 1.0, name="top1_support_sym_lddt_mean_raw")
        g3 = u_v >= 0.65
        if not g3:
            reasons.append(f"top1_support_sym_lddt_mean_raw_below_065({u_v.hex()})")
    except ValueError as e:
        reasons.append(f"invalid_top1_support({e})")
    try:
        g4 = require_bool(native_geom_hard_ok, name="native_geom_hard_ok")
        if not g4:
            reasons.append("native_abs_geom_hard_gate_failed")
    except ValueError as e:
        reasons.append(f"invalid_geom_flag({e})")

    acc = bool(g1 and g2 and g3 and g4)
    return {
        "g1_plddt_ge_70": g1,
        "g2_sym_pairwise_ge_065": g2,
        "g3_top1_support_ge_065": g3,
        "g4_native_abs_geom_ok": g4,
        "full_teacher_accept": acc,
        "rejection_reasons": reasons,
    }


def teacher_accept(
    *,
    plddt: Any,
    pw: Any,
    top1_pw: Any,
    nat_geom_ok: Any,
    rep_geom_ok: Any,
    declared_accept: Any,
    native_top1: Any,
    package_matches: Any,
    policy: Mapping[str, Any],
) -> bool:
    if not isinstance(policy, Mapping) or dict(policy) != RFAM_POLICY:
        return False
    for flag_val in (nat_geom_ok, declared_accept, native_top1, package_matches):
        if type(flag_val) is not bool:
            return False
    try:
        g = gate(plddt, pw, top1_pw, nat_geom_ok)
    except ValueError:
        return False
    return bool(g and declared_accept is True and native_top1 is True and package_matches is True)


def tfg_accept(
    *,
    status: Any,
    raw_ok: Any,
    export_ok: Any,
    package_matches: Any,
    hpolish: Any,
    pure_repair: Any,
    paired_modes_complete: Any,
) -> bool:
    return bool(
        status == TFG_NATIVE_TAG
        and hpolish is False
        and pure_repair is False
        and raw_ok is True
        and export_ok is True
        and package_matches is True
        and paired_modes_complete is True
    )


def compute_rna_mean_plddt_raw_from_atom_probs(
    atom_plddt_01_fp32: np.ndarray,
    is_rna_atom_mask: np.ndarray,
    *,
    require_all_atoms: bool = False,
) -> Tuple[float, str, int]:
    arr = np.asarray(atom_plddt_01_fp32)
    mask = np.asarray(is_rna_atom_mask, dtype=bool)
    check(arr.ndim == 1 and mask.ndim == 1 and len(arr) == len(mask), "atom pLDDT / RNA mask shape mismatch")
    check(arr.dtype.kind == "f" and arr.dtype.itemsize >= 4, f"Expected float32/float64 pLDDT, got {arr.dtype}")
    if require_all_atoms:
        check(bool(mask.all()), "Rfam requires RNA mask to cover 100% of input heavy atoms")
    n_rna = int(mask.sum())
    check(n_rna > 0, "Empty RNA heavy-atom mask for pLDDT")
    sub = arr[mask]
    check(bool(np.isfinite(sub).all()), "Non-finite per-atom pLDDT value")
    vals64 = [float(v) * 100.0 for v in sub.tolist()]
    for v in vals64:
        check(0.0 <= v <= 100.0 and math.isfinite(v), f"Per-atom pLDDT out of [0, 100]: {v}")
    mean_raw = math.fsum(vals64) / float(n_rna)
    check(0.0 <= mean_raw <= 100.0 and math.isfinite(mean_raw), f"Mean pLDDT out of domain: {mean_raw}")
    return mean_raw, mean_raw.hex(), n_rna


def canonical_f32_le_bytes(xyz: np.ndarray) -> bytes:
    arr = np.asarray(xyz)
    check(arr.ndim == 2 and arr.shape[1] == 3 and arr.dtype.kind == "f", f"Bad coord array: {arr.shape} {arr.dtype}")
    check(bool(np.isfinite(arr).all()), "Non-finite coordinates in canonical_f32_le_bytes")
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def compute_conf_weight_raw(plddt_raw: float, sym_pw_raw: float) -> float:
    p = require_real(plddt_raw, 0.0, 100.0, name="plddt_raw")
    w = require_real(sym_pw_raw, 0.0, 1.0, name="sym_pw_raw")
    raw = 0.5 * (p / 100.0) + 0.5 * w
    return float(min(1.0, max(0.5, raw)))


def compute_step_loss_multipliers(
    slot_source_weights: Sequence[float],
    slot_conf_weights: Sequence[float],
    *,
    world_size: int = 2,
) -> List[float]:
    """Single authoritative 0-ULP multiplier primitive shared by Scheduler AND Trainer (`VERDICT377 §四.3`)."""
    ws = require_int(world_size, lo=1, name="world_size")
    check(len(slot_source_weights) == len(slot_conf_weights) and len(slot_source_weights) > 0, "Empty/mismatched step weights")
    prod = []
    for sw, cw in zip(slot_source_weights, slot_conf_weights):
        s_f = require_real(sw, 0.0, math.inf, name="source_weight")
        c_f = require_real(cw, 0.0, math.inf, name="conf_weight")
        w_i = s_f * c_f
        check(w_i > 0.0 and math.isfinite(w_i), f"Non-positive slot weight: {w_i}")
        prod.append(w_i)
    denom = math.fsum(prod)
    check(denom > 0.0 and math.isfinite(denom), f"Invalid step weight sum: {denom}")
    out = [float(ws) * w_i / denom for w_i in prod]
    check(all(m > 0.0 and math.isfinite(m) for m in out), "Non-finite step multiplier")
    return out


# ---------------------------------------------------------------------------
# §2: S2-FIX-2 Strict C1' Anchors, Strict <30 A lDDT, Exact Bidirectional Consensus
# ---------------------------------------------------------------------------

def extract_strict_c1_indices(atom_array: Any, token_array: Any) -> np.ndarray:
    names = [str(n).strip() for n in atom_array.atom_name]
    is_rna_atom = np.asarray(atom_array.is_rna, dtype=bool)
    c1_indices: List[int] = []
    for tok_i in range(len(token_array)):
        atom_idxs = token_array[tok_i].atom_indices
        rna_in_tok = [int(a) for a in atom_idxs if is_rna_atom[int(a)]]
        if not rna_in_tok:
            continue
        c1_hits = [a for a in rna_in_tok if names[a] == "C1'"]
        check(
            len(c1_hits) == 1,
            f"CONTRACT369 §2 HARD BLOCK: RNA token {tok_i} has {len(c1_hits)} C1' atoms (expected exactly 1; centre-atom fallback forbidden!)",
        )
        c1_indices.append(c1_hits[0])
    check(len(c1_indices) >= 2 and len(set(c1_indices)) == len(c1_indices), f"Invalid C1' anchor set: n={len(c1_indices)}")
    return np.asarray(c1_indices, dtype=np.int64)


def lddt(pred: np.ndarray, ref: np.ndarray) -> float:
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    check(
        a.shape == b.shape and a.ndim == 2 and a.shape[1] == 3 and len(a) >= 2
        and bool(np.isfinite(a).all()) and bool(np.isfinite(b).all()),
        "C1 axes",
    )
    L = int(len(a))
    if L <= 1024:
        z = cdist(b, b)
        dif = np.abs(cdist(a, a) - z)
        check(bool(np.isfinite(z).all()) and bool(np.isfinite(dif).all()), "distance")
        avail = z < 30.0
        np.fill_diagonal(avail, False)
        n = avail.sum(1)
        ok = n > 0
        check(bool(ok.any()), "no valid C1 neighborhoods")
        hits = sum(((dif < t) & avail).sum(1) for t in (0.5, 1.0, 2.0, 4.0))
        return math.fsum((hits[ok] / (4.0 * n[ok])).tolist()) / int(ok.sum())

    tree = cKDTree(b)
    nbrs = tree.query_ball_point(b, r=30.0)
    per_res: List[float] = []
    for i in range(L):
        js = [j for j in nbrs[i] if j != i]
        if not js:
            continue
        js_arr = np.asarray(js, dtype=np.int64)
        d_ref = np.linalg.norm(b[js_arr] - b[i], axis=-1)
        strict_mask = d_ref < 30.0
        if not bool(strict_mask.any()):
            continue
        js_s = js_arr[strict_mask]
        d_ref_s = d_ref[strict_mask]
        d_pred_s = np.linalg.norm(a[js_s] - a[i], axis=-1)
        dif_s = np.abs(d_pred_s - d_ref_s)
        check(bool(np.isfinite(d_ref_s).all()) and bool(np.isfinite(dif_s).all()), "distance")
        hits_i = sum(int((dif_s < t).sum()) for t in (0.5, 1.0, 2.0, 4.0))
        per_res.append(float(hits_i) / float(4 * len(js_s)))
    check(len(per_res) > 0, "no valid C1 neighborhoods")
    return math.fsum(per_res) / float(len(per_res))


def _fsum_sorted_mean(vals: Sequence[float]) -> float:
    return math.fsum(sorted(float(v) for v in vals)) / float(len(vals))


def consensus(
    points: Sequence[np.ndarray],
    ranking: Sequence[Any],
    ids: Sequence[Any],
    tm: Callable[[np.ndarray, np.ndarray], Any],
) -> Dict[str, Any]:
    check(
        len(ids) == len(points) == len(ranking) == 4
        and all(type(t) is int for t in ids)
        and sorted(ids) == [0, 1, 2, 3],
        "fixed draw IDs",
    )
    ranks = [require_real(v, name="ranking_score") for v in ranking]
    sel = min(range(4), key=lambda i: (-ranks[i], ids[i]))
    ordered_idx = sorted(range(4), key=lambda i: ids[i])

    pairs: List[Dict[str, Any]] = []
    for i, j in itertools.combinations(ordered_idx, 2):
        aa, bb = points[i], points[j]
        a = lddt(aa, bb)
        b = lddt(bb, aa)
        c = require_real(tm(aa, bb), 0.0, 1.0, name="tm_ij")
        d = require_real(tm(bb, aa), 0.0, 1.0, name="tm_ji")
        pairs.append({
            "i": ids[i],
            "j": ids[j],
            "forward": a,
            "reverse": b,
            "sym": 0.5 * (a + b),
            "tm_ij": c,
            "tm_ji": d,
            "sym_tm": 0.5 * (c + d),
        })

    chosen = ids[sel]
    sym_pw = _fsum_sorted_mean([u["sym"] for u in pairs])
    top1_sup = _fsum_sorted_mean([u["sym"] for u in pairs if chosen in (u["i"], u["j"])])
    sym_tm = _fsum_sorted_mean([u["sym_tm"] for u in pairs])
    per_draw_sup = {
        str(did): _fsum_sorted_mean([u["sym"] for u in pairs if did in (u["i"], u["j"])])
        for did in range(4)
    }

    return {
        "consistency_protocol": SAMPLING_PROTOCOL,
        "selector_policy": RFAM_SELECTOR_POLICY,
        "top1_draw_id": chosen,
        "top1_storage_idx": sel,
        "n_pairs": 6,
        "pairs": pairs,
        "sym_pairwise_c1_lddt_mean_raw": sym_pw,
        "sym_pairwise_c1_lddt_mean_hex": sym_pw.hex(),
        "top1_support_sym_lddt_mean_raw": top1_sup,
        "top1_support_sym_lddt_mean_hex": top1_sup.hex(),
        "sym_pairwise_rna_tm_mean_raw": sym_tm,
        "sym_pairwise_rna_tm_mean_hex": sym_tm.hex(),
        "per_draw_support_sym_lddt_raw": per_draw_sup,
        "sym_pairwise_c1_lddt_mean_display": round(sym_pw, 5),
        "top1_support_sym_lddt_mean_display": round(top1_sup, 5),
        "sym_pairwise_rna_tm_mean_display": round(sym_tm, 5),
    }


# ---------------------------------------------------------------------------
# §3: S2-FIX-3 Exact `RCCD369.json` Absolute Geometry Audit + Element/Bond Preservation
# ---------------------------------------------------------------------------

def load_rccd369() -> Dict[str, Any]:
    global _CCD_CACHE
    if _CCD_CACHE is None:
        raw = read_verified_bytes(RCCD369_PATH, RCCD369_SHA256, label="RCCD369.json")
        _CCD_CACHE = strict_json_loads(raw)["res"]
    return _CCD_CACHE


def expected_canonical_rna_element(atom_name: str) -> str:
    an = str(atom_name).strip().upper()
    check(len(an) >= 1 and an[0] in ("C", "N", "O", "P"), f"Non-canonical RNA heavy atom name: {atom_name!r}")
    return an[0]


def validate_rna_atom_elements(
    atom_keys: Sequence[Tuple[int, int, str, str]],
    elements: Sequence[str],
) -> None:
    check(len(elements) == len(atom_keys), f"Element length mismatch: {len(elements)} != {len(atom_keys)}")
    for idx, (ak, el) in enumerate(zip(atom_keys, elements)):
        got_el = str(el).strip().upper()
        exp_el = expected_canonical_rna_element(ak[3])
        if got_el != exp_el:
            raise ValueError(
                f"HARD BLOCK (§四.5): Atom element mismatch at idx={idx} key={ak}: got element={got_el!r} != expected={exp_el!r}"
            )


def _chiral_triple_product(x: np.ndarray, t: np.ndarray) -> float:
    u, v, w = x[t[1:]] - x[t[0]]
    return float(np.dot(u, np.cross(v, w)))


def native_abs_geom_audit(
    xyz: np.ndarray,
    seqs: Sequence[str],
    atom_keys: Sequence[Tuple[int, int, str, str]],
    bonds: Sequence[Sequence[int]],
    *,
    elements: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    ccd = load_rccd369()
    x = np.asarray(xyz)
    check(not isinstance(seqs, str), "seqs must be a sequence of per-chain strings")
    seqs_list = list(seqs)
    K = len(seqs_list)
    L = sum(len(s) for s in seqs_list)
    check(K > 0 and all(isinstance(s, str) and len(s) > 0 and not (set(s) - set("ACGU")) for s in seqs_list), "unsupported sequence")
    check(
        x.ndim == 2 and x.shape == (len(atom_keys), 3) and x.dtype.kind == "f" and x.dtype.itemsize >= 4
        and bool(np.isfinite(x).all()),
        "xyz",
    )
    if elements is not None:
        validate_rna_atom_elements(atom_keys, elements)
    x64 = x.astype(np.float64, copy=False)

    loc: Dict[Tuple[int, int, str, str], int] = {}
    for idx, k in enumerate(atom_keys):
        kt = (require_int(k[0], lo=0, name="asym_id"), require_int(k[1], lo=1, name="res_id"), str(k[2]), str(k[3]))
        if kt in loc:
            raise ValueError(f"duplicate atom: {kt}")
        loc[kt] = idx
    check(len(loc) == len(x64), "duplicate atom")

    expected: Set[Tuple[int, int, str, str]] = set()
    ch: List[Tuple[np.ndarray, float, str]] = []
    intra: Dict[Tuple[int, int], float] = {}
    intra_names: Dict[Tuple[int, int], Tuple[int, int, str, str, str]] = {}
    limits: Dict[Tuple[int, int], float] = {}
    inter: Set[Tuple[int, int]] = set()

    for a, s in enumerate(seqs_list):
        for r, b in enumerate(s, 1):
            ref = ccd[b]
            names = set(ref["ideal"]) - ({"OP3"} if r > 1 else set())
            keys = {n: (a, r, b, n) for n in names}
            expected.update(keys.values())
            check(all(kv in loc for kv in keys.values()), f"missing atom at chain={a} res={r} base={b}")
            tab = {n: loc[keys[n]] for n in names}
            for cname, y in ref["centers"].items():
                ch.append((
                    np.asarray([tab[cname]] + [tab[u] for u in y["neighbors"]], dtype=np.int64),
                    float(y["triple_product_A3"]),
                    f"{a}/{r}/{b}/{cname}",
                ))
            for i_n, j_n, d_ref in ref["edges_A"]:
                if i_n in names and j_n in names:
                    u_i, v_i = tab[i_n], tab[j_n]
                    ed = (u_i, v_i) if u_i < v_i else (v_i, u_i)
                    intra[ed] = float(d_ref)
                    intra_names[ed] = (a, r, b, i_n, j_n)
                    is_p_op = (i_n in ("OP1", "OP2", "OP3") and j_n == "P") or (j_n in ("OP1", "OP2", "OP3") and i_n == "P")
                    limits[ed] = 0.20 if is_p_op else 0.15
            if r > 1:
                u_o3 = loc[(a, r - 1, s[r - 2], "O3'")]
                v_p = tab["P"]
                inter.add((u_o3, v_p) if u_o3 < v_p else (v_p, u_o3))

    check(expected == set(loc.keys()), "extra atom")
    check(len(ch) == 4 * L and len(inter) == L - K, "coverage")

    seen: Set[Tuple[int, int]] = set()
    adj: List[Set[int]] = [set() for _ in range(len(x64))]
    for pair in bonds:
        check(len(pair) == 2, "bond entry length")
        i = require_int(pair[0], lo=0, hi=len(x64) - 1, name="bond_i")
        j = require_int(pair[1], lo=0, hi=len(x64) - 1, name="bond_j")
        check(i != j, "self-loop bond")
        ed = (i, j) if i < j else (j, i)
        check(ed not in seen, "duplicate bond")
        seen.add(ed)
        adj[i].add(j)
        adj[j].add(i)
    check(seen == (set(intra.keys()) | inter), "bond set mismatch")

    signed = np.asarray([_chiral_triple_product(x64, t) / v for t, v, _ in ch], dtype=np.float64)
    intra_items = list(intra.items())
    err = np.asarray([abs(math.dist(x64[i], x64[j]) - d_ref) for (i, j), d_ref in intra_items], dtype=np.float64)
    lim_arr = np.asarray([limits[ed] for ed, _ in intra_items], dtype=np.float64)
    d_o3p = np.asarray([math.dist(x64[i], x64[j]) for i, j in sorted(inter)], dtype=np.float64)
    check(
        bool(np.isfinite(signed).all()) and bool(np.isfinite(err).all()) and bool(np.isfinite(d_o3p).all()),
        "non-finite derived geometry metric",
    )

    bad_wide = int(((d_o3p < 1.45) | (d_o3p > 1.78)).sum()) if len(d_o3p) else 0
    bad_tight = int(((d_o3p < 1.52) | (d_o3p > 1.70)).sum()) if len(d_o3p) else 0

    nb = 0
    legacy_nonadj = 0
    for i_u, j_u in cKDTree(x64).query_pairs(2.0, output_type="ndarray"):
        i_i, j_i = int(i_u), int(j_u)
        if j_i in adj[i_i] or (adj[i_i] & adj[j_i]):
            continue
        if math.dist(x64[i_i], x64[j_i]) >= 2.0:
            continue
        nb += 1
        ak, bk = atom_keys[i_i], atom_keys[j_i]
        if int(ak[0]) != int(bk[0]) or abs(int(ak[1]) - int(bk[1])) > 1:
            legacy_nonadj += 1

    chiral_bad = int((signed < 0.5).sum())
    n_flipped = int((signed < 0.0).sum())
    n_near_zero = int((np.abs(signed) < 0.05).sum())
    n_low_ratio = int(((signed >= 0.0) & (signed < 0.5)).sum())
    non_o3p_bad = int((err > lim_arr).sum())
    over015 = int((err > 0.15).sum())
    worst_idx = int(np.argmax(err)) if len(err) else -1
    worst_bond = None
    if worst_idx >= 0:
        ca, cr, cb, an1, an2 = intra_names[intra_items[worst_idx][0]]
        worst_bond = f"{ca}/{cr}/{cb}:{an1}-{an2}"

    min_ratio = float(signed.min())
    max_err = float(err.max())
    passes_hard = bool(chiral_bad == 0 and non_o3p_bad == 0 and bad_wide == 0 and nb == 0)

    return {
        "audit_mode": "rccd369_absolute_v1",
        "ccd_sha256": RCCD369_SHA256,
        "coverage_ok": True,
        "finite_ok": True,
        "atoms": int(len(x64)),
        "nt": int(L),
        "chains": int(K),
        "ncenters": int(len(ch)),
        "n_flipped": n_flipped,
        "chiral_flips": n_flipped,
        "n_near_zero": n_near_zero,
        "n_low_ratio_pos": n_low_ratio,
        "chiral_bad": chiral_bad,
        "min_signed_ratio": min_ratio,
        "min_signed_ratio_hex": min_ratio.hex(),
        "non_o3p_total": int(len(err)),
        "over015": over015,
        "non_o3p_max_abs_A": max_err,
        "non_o3p_max_abs_A_hex": max_err.hex(),
        "worst_non_o3p_bond": worst_bond,
        "non_o3p_bad": non_o3p_bad,
        "bad_non_o3p": non_o3p_bad,
        "o3p_total": int(len(d_o3p)),
        "o3p_bad_145_178": bad_wide,
        "o3p_bad_152_170": bad_tight,
        "nb_clash_20": nb,
        "nonadjacent_clash_20": legacy_nonadj,
        "passes_hard_gate": passes_hard,
        "passes_tight_o3p_152_170": bool(bad_tight == 0),
    }


def extract_atom_topology_with_elements(
    atom_array: Any,
) -> Tuple[List[Tuple[int, int, str, str]], List[Tuple[int, int]], List[str]]:
    """Fix VERDICT377 §四.5: preserve real atom elements AND raw covalent bond multiplicity (ZERO silent dedup!)."""
    A = int(len(atom_array))
    asym_raw = np.asarray(atom_array.asym_id_int, dtype=np.int64)
    res_ids = np.asarray(atom_array.res_id, dtype=np.int64)
    res_names = atom_array.res_name
    atom_names = atom_array.atom_name
    el_raw = getattr(atom_array, "element", None)
    check(el_raw is not None and len(el_raw) == A, f"HARD BLOCK (§四.5): AtomArray missing valid element annotation (A={A})")

    asym_map: Dict[int, int] = {}
    atom_keys: List[Tuple[int, int, str, str]] = []
    elements: List[str] = []
    for i in range(A):
        aid_orig = int(asym_raw[i])
        if aid_orig not in asym_map:
            asym_map[aid_orig] = len(asym_map)
        ak = (asym_map[aid_orig], int(res_ids[i]), str(res_names[i]).strip().upper(), str(atom_names[i]).strip())
        el = str(el_raw[i]).strip().upper()
        atom_keys.append(ak)
        elements.append(el)

    validate_rna_atom_elements(atom_keys, elements)

    bonds_raw = getattr(atom_array, "bonds", None)
    check(bonds_raw is not None, "AtomArray missing covalent bond graph")
    arr_b = bonds_raw.as_array()
    # Preserve raw covalent bond multiplicity & reject duplicates explicitly (NEVER silently deduplicate!)
    bonds_out: List[Tuple[int, int]] = []
    seen_undirected: Set[Tuple[int, int]] = set()
    for row in arr_b:
        u, v = int(row[0]), int(row[1])
        ed = (u, v) if u < v else (v, u)
        check(ed not in seen_undirected, f"HARD BLOCK (§四.5): Duplicate covalent bond edge ({u}, {v}) in AtomArray!")
        seen_undirected.add(ed)
        bonds_out.append((u, v))
    return atom_keys, bonds_out, elements


def extract_atom_keys_and_bonds_from_atom_array(
    atom_array: Any,
) -> Tuple[List[Tuple[int, int, str, str]], List[Tuple[int, int]]]:
    """Compatibility wrapper enforcing BOTH real element validation AND duplicate-bond detection."""
    atom_keys, bonds_out, _elements = extract_atom_topology_with_elements(atom_array)
    return atom_keys, bonds_out


def pack_atom_topology_for_npz(atom_array: Any) -> Dict[str, np.ndarray]:
    """Serialize verified input-only topology (keys + elements + raw bonds) into NPZ so even REJECT draws are auditable!"""
    atom_keys, bonds_out, elements = extract_atom_topology_with_elements(atom_array)
    return {
        "topo_asym_id": np.asarray([k[0] for k in atom_keys], dtype=np.int64),
        "topo_res_id": np.asarray([k[1] for k in atom_keys], dtype=np.int64),
        "topo_res_name": np.asarray([k[2] for k in atom_keys], dtype="U8"),
        "topo_atom_name": np.asarray([k[3] for k in atom_keys], dtype="U8"),
        "topo_element": np.asarray(elements, dtype="U4"),
        "topo_bonds": np.asarray(bonds_out, dtype=np.int64).reshape(-1, 2),
    }


def unpack_atom_topology_from_npz(z: Mapping[str, Any]) -> Tuple[List[Tuple[int, int, str, str]], List[Tuple[int, int]], List[str]]:
    req = ("topo_asym_id", "topo_res_id", "topo_res_name", "topo_atom_name", "topo_element", "topo_bonds")
    for k in req:
        check(k in z, f"HARD BLOCK (§三/§四.5): native_npz missing required topology array '{k}'")
    aids = z["topo_asym_id"].tolist()
    rids = z["topo_res_id"].tolist()
    rns = [str(x).strip().upper() for x in z["topo_res_name"].tolist()]
    ans = [str(x).strip() for x in z["topo_atom_name"].tolist()]
    els = [str(x).strip().upper() for x in z["topo_element"].tolist()]
    check(len(aids) == len(rids) == len(rns) == len(ans) == len(els) and len(aids) > 0, "Corrupt NPZ topology lengths")
    atom_keys = [(int(a), int(r), rn, an) for a, r, rn, an in zip(aids, rids, rns, ans)]
    validate_rna_atom_elements(atom_keys, els)
    b_arr = np.asarray(z["topo_bonds"], dtype=np.int64)
    check(b_arr.ndim == 2 and b_arr.shape[1] == 2, f"Bad topo_bonds shape: {b_arr.shape}")
    bonds = [(int(r[0]), int(r[1])) for r in b_arr.tolist()]
    return atom_keys, bonds, els


def audit_atom_array_native_rccd369(
    xyz: np.ndarray,
    seqs: Sequence[str],
    atom_array: Any,
) -> Dict[str, Any]:
    atom_keys, bonds, elements = extract_atom_topology_with_elements(atom_array)
    return native_abs_geom_audit(xyz, seqs, atom_keys, bonds, elements=elements)


# ---------------------------------------------------------------------------
# §4: S2-FIX-4 Unified Depth, 14 Mandatory Pins, Canonical Head Hash, Crosswalk, Cache
# ---------------------------------------------------------------------------

def depth_features(
    *,
    req_rna_msa: Any,
    msa_raw: Optional[Mapping[str, Any]],
    msa_rows: Optional[int] = None,
    layout: Optional[str] = None,
) -> Tuple[int, float]:
    check(type(req_rna_msa) is bool, "req_rna_msa must be strict bool")
    raw = msa_raw.get("rna_unpair_num_alignments", 0) if msa_raw else 0
    check(type(raw) is int and raw >= int(req_rna_msa), "RNA alignment count")
    if req_rna_msa and msa_raw is not None and "rna_unpaired_num_alignments" in msa_raw:
        alt = msa_raw["rna_unpaired_num_alignments"]
        check(type(alt) is int and alt == raw, "Mismatched RNA counters")
    nonq = max(0, raw - 1) if req_rna_msa else 0
    d = min(1.0, math.log1p(float(nonq)) / math.log1p(16384.0)) if nonq else 0.0
    return nonq, d


def extract_msa_raw_int_counters(ifd: Mapping[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for k in ("rna_unpair_num_alignments", "rna_unpaired_num_alignments"):
        if k in ifd and ifd[k] is not None:
            v = ifd[k]
            if isinstance(v, np.ndarray):
                check(v.size == 1 and v.dtype.kind in ("i", "u"), f"{k} ndarray must be integer scalar")
                out[k] = int(v.reshape(-1)[0])
            elif isinstance(v, np.integer):
                out[k] = int(v)
            elif hasattr(v, "numel") and hasattr(v, "item"):
                check(v.numel() == 1, f"{k} must be scalar")
                iv = v.item()
                check(type(iv) is int, f"{k} tensor must be integer dtype, got {type(iv)}")
                out[k] = iv
            else:
                out[k] = require_int(v, name=k)
    return out


def compute_canonical_confidence_head_sha256(host: Any) -> str:
    check(hasattr(host, "confidence_head") and host.confidence_head is not None, "Host missing confidence_head")
    sd = host.confidence_head.state_dict()
    check(len(sd) > 0, "Empty confidence_head state_dict")
    h = hashlib.sha256()
    for key in sorted(sd.keys(), key=lambda s: s.encode("utf-8")):
        t = sd[key].detach().cpu().contiguous()
        if str(t.dtype) == "torch.bfloat16":
            import torch as _th
            arr = t.view(_th.uint16).numpy()
        else:
            arr = t.numpy()
        le_dtype = arr.dtype.newbyteorder("<")
        data_bytes = np.ascontiguousarray(arr, dtype=le_dtype).tobytes()
        hdr_bytes = json.dumps(
            {"dtype": str(t.dtype), "name": str(key), "shape": [int(d) for d in t.shape]},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        h.update(struct.pack("<Q", len(hdr_bytes)))
        h.update(hdr_bytes)
        h.update(struct.pack("<Q", len(data_bytes)))
        h.update(data_bytes)
    return h.hexdigest()


def verify_confidence_head_sha256(host: Any, expected_sha256: str, *, stage: str = "verify") -> str:
    exp = require_hex64(expected_sha256, name=f"expected_confidence_head_sha256({stage})")
    actual = compute_canonical_confidence_head_sha256(host)
    if actual != exp:
        raise RuntimeError(
            f"CONFIDENCE_HEAD_SHA_MISMATCH ({stage}): actual={actual} != expected={exp}"
        )
    return actual


def build_teacher_signature_block(
    *,
    state_key: str,
    step: int,
    head: str,
    selector: str,
    scalar_map: str,
    template_mode: str,
    rfm_role: str,
    route_id: str,
    arm: str,
    pins: Mapping[str, Any],
    files: Mapping[str, Mapping[str, str]],
) -> Dict[str, Any]:
    check(all(k in pins and bool(str(pins[k]).strip()) for k in MANDATORY_PINS), "Incomplete 14 mandatory_pins in teacher signature")
    return {
        "state_key": str(state_key),
        "step": require_int(step, lo=0, name="signature_step"),
        "head": str(head),
        "selector": str(selector),
        "scalar_map": str(scalar_map),
        "template_mode": str(template_mode),
        "rfm_role": str(rfm_role),
        "route_id": str(route_id),
        "arm": str(arm),
        "pins": {k: pins[k] for k in MANDATORY_PINS},
        "files": {str(k): {"path": str(v["path"]), "sha256": str(v["sha256"])} for k, v in files.items()},
    }


def require_teacher_signature(*, actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    for key in ("state_key", "step", "head", "selector", "scalar_map", "template_mode", "rfm_role", "route_id", "arm"):
        if key not in actual or actual[key] != expected[key]:
            raise ValueError(f"Teacher signature mismatch on '{key}'")
    act_pins = actual.get("pins")
    exp_pins = expected.get("pins")
    if not isinstance(act_pins, Mapping) or not isinstance(exp_pins, Mapping):
        raise ValueError("Missing pins mapping")
    for key in MANDATORY_PINS:
        if key not in act_pins or act_pins[key] != exp_pins[key]:
            raise ValueError(f"Mandatory pin mismatch on '{key}'")
    act_files = actual.get("files")
    exp_files = expected.get("files")
    if not isinstance(act_files, Mapping) or not isinstance(exp_files, Mapping):
        raise ValueError("Missing files mapping")
    for key, exp_h in exp_files.items():
        a = act_files.get(key)
        if (
            not isinstance(a, Mapping)
            or a.get("sha256") != exp_h
            or not isinstance(a.get("path"), str)
            or not a["path"].strip()
        ):
            raise ValueError(f"Invalid file receipt for '{key}'")
        p = Path(a["path"])
        if not p.is_file() or sha256_file(p) != exp_h:
            raise ValueError(f"File missing or SHA mismatch for '{key}': {p}")
    return True


def load_verified_tfg_crosswalk369(
    crosswalk_path: Path = CROSSWALK369_PATH,
    expected_sha256: str = CROSSWALK369_SHA256,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]], str]:
    raw = read_verified_bytes(crosswalk_path, expected_sha256, label="tfg_id_crosswalk369.jsonl")
    by_export: Dict[str, Dict[str, Any]] = {}
    by_hint: Dict[str, List[Dict[str, Any]]] = {}
    for ln in raw.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        row = strict_json_loads(ln)
        ep = str(row["export_pdb_id"]).lower()
        check(ep not in by_export, f"Duplicate export_pdb_id in crosswalk369: {ep}")
        by_export[ep] = row
        by_hint.setdefault(str(row["source_hint_id"]), []).append(row)
    check(len(by_export) == 739, f"Expected 739 entries in crosswalk369, got {len(by_export)}")
    return by_export, by_hint, expected_sha256


def derive_expected_tfg_modes_from_crosswalk(
    hint_row: Mapping[str, Any],
    cw_rows_for_hint: Sequence[Mapping[str, Any]],
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    """Independently derive expected mode tags & export_pdb_id map from signed Tier-1 index + crosswalk369."""
    hid = str(hint_row["hint_id"])
    mod = str(hint_row["modality"])
    check(len(cw_rows_for_hint) >= 1, f"Missing crosswalk369 entries for {hid}")
    by_tag_lower: Dict[str, Dict[str, Any]] = {}
    for cw in cw_rows_for_hint:
        tl = str(cw["tag"]).lower()
        check(tl not in by_tag_lower, f"Duplicate tag in crosswalk369 for {hid}: {tl}")
        by_tag_lower[tl] = dict(cw)

    if mod == "chemical_probing_multiconf_diff2d":
        exp_tags = ["state0", "state1"]
    elif mod == "multiconf_bimodal_pr_ensemble_w2":
        if "XSI_KTA" in hid.upper():
            exp_tags = ["low_mode", "high_mode"]
        else:
            exp_tags = ["modeA_5e54", "modeB_5swe"]
    else:
        exp_tags = ["guided_top1"]

    check(
        {t.lower() for t in exp_tags} == set(by_tag_lower.keys()),
        f"Crosswalk tag set mismatch for {hid}: expected={exp_tags}, crosswalk={sorted(by_tag_lower.keys())}",
    )
    return exp_tags, by_tag_lower


class StrictSignedRFMv4Stage2Router:
    """Zero-guessing, fail-closed Stage-2 RFM-v4 Full router (`CONTRACT369 §4.2`)."""

    def __init__(
        self,
        *,
        bindings_json: Path = DEFAULT_W12_BINDINGS_PATH,
        expected_bindings_sha256: str = EXPECTED_W12_BINDINGS_SHA256,
        crosswalk_jsonl: Path = CROSSWALK369_PATH,
        expected_crosswalk_sha256: str = CROSSWALK369_SHA256,
        audit_log_path: Optional[Path] = None,
        max_cache_items: int = 1024,
    ) -> None:
        if str(PHASE0) not in sys.path:
            sys.path.insert(0, str(PHASE0))
        from rfm_v4_provider import RFMv4PriorProvider  # noqa: E402

        raw_b = read_verified_bytes(bindings_json, expected_bindings_sha256, label="W12 RFM-v4 Full bindings")
        meta = strict_json_loads(raw_b)
        check(meta.get("dryrun_only_not_production") is False, "W12 bindings marked dryrun!")
        check(str(meta.get("model_sha256")) == EXPECTED_W12_CKPT_SHA256, "W12 model_sha256 mismatch")
        check(float(meta.get("temp_T", -1.0)) == 1.0, "W12 temp_T != 1.0")
        nomsa = meta.get("nomsa_telemetry", {})
        if isinstance(nomsa, Mapping):
            for k_z in ("msa_file_opens", "msa_rows_read", "msa_nonzero_events", "msa_env_leaks"):
                if k_z in nomsa:
                    check(int(nomsa[k_z]) == 0, f"W12 ZeroMSAGuard violation on {k_z}: {nomsa[k_z]}")

        self.bindings_json = Path(bindings_json)
        self.bindings_sha256 = expected_bindings_sha256
        self.crosswalk_by_export, self.crosswalk_by_hint, self.crosswalk_sha256 = load_verified_tfg_crosswalk369(
            crosswalk_jsonl, expected_crosswalk_sha256
        )
        self.provider = RFMv4PriorProvider(
            mode="eval_full",
            bindings_json=self.bindings_json,
            audit_log_path=audit_log_path,
            max_cache_items=max_cache_items,
        )

    def resolve_rfam_key(self, rfam_ac: str, chain_seq: str) -> Tuple[str, Dict[str, Any]]:
        key = f"rfam15_{str(rfam_ac).strip().lower()}"
        if key not in self.provider.bindings:
            raise KeyError(f"HARD BLOCK (§4.2): Rfam key '{key}' missing from W12 bindings")
        b = self.provider.bindings[key]
        exp_sha = sha256_seq_rna(chain_seq)
        check(list(b["target_chain_shas"]) == [exp_sha], f"Rfam chain SHA mismatch on {key}")
        check(list(b["target_chain_lengths"]) == [len(chain_seq)], f"Rfam chain length mismatch on {key}")
        return key, b

    def resolve_tfg_key(
        self,
        *,
        source_hint_id: Optional[str] = None,
        export_pdb_id: Optional[str] = None,
        chain_seqs: Optional[Sequence[str]] = None,
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        cw: Optional[Dict[str, Any]] = None
        if export_pdb_id is not None:
            cw = self.crosswalk_by_export.get(str(export_pdb_id).lower())
            if cw is None:
                raise KeyError(f"HARD BLOCK (§4.2): export_pdb_id '{export_pdb_id}' missing from tfg_id_crosswalk369.jsonl")
        elif source_hint_id is not None:
            rows = self.crosswalk_by_hint.get(str(source_hint_id))
            if not rows:
                raise KeyError(f"HARD BLOCK (§4.2): source_hint_id '{source_hint_id}' missing from tfg_id_crosswalk369.jsonl")
            rfm_keys = {r["rfm_key"] for r in rows}
            check(len(rfm_keys) == 1, f"Ambiguous rfm_key in crosswalk369 for {source_hint_id}: {rfm_keys}")
            cw = rows[0]
        else:
            raise ValueError("resolve_tfg_key requires export_pdb_id or source_hint_id")

        check(str(cw["sha256_binding"]) == self.bindings_sha256, "crosswalk369 binding SHA mismatch")
        rfm_key = str(cw["rfm_key"])
        if rfm_key not in self.provider.bindings:
            raise KeyError(f"HARD BLOCK (§4.2): crosswalk rfm_key '{rfm_key}' missing from W12 bindings")
        b = self.provider.bindings[rfm_key]
        check(str(b["file_sha256"]) == str(cw["npz_sha256"]), f"crosswalk NPZ SHA mismatch on {rfm_key}")
        check(list(b["target_chain_shas"]) == list(cw["rfm_chain_shas"]), f"crosswalk chain SHA mismatch on {rfm_key}")
        if chain_seqs is not None:
            got_shas = [sha256_seq_rna(s) for s in chain_seqs]
            got_lens = [len(str(s).strip()) for s in chain_seqs]
            check(got_shas == list(b["target_chain_shas"]), f"TFG sequence SHA mismatch on {rfm_key}")
            check(got_lens == list(b["target_chain_lengths"]), f"TFG sequence length mismatch on {rfm_key}")
        return rfm_key, b, cw

    def build_cond_strict(
        self,
        *,
        rfm_key: str,
        atom_array_template: Any,
        token_array_template: Any,
        seq_by_entity: Mapping[str, str],
        slot_tag: str = "",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        ca = atom_array_template[token_array_template.get_annotation("centre_atom_index")]
        L = int(len(ca))
        tok_is_rna = np.asarray(ca.is_rna, dtype=bool)
        tok_asym = np.asarray(ca.asym_id_int, dtype=np.int64)
        tok_orig_pos = np.asarray(ca.res_id, dtype=np.int64) - 1
        ent_ids = [str(x) for x in ca.label_entity_id]

        tok_shas: List[Optional[str]] = []
        seen_asym: List[int] = []
        asym_len: Dict[int, int] = {}
        for t in range(L):
            if not tok_is_rna[t]:
                tok_shas.append(None)
                continue
            seq_e = str(seq_by_entity.get(ent_ids[t], "")).strip().upper().replace("T", "U")
            check(bool(seq_e), f"Missing RNA sequence for entity {ent_ids[t]}")
            tok_shas.append(sha256_seq_rna(seq_e))
            aid = int(tok_asym[t])
            if aid not in asym_len:
                seen_asym.append(aid)
                asym_len[aid] = len(seq_e)

        route, view, layout_len = classify_rfm_route_and_view([asym_len[a] for a in seen_asym])
        if route == "OFF":
            return (
                {"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False, "prior_source": "gt1500_off", "rfm_used": False},
                {"rfm_key": None, "rfm_used": False, "rfm_route": "OFF", "rfm_view": "OFF", "layout_len": layout_len, "bindings_sha256": self.bindings_sha256},
            )

        cond = self.provider.build_cond(
            pdb_id=rfm_key,
            orig_n_rna_chains=len(seen_asym),
            n_tokens=L,
            token_is_rna=tok_is_rna,
            token_asym_id=tok_asym,
            token_entity_seq_sha=tok_shas,
            token_orig_res_pos=tok_orig_pos,
            enabled=True,
            slot_tag=slot_tag,
            corrupt_rng=None,
            p_corrupt=0.0,
        )
        check(
            bool(cond.get("rfm_used", False)) and cond.get("rfm_pair") is not None and cond.get("rfm_valid") is not None,
            f"HARD BLOCK (§4.2): RFM-v4 Full prior inactive for eligible target '{rfm_key}' (prior_source={cond.get('prior_source')})",
            RuntimeError,
        )
        b = self.provider.bindings[rfm_key]
        check(str(b.get("window_mode")) == view, f"Window mode mismatch on {rfm_key}: {b.get('window_mode')} != {view}")
        pair_np = cond["rfm_pair"].numpy()
        val_np = cond["rfm_valid"].numpy() > 0.5
        check(bool(np.isfinite(pair_np).all()), f"Non-finite rfm_pair on {rfm_key}")
        check(not bool(pair_np[~val_np, :20].any()), f"Non-zero unobserved corner channels on {rfm_key}")

        return cond, {
            "rfm_key": rfm_key,
            "rfm_used": True,
            "rfm_route": route,
            "rfm_view": view,
            "layout_len": layout_len,
            "prior_source": str(cond["prior_source"]),
            "npz_file_sha256": str(b["file_sha256"]),
            "model_sha256": str(b["model_sha256"]),
            "bindings_sha256": self.bindings_sha256,
            "crosswalk_sha256": self.crosswalk_sha256,
            "n_valid_pairs": int(val_np.sum()),
        }


class VerifiedImmutableByteCache:
    """Fix `W10 L302-307`: caches immutable bytes keyed strictly by `(resolved_path, approved_sha256)`."""

    def __init__(self, maxsize: int = 32, *, reverify_disk: bool = True) -> None:
        self.maxsize = require_int(maxsize, lo=1, name="cache_maxsize")
        self.reverify_disk = require_bool(reverify_disk, name="reverify_disk")
        self._store: OrderedDict[Tuple[str, str], bytes] = OrderedDict()

    def get_bytes(self, path: Path, approved_sha256: str) -> bytes:
        exp = require_hex64(approved_sha256, name="approved_sha256")
        p = Path(path).resolve()
        key = (str(p), exp)
        if key in self._store:
            if self.reverify_disk:
                disk_sha = sha256_file(p)
                if disk_sha != exp:
                    self._store.pop(key, None)
                    raise ValueError(f"POST_CACHE_TAMPER_DETECTED on {p}: disk={disk_sha} != approved={exp}")
            self._store.move_to_end(key)
            return self._store[key]
        raw = read_verified_bytes(p, exp, label="immutable_cache")
        self._store[key] = raw
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)
        return raw


# ---------------------------------------------------------------------------
# §5: TFG Exact Unrounded Per-Modality Selectors + Atomic Multi-Mode Admission
# ---------------------------------------------------------------------------

def eval_2d_edge_satisfaction_raw_f64(
    xyz_batch: np.ndarray,
    c1_idx: np.ndarray,
    edges: Sequence[Tuple[int, int]],
    *,
    d_lo: float = 9.0,
    d_hi: float = 12.2,
) -> List[float]:
    pts = np.asarray(xyz_batch, dtype=np.float64)
    c1 = np.asarray(c1_idx, dtype=np.int64)
    check(pts.ndim == 3 and pts.shape[-1] == 3 and bool(np.isfinite(pts).all()), "Invalid xyz_batch")
    L = int(len(c1))
    dedup: Set[Tuple[int, int]] = set()
    for u, v in edges:
        iu, iv = require_int(u, lo=0, hi=L - 1, name="edge_u"), require_int(v, lo=0, hi=L - 1, name="edge_v")
        check(iu != iv, f"Self-loop 2D edge ({iu}, {iv})")
        dedup.add((iu, iv) if iu < iv else (iv, iu))
    check(len(dedup) > 0, "Empty 2D guide edge set")
    ed = sorted(dedup)
    ui = c1[[p[0] for p in ed]]
    vj = c1[[p[1] for p in ed]]
    out: List[float] = []
    for b in range(pts.shape[0]):
        ds = np.linalg.norm(pts[b, ui, :] - pts[b, vj, :], axis=-1)
        sat = float(((ds >= d_lo) & (ds <= d_hi)).sum()) / float(len(ed))
        out.append(sat)
    return out


def select_tfg_guide_top1(scores_higher_better: Sequence[float], draw_ids: Sequence[int]) -> int:
    check(len(scores_higher_better) == len(draw_ids) and len(draw_ids) > 0, "Empty/mismatched TFG candidates")
    sc = [require_real(s, name="tfg_guide_score") for s in scores_higher_better]
    dids = [require_int(d, lo=0, name="draw_id") for d in draw_ids]
    check(len(set(dids)) == len(dids), "Duplicate draw_ids in TFG selection")
    return min(range(len(sc)), key=lambda i: (-sc[i], dids[i]))


def select_xsi_bimodal_indices(
    au_dists_raw: Sequence[float],
    target_q_bimodal: np.ndarray,
    draw_ids: Sequence[int],
) -> Tuple[int, int, Dict[str, Any]]:
    """Exact `CONTRACT369 §5` + `VERDICT377 §四.5`: strictly reject duplicate `draw_id`s!"""
    B = len(au_dists_raw)
    check(B >= 2 and B % 2 == 0 and len(draw_ids) == B, f"XSI requires even B>=2, got {B}")
    ds = [require_real(d, 0.0, math.inf, name="au_dist") for d in au_dists_raw]
    dids = [require_int(d, lo=0, name="draw_id") for d in draw_ids]
    check(len(set(dids)) == len(dids), f"Duplicate draw_ids in XSI selection: {dids}")
    order = sorted(range(B), key=lambda i: (ds[i], dids[i]))
    low_cluster, high_cluster = order[: B // 2], order[B // 2 :]
    q_sorted = np.sort(np.asarray(target_q_bimodal, dtype=np.float64).reshape(-1))
    check(len(q_sorted) == B and bool(np.isfinite(q_sorted).all()), "Invalid XSI target quantiles")
    med_lo = float(np.median(q_sorted[: B // 2]))
    med_hi = float(np.median(q_sorted[B // 2 :]))
    idx_lo = min(low_cluster, key=lambda i: (abs(ds[i] - med_lo), dids[i]))
    idx_hi = min(high_cluster, key=lambda i: (abs(ds[i] - med_hi), dids[i]))
    check(idx_lo != idx_hi, "XSI selected identical draw for both modes")
    return idx_lo, idx_hi, {
        "med_lo": med_lo,
        "med_hi": med_hi,
        "low_cluster": low_cluster,
        "high_cluster": high_cluster,
        "draw_ids": dids,
        "au_dists_raw": ds,
        "au_dists_hex": [x.hex() for x in ds],
        "target_q_sorted_f64": q_sorted.tolist(),
    }


def select_deer_bimodal_indices(
    dw_g: np.ndarray,
    work_dist_A: np.ndarray,
    work_dist_B: np.ndarray,
    draw_ids: Sequence[int],
) -> Tuple[Optional[int], Optional[int], Dict[str, Any]]:
    """Exact `CONTRACT369 §5` + `VERDICT377 §四.5`: strict non-equidistant partition AND reject duplicate `draw_id`s!"""
    dw = np.asarray(dw_g, dtype=np.float64)
    wa = np.asarray(work_dist_A, dtype=np.float64).reshape(1, -1)
    wb = np.asarray(work_dist_B, dtype=np.float64).reshape(1, -1)
    B = int(dw.shape[0])
    check(dw.ndim == 2 and B == len(draw_ids) and B >= 2 and bool(np.isfinite(dw).all()), "Invalid DEER work distances")
    check(bool(np.isfinite(wa).all()) and bool(np.isfinite(wb).all()), "Non-finite DEER reference distances")
    dids = [require_int(d, lo=0, name="draw_id") for d in draw_ids]
    check(len(set(dids)) == len(dids), f"Duplicate draw_ids in DEER selection: {dids}")
    err_a = np.linalg.norm(dw - wa, axis=-1).tolist()
    err_b = np.linalg.norm(dw - wb, axis=-1).tolist()
    grp_a = [i for i in range(B) if err_a[i] < err_b[i]]
    grp_b = [i for i in range(B) if err_b[i] < err_a[i]]
    eq_unassigned = [i for i in range(B) if err_a[i] == err_b[i]]
    if not grp_a or not grp_b:
        return None, None, {
            "draw_ids": dids,
            "err_a": err_a,
            "err_b": err_b,
            "grp_a": grp_a,
            "grp_b": grp_b,
            "equidistant_unassigned": eq_unassigned,
            "reject_reason": "deer_empty_strict_partition_group",
        }
    idx_a = min(grp_a, key=lambda i: (err_a[i], dids[i]))
    idx_b = min(grp_b, key=lambda i: (err_b[i], dids[i]))
    check(idx_a != idx_b, "DEER strict partition collision")
    return idx_a, idx_b, {
        "draw_ids": dids,
        "err_a": err_a,
        "err_b": err_b,
        "grp_a": grp_a,
        "grp_b": grp_b,
        "equidistant_unassigned": eq_unassigned,
        "reject_reason": None,
    }


def verify_atomic_paired_modes(
    modes: Sequence[Tuple[str, np.ndarray, Dict[str, Any]]],
    *,
    expected_tags: Sequence[str],
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    tags = [m[0] for m in modes]
    if list(tags) != list(expected_tags) or len(set(tags)) != len(expected_tags):
        reasons.append(f"mode_tag_mismatch(got={tags},expected={list(expected_tags)})")
    if len(modes) >= 2:
        b0 = canonical_f32_le_bytes(modes[0][1])
        b1 = canonical_f32_le_bytes(modes[1][1])
        if b0 == b1:
            reasons.append("paired_modes_identical_coordinates")
    for tag, _xyz, aud in modes:
        if not bool(aud.get("passes_hard_gate", False)):
            reasons.append(f"mode_{tag}_failed_native_abs_geom")
    return len(reasons) == 0, reasons


def audit_same_seq_shape_dms_pairs(hints: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Identify all 26 same-sequence SHAPE vs DMS pairs + full source/holdout-isolation metadata (`VERDICT377 §三`)."""
    shape_by_sha: Dict[str, List[Dict[str, Any]]] = {}
    dms_by_sha: Dict[str, List[Dict[str, Any]]] = {}
    for h in hints:
        mod = str(h.get("modality", ""))
        sha_s = str(h.get("seq_sha256", ""))
        rec = {
            "hint_id": str(h.get("hint_id", "")),
            "source_asset_id": str(h.get("source_asset_id", "")),
            "release_or_pub_date": str(h.get("release_or_pub_date", "")),
            "validation_holdout_meta": dict(h.get("validation_holdout_meta", {})) if isinstance(h.get("validation_holdout_meta"), Mapping) else {},
        }
        if mod == "chemical_probing_1d_shape":
            shape_by_sha.setdefault(sha_s, []).append(rec)
        elif mod == "chemical_probing_1d_dms":
            dms_by_sha.setdefault(sha_s, []).append(rec)
    shared = sorted(set(shape_by_sha.keys()) & set(dms_by_sha.keys()))
    pairs = []
    for s in shared:
        pairs.append({
            "seq_sha256": s,
            "shape_hints": [x["hint_id"] for x in shape_by_sha[s]],
            "dms_hints": [x["hint_id"] for x in dms_by_sha[s]],
            "shape_sources": shape_by_sha[s],
            "dms_sources": dms_by_sha[s],
            "holdout_group_isolation": "separate_reagent_entries_zero_cross_reagent_selection",
        })
    return {
        "n_shared_seq_shas": len(shared),
        "pairs": pairs,
    }
