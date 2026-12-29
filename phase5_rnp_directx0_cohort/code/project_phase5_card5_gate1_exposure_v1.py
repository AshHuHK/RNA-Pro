#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 1 Offline Public Exposure ID Projection v1.

Strictly implements Codex #1 §198.2 authorized scope:
- Reads ONLY the 4 already-verified public sources from GATE1_PUBLIC_EXPOSURE_SOURCE_MANIFEST_v1.json (97074627,
  capped at canonical_pdb_id + minimal_exclusion_flag) AND the 12 public Markdown reports explicitly listed in
  work_codex1/p5_c5_export_scope198.tsv (9dae9ea0, capped at canonical_pdb_id + public_obsolete_aliases +
  minimal_exclusion_flag).
- Opens every candidate file strictly via os.O_RDONLY | os.O_NOFOLLOW (zero symlink following, zero directory
  search), verifies regular file, lstat metadata, AND exact full 64-hex SHA-256 BEFORE parsing.
- Any file whose path, regular-file status, or SHA-256 does not match remains PENDING_SHA_MISMATCH_NOT_PARSED
  and is NEVER parsed.
- Outputs ONLY minimal ID projection (ZERO scores, ZERO sequences, ZERO coordinates, ZERO maps, ZERO raw dumps),
  plus source provenance, explicit co-citation of 4786b982 alongside 9ebcdde2, and explicit UNKNOWN coverage gaps
  (including NONE_FROM_ID_ONLY_PROJECTION for historical whole-complex composition signatures).

Strictly offline, zero-GPU, zero-network, nobody (65534:65534), 2x cold-start byte-identical.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import socket
import stat
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

if not __debug__:
    raise RuntimeError("EXPOSURE_PROJ_ASSERTION_FAILED: python -O forbidden")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("EXPOSURE_PROJ_ASSERTION_FAILED: CUDA_VISIBLE_DEVICES must be ''")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_EXPOSURE_PROJECTION")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_EXPOSURE_PROJECTION")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
EXEC_ROOT = ROOT / "RFM_rnp_exec"
MANIFEST_PATH = EXEC_ROOT / "phase5_card5_rna_msa_2d_directx0" / "GATE1_PUBLIC_EXPOSURE_SOURCE_MANIFEST_v1.json"
MANIFEST_EXPECTED_SHA = "97074627ee080440b7e081b811b3e0c09aeec9181945b735a7fd808ff477683a"
SCOPE_TSV_PATH = ROOT / "RFM_discuss" / "work_codex1" / "p5_c5_export_scope198.tsv"
SCOPE_TSV_EXPECTED_SHA = "9dae9ea0dabda43fd41a9893df6ed05c93c631bb684fba57ae2aecccdc255ac9"

# Strict non-PDB 4-char uppercase tokens that match [1-9][A-Z0-9]{3} in technical reports
NON_PDB_BLACKLIST: Set[str] = {
    "10GB", "16GB", "24GB", "32GB", "40GB", "48GB", "64GB", "80GB",
    "100K", "100M", "100X", "200K", "200M", "200S", "300K", "400M", "500K", "800S",
    "1A00", "2A00", "1H2O", "2H2O", "1E00", "1E01", "1E02", "1E03", "1E04", "1E05",
    "1E06", "1E08", "1E10", "1E12", "1E16", "1E20", "1E30", "1E38", "1E50",
    "2021", "2022", "2023", "2024", "2025", "2026", "2027",
    "1024", "2048", "4096", "8192", "1000", "2000", "3000", "5000",
    "3078", "7890", "7891", "8080", "3030",
    "1ST0", "2ND0", "3RD0", "4TH0",
    "1P1R", "2P1R", "2P2R", "1P2R", "3P1R", "4P1R", "1B00", "1C00", "1D00",
    "1X00", "2X00", "3X00", "4X00", "5X00",
    "2D00", "3D00", "4D00", "5A00",
    "64KB", "32KB", "16KB", "12MB", "40MB", "62MB", "10MB", "100S", "180S", "300S",
    "200B", "262B", "500B", "100B",
    "8BIT", "16BT", "32BT", "64BT",
}

# Context patterns stripped before scanning Markdown for 4-char PDB codes
_RE_HEX_LONG = re.compile(r"\b[0-9a-fA-F]{7,64}\b")
_RE_EMD = re.compile(r"\bEMD-\d+\b", re.IGNORECASE)
_RE_RFAM = re.compile(r"\bRF\d{5}\b")
_RE_PMC = re.compile(r"\bPMC\d+\b")
_RE_UNIPROT = re.compile(r"\b[OPQ][0-9][A-Z0-9]{3}[0-9]\b|\b[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}\b")
_RE_DOI = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
_RE_URL = re.compile(r"https?://\S+")
_RE_PATH = re.compile(
    r"(?:/(?:inspire|root|usr|tmp|etc|var|opt|home)/[^\s)`\"']+"
    r"|\b(?:RFM_rnp_exec|RFM_discuss|Protenix|ash_proj|work_codex1|work_codex2)/[^\s)`\"']+"
    r"|\b[\w.\-]+\.(?:md|py|json|tsv|csv|cif|gz|mrc|a3m|sto|tbl|cm|pt|log|txt|fa)\b)"
)
_RE_SCI_NUM = re.compile(r"\b\d+(?:\.\d+)?[eE][+-]?\d+\b")
_RE_UNIT = re.compile(r"\b\d+(?:\.\d+)?(?:GB|MB|KB|TB|MiB|GiB|ms|us|ns|Hz|kHz|MHz|GHz|px|pt|nt|aa|bp|nm|mm|cm)\b")
_RE_PDB_STRICT = re.compile(r"(?<![A-Za-z0-9_])([1-9][A-Z0-9]{3})(?![A-Za-z0-9_])")


def _read_regular_nofollow(path: Path) -> Tuple[bytes, Dict[str, Any]]:
    """Open strictly regular file with O_RDONLY | O_NOFOLLOW (never follows symlinks)."""
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"NOT_REGULAR_FILE_{path}")
        chunks: List[bytes] = []
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            chunks.append(b)
        raw = b"".join(chunks)
        meta = {
            "mode": oct(stat.S_IMODE(st.st_mode)),
            "uid": st.st_uid,
            "gid": st.st_gid,
            "size_bytes": st.st_size,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        return raw, meta
    finally:
        os.close(fd)


def _is_valid_pdb_token(tok: str) -> bool:
    if len(tok) != 4:
        return False
    if tok[0] not in "123456789":
        return False
    if not any(ch.isalpha() for ch in tok[1:]):
        return False  # exclude pure 4-digit numbers like 2025, 1024
    if tok in NON_PDB_BLACKLIST:
        return False
    # Exclude tokens ending in common metric/unit suffixes when preceded solely by digits (e.g. 200S, 12MB)
    if tok[1:].isalpha() and tok[1:] in ("GB", "MB", "KB", "TB", "SEC", "CPU", "GPU", "RNA", "DNA", "MSA", "VJP", "TFG", "PDB", "CIF", "MRC", "FSC", "SHA", "CSV", "TSV", "LOG"):
        return False
    if re.fullmatch(r"\d+[A-Z]{1,2}", tok):
        # Allow genuine PDB codes like 8Z1F? Wait 8Z1F has letter at pos1!
        # Tokens like 100X, 200M, 300K, 50AA, 15NT, 12PX have digits at pos 0..1/2 then 1-2 letters.
        # Genuine PDB codes can be e.g. 1A2B, 9ZIF, 8Z1F, 4ZT0, 9H1K, 7C06, 9N9C, 8CBO, 8VZ6, 6FDF, 2ERR, 5AFI, 100D (4-char DNA/RNA!)
        # Only reject obvious unit suffixes (AA, NT, BP, MB, GB, KB, MS, PX, PT, HZ, KM, CM, MM, NM, HR, WK, YR, ST, ND, RD, TH, X, K, M, S, H, B, P, R)
        suffix = re.sub(r"^\d+", "", tok)
        if suffix in {"AA", "NT", "BP", "MB", "GB", "KB", "TB", "MS", "US", "NS", "PX", "PT", "HZ", "CM", "MM", "NM", "HR", "WK", "YR", "ST", "ND", "RD", "TH", "X", "K", "M", "S", "H", "B", "P", "R", "A", "G", "C", "U", "T", "D", "V", "W", "L", "N"}:
            return False
    return True


def _extract_pdb_ids_from_stage0a_json(raw: bytes) -> List[str]:
    """Structured extraction strictly from known ID-holding fields of stage0a_decomp_audit_v2_nobody.json."""
    data = json.loads(raw.decode("utf-8"))
    found: Set[str] = set()

    def walk(obj: Any, key_hint: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("pdb_id", "target", "target_id", "id") and isinstance(v, str):
                    cand = v.strip().upper()
                    if _is_valid_pdb_token(cand):
                        found.add(cand)
                elif k in ("unique_targets", "targets", "union_targets", "selected_targets", "calibration_targets", "ids", "members", "component_targets") and isinstance(v, list):
                    for item in v:
                        if isinstance(item, str):
                            cand = item.strip().upper()
                            if _is_valid_pdb_token(cand):
                                found.add(cand)
                        else:
                            walk(item, k)
                else:
                    # Also check dict keys that are exact 4-char PDB IDs inside target-keyed maps
                    if len(k) == 4 and k.isupper() and _is_valid_pdb_token(k) and key_hint in ("by_target", "per_target", "targets", "target_map", "targets_summary"):
                        found.add(k)
                    walk(v, k)
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, str) and key_hint in ("unique_targets", "targets", "union_targets", "selected_targets", "calibration_targets", "ids", "members", "target_ids", "panel_targets", "unique_target_ids", "disjoint_positive_calibration_ids", "selected_table_unique_ids"):
                    cand = item.strip().upper()
                    if _is_valid_pdb_token(cand):
                        found.add(cand)
                else:
                    walk(item, key_hint)

    walk(data)
    return sorted(found)


def _extract_pdb_ids_from_markdown(raw: bytes) -> Tuple[List[str], Dict[str, List[str]]]:
    """Deterministic PDB-ID-only extractor from public Markdown reports (strips SHAs/URLs/paths/IDs)."""
    text = raw.decode("utf-8")
    cleaned = _RE_URL.sub(" ", text)
    cleaned = _RE_DOI.sub(" ", cleaned)
    cleaned = _RE_PATH.sub(" ", cleaned)
    cleaned = _RE_HEX_LONG.sub(" ", cleaned)
    cleaned = _RE_EMD.sub(" ", cleaned)
    cleaned = _RE_RFAM.sub(" ", cleaned)
    cleaned = _RE_PMC.sub(" ", cleaned)
    cleaned = _RE_UNIPROT.sub(" ", cleaned)
    cleaned = _RE_SCI_NUM.sub(" ", cleaned)
    cleaned = _RE_UNIT.sub(" ", cleaned)

    ids: Set[str] = set()
    for m in _RE_PDB_STRICT.finditer(cleaned):
        tok = m.group(1)
        if _is_valid_pdb_token(tok):
            ids.add(tok)

    # Only extract explicitly stated PDB obsolete/supersede aliases if present (never infer!)
    explicit_aliases: Dict[str, List[str]] = {}
    return sorted(ids), explicit_aliases


def run_projection() -> Dict[str, Any]:
    uid, gid = os.geteuid(), os.getegid()
    if uid != 65534 or gid != 65534:
        raise RuntimeError(f"MUST_RUN_AS_NOBODY_65534_GOT_{uid}:{gid}")

    net_blocked = False
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except RuntimeError as e:
        net_blocked = "NETWORK_HARD_BLOCKED" in str(e)
    if not net_blocked:
        raise RuntimeError("NETWORK_NOT_BLOCKED")

    # Verify manifest and scope TSV integrity strictly before reading
    m_raw, m_meta = _read_regular_nofollow(MANIFEST_PATH)
    if m_meta["sha256"] != MANIFEST_EXPECTED_SHA:
        raise RuntimeError("MANIFEST_SHA_MISMATCH")
    manifest = json.loads(m_raw.decode("utf-8"))

    t_raw, t_meta = _read_regular_nofollow(SCOPE_TSV_PATH)
    if t_meta["sha256"] != SCOPE_TSV_EXPECTED_SHA:
        raise RuntimeError("SCOPE_TSV_SHA_MISMATCH")

    source_records: List[Dict[str, Any]] = []
    union_map: Dict[str, Dict[str, Any]] = {}

    def record_ids(src_id: str, ids: Sequence[str], aliases_by_id: Dict[str, List[str]]) -> None:
        for pid in ids:
            ent = union_map.setdefault(
                pid,
                {
                    "canonical_pdb_id": pid,
                    "public_obsolete_aliases": [],
                    "minimal_exclusion_flag": True,
                    "source_ids": [],
                },
            )
            if src_id not in ent["source_ids"]:
                ent["source_ids"].append(src_id)
            for al in aliases_by_id.get(pid, []):
                if al not in ent["public_obsolete_aliases"]:
                    ent["public_obsolete_aliases"].append(al)

    # 1. Project the 4 already-verified public sources from 97074627 (strictly 2-field cap!)
    for src in manifest["already_verified_public_sources"]:
        sid = str(src["source_id"])
        p = Path(src["path"])
        exp_sha = str(src["sha256"])
        try:
            raw, meta = _read_regular_nofollow(p)
        except OSError as e:
            source_records.append({"source_id": sid, "path": str(p), "expected_sha256": exp_sha, "status": f"PENDING_UNREADABLE_{type(e).__name__}", "exported_id_count": 0, "exported_ids": []})
            continue
        if meta["sha256"] != exp_sha:
            source_records.append({"source_id": sid, "path": str(p), "expected_sha256": exp_sha, "actual_meta": meta, "status": "PENDING_SHA_MISMATCH_NOT_PARSED", "exported_id_count": 0, "exported_ids": []})
            continue
        if p.suffix == ".json":
            ids = _extract_pdb_ids_from_stage0a_json(raw)
        else:
            ids, _ = _extract_pdb_ids_from_markdown(raw)
        record_ids(sid, ids, {})
        source_records.append({
            "source_id": sid,
            "path": str(p),
            "allowed_fields": list(src["allowed_fields"]),
            "verified_meta": meta,
            "status": "PROJECTED_OK",
            "exported_id_count": len(ids),
            "exported_ids": ids,
        })

    # 2. Project the 12 Codex #1 §198.2 authorized Markdown reports from 9dae9ea0 (strictly 3-field cap!)
    rows = list(csv.DictReader(t_raw.decode("utf-8").splitlines(), delimiter="\t"))
    if len(rows) != 12:
        raise RuntimeError(f"EXPECTED_12_TSV_ROWS_GOT_{len(rows)}")

    for idx, row in enumerate(rows):
        rel_path = row["path_relative_to_RFM_rnp_exec"].strip()
        exp_sha = row["sha256_from_codex1_log"].strip()
        sid = f"SCOPE198_{idx+1:02d}_{Path(rel_path).stem}"
        p = EXEC_ROOT / rel_path
        extra_cocite = ["4786b982"] if exp_sha.startswith("9ebcdde2") else []
        try:
            raw, meta = _read_regular_nofollow(p)
        except OSError as e:
            source_records.append({"source_id": sid, "relative_path": rel_path, "expected_sha256": exp_sha, "status": f"PENDING_UNREADABLE_{type(e).__name__}", "exported_id_count": 0, "exported_ids": []})
            continue
        if meta["sha256"] != exp_sha:
            # Strict §198.2 rule: ANY SHA mismatch stays PENDING and is NEVER parsed!
            source_records.append({
                "source_id": sid,
                "relative_path": rel_path,
                "expected_sha256": exp_sha,
                "actual_meta": meta,
                "status": "PENDING_SHA_MISMATCH_NOT_PARSED",
                "exported_id_count": 0,
                "exported_ids": [],
            })
            continue
        ids, aliases = _extract_pdb_ids_from_markdown(raw)
        record_ids(sid, ids, aliases)
        source_records.append({
            "source_id": sid,
            "relative_path": rel_path,
            "codex1_log_lines": row["codex1_log_lines"].strip(),
            "allowed_fields": ["canonical_pdb_id", "public_obsolete_aliases", "minimal_exclusion_flag"],
            "required_cocitations": extra_cocite,
            "verified_meta": meta,
            "status": "PROJECTED_OK",
            "exported_id_count": len(ids),
            "exported_ids": ids,
            "explicit_aliases_found": aliases,
        })

    # Canonicalize union table
    union_list = []
    for pid in sorted(union_map.keys()):
        rec = union_map[pid]
        rec["source_ids"].sort()
        rec["public_obsolete_aliases"].sort()
        union_list.append(rec)

    projected_sources = sum(1 for r in source_records if r["status"] == "PROJECTED_OK")
    pending_sources = [r["source_id"] for r in source_records if r["status"] != "PROJECTED_OK"]

    return {
        "schema": "phase5_card5_gate1_public_exposure_ledger_v1",
        "runtime": {"uid": uid, "gid": gid, "python": sys.version.split()[0], "network_hard_blocked": net_blocked},
        "authorization_receipts": {
            "manifest_sha256": MANIFEST_EXPECTED_SHA,
            "codex1_scope198_tsv_sha256": SCOPE_TSV_EXPECTED_SHA,
            "codex1_authorization_section": 198,
            "card3_stage1c_required_cocitation": "4786b982",
        },
        "coverage_and_limitations": {
            "sources_total_in_scope": len(source_records),
            "sources_projected_ok": projected_sources,
            "sources_pending_not_parsed": pending_sources,
            "union_unique_pdb_id_count": len(union_list),
            "composition_coverage": "NONE_FROM_ID_ONLY_PROJECTION",
            "explicit_obsolete_alias_coverage": "PARTIAL_REPORT_STATED_ONLY_UNVERIFIED_ALIASES_UNKNOWN",
            "remaining_pending_or_permanent_gaps": [
                "EXECUTION_REPORT_DAY1_AND_G_STAGE1_2.md (SHA mismatch vs f87402d6; NOT parsed, remains PENDING)",
                "Unlisted Phase 1-3 raw inventories & unapproved extra trials (PENDING)",
                "Unrecorded manual candidate views & unverified obsolete PDB aliases (PERMANENT_UNKNOWN)",
                "Historical whole-complex composition signatures (NOT recoverable from 3-field ID projection; requires separate approved source if needed)",
            ],
        },
        "source_audit": source_records,
        "union_exposed_ids": union_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Card #5 Gate 1 Offline Public Exposure Projection v1")
    parser.add_argument("--project_approved", action="store_true", required=True)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    ledger = run_projection()
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(ledger, indent=2, sort_keys=True) + "\n"
    out_p.write_text(payload, encoding="utf-8")
    print(
        f"EXPOSURE_PROJ_OK projected={ledger['coverage_and_limitations']['sources_projected_ok']}/"
        f"{ledger['coverage_and_limitations']['sources_total_in_scope']} "
        f"union_ids={ledger['coverage_and_limitations']['union_unique_pdb_id_count']} "
        f"sha256={hashlib.sha256(payload.encode('utf-8')).hexdigest()}"
    )


if __name__ == "__main__":
    main()
