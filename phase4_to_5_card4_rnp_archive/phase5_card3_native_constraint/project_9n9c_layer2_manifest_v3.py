#!/usr/bin/env python3
"""Phase 5 Card #3 Stage-1C: Restricted 9N9C-Only Layer-2 Projection Extractor (v3).

Hardened per Codex #1 §148 & §150:
  - Preserves v1 (`4772f155`) & v2 (`aec0b506`) unmodified.
  - Strict execution ordering & STRICT SINGLE-OPEN of multi-target sealed source (`P65-67`, §150.1):
      1. Reject `-O` and check `not out_dir.exists()` BEFORE opening ANY file (0 opens on existing dir).
      2. Read & SHA-verify `public_summary_path` BEFORE opening `source_manifest_path` (0 source opens on bad public SHA).
      3. Open `source_manifest_path` STRICTLY ONCE (`os.open` -> `os.fstat` -> single-buffer `os.read` -> `os.close`),
         verify exact SHA-256 BEFORE JSON parsing (`open == 1`, `parse == 1`!).
      4. Claim `out_dir` inside a single rollback domain; verify full nested schema, exact key whitelist,
         zero leaks, 0444 readback, public-summary final SHA re-verify, AND `source_manifest_path` pre-commit
         metadata-only `os.stat` check (`dev/ino/mode/uid/gid/size/mtime_ns/ctime_ns` — NEVER a 2nd open or rehash!).
         Any error after claiming `out_dir` rolls back to leave ONLY `0444 RUN_FAILED.json`.
  - `--smoke_test`: zero-reference offline pure-CPU synthetic verification (`nobody`, `CUDA_VISIBLE_DEVICES=''`,
    network-blocked, Python `sys.addaudithook` proving `source_open == 1, parse == 1` on success, `0` on bad
    public SHA / existing dir, rollback on source mutation, 2x byte-identical).
"""
from __future__ import annotations

import argparse
import hashlib
import json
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

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C2B_DIR = ROOT / "RFM_rnp_exec" / "phase5_card2b_sparse_tfg"
C3_DIR = ROOT / "RFM_rnp_exec" / "phase5_card3_native_constraint"

EXPECTED_SOURCE_MANIFEST_SHA256 = "4cd5ed2cb3ffe70aecdb9168dbc8bf5cc16ffc2aa8e168df6662935b92848f8b"
EXPECTED_PUBLIC_SUMMARY_SHA256 = "28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3"
EXPECTED_9N9C_BLIND_PACKETS_SHA256 = "260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4"
EXPECTED_SELECTED_OIDS = ("pkt_01", "pkt_03", "pkt_04", "pkt_06")
EXPECTED_4_CELLS = frozenset({("P1", "Clean"), ("P1", "PermNull"), ("P2", "Clean"), ("P2", "PermNull")})

VALID_AUTH_MODES = ("full_9n9c_with_common", "four_labels_only")
FORBIDDEN_LEAK_TOKENS = ("8ZQ9", "8CBO", "d_nat_min_A", "Drop1", "RNA_BP", "Contam20", "hard_neg", "pos_entity_pairs")

EXACT_KEYS_FOUR_ONLY = frozenset({
    "schema", "auth_mode", "target_pdb", "source_sealed_manifest_sha256",
    "public_summary_sha256", "blind_packets_sha256", "cif_sha256",
    "selected_opaque_ids", "opaque_to_grid", "planned_grid_contract",
})
EXACT_KEYS_FULL_COMMON = EXACT_KEYS_FOUR_ONLY | frozenset({
    "perm_accidental_sat_le_18A_count", "common_mask_endpoints_by_entity", "iface_denoms_precheck",
})


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _reject_optimized_mode() -> None:
    if not __debug__:
        raise RuntimeError("Python optimization (-O / -OO) is strictly forbidden.")


def _install_network_hard_block() -> None:
    class _BlockedSocket(socket.socket):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_OFFLINE_ONLY")

        def connect(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_OFFLINE_ONLY")

    def _blocked_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("URLLIB_HARD_BLOCKED_OFFLINE_ONLY")

    socket.socket = _BlockedSocket  # type: ignore[misc]
    urllib.request.urlopen = _blocked_urlopen  # type: ignore[assignment]


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def _is_hex64(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _stat_meta_from_st(st: os.stat_result) -> Dict[str, Any]:
    return {
        "dev": int(st.st_dev),
        "ino": int(st.st_ino),
        "mode": oct(stat.S_IMODE(st.st_mode)),
        "uid": int(st.st_uid),
        "gid": int(st.st_gid),
        "size_bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "ctime_ns": int(st.st_ctime_ns),
    }


def _stat_sig(p: Path, sha: str) -> Dict[str, Any]:
    d = _stat_meta_from_st(p.stat())
    d["sha256"] = sha
    return d


def _read_single_open_with_fstat(p: Path) -> Tuple[bytes, Dict[str, Any]]:
    """Open `p` STRICTLY ONCE via low-level `os.open`, capture `fstat` metadata on that fd,
    read entire buffer, close fd, and cross-check path `os.stat` (ZERO second open! §150.1).
    """
    fd = os.open(str(p), os.O_RDONLY)
    chunks: List[bytes] = []
    try:
        meta_fd = _stat_meta_from_st(os.fstat(fd))
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
            chunks.append(buf)
        meta_fd_after = _stat_meta_from_st(os.fstat(fd))
    finally:
        os.close(fd)
    _require(meta_fd == meta_fd_after, f"Source metadata changed during single-open read: {p}")
    meta_path = _stat_meta_from_st(p.stat())
    _require(meta_path == meta_fd, f"Source path replaced during single-open read: {p}")
    return b"".join(chunks), meta_fd


def _recursive_leak_scan(obj: Any, forbidden: Tuple[str, ...] = FORBIDDEN_LEAK_TOKENS) -> List[str]:
    hits: List[str] = []

    def _walk(x: Any, path: str) -> None:
        if isinstance(x, Mapping):
            for k, v in x.items():
                ks = str(k)
                for tok in forbidden:
                    if tok in ks:
                        hits.append(f"key:{path}.{ks} contains {tok}")
                _walk(v, f"{path}.{ks}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                _walk(v, f"{path}[{i}]")
        elif isinstance(x, str):
            for tok in forbidden:
                if tok in x:
                    hits.append(f"val:{path} contains {tok}")

    _walk(obj, "$")
    return hits


def validate_projection_schema_strict(
    proj: Mapping[str, Any],
    *,
    expected_auth_mode: Optional[str] = None,
    expected_source_sha256: Optional[str] = None,
    expected_public_summary_sha256: Optional[str] = None,
    expected_blind_packets_sha256: Optional[str] = None,
    expected_cif_sha256: Optional[str] = None,
    expected_selected_oids: Tuple[str, ...] = EXPECTED_SELECTED_OIDS,
) -> None:
    """Strict full-nested schema & exact-key-whitelist validator shared by projector & evaluator."""
    _require(isinstance(proj, Mapping), "Projection must be JSON object")
    _require(proj.get("schema") == "phase5_card3_stage1c_9n9c_layer2_projection_v1", f"Bad projection schema: {proj.get('schema')!r}")
    auth_mode = proj.get("auth_mode")
    _require(auth_mode in VALID_AUTH_MODES, f"Bad projection auth_mode: {auth_mode!r}")
    if expected_auth_mode is not None:
        _require(auth_mode == expected_auth_mode, f"Projection auth_mode mismatch: {auth_mode!r} != {expected_auth_mode!r}")

    exp_keys = EXACT_KEYS_FULL_COMMON if auth_mode == "full_9n9c_with_common" else EXACT_KEYS_FOUR_ONLY
    got_keys = frozenset(proj.keys())
    _require(got_keys == exp_keys, f"Projection key whitelist mismatch for {auth_mode}: extra={sorted(got_keys - exp_keys)} missing={sorted(exp_keys - got_keys)}")

    _require(proj.get("target_pdb") == "9N9C", f"Projection target_pdb mismatch: {proj.get('target_pdb')!r}")
    _require(_is_hex64(proj.get("source_sealed_manifest_sha256")), "Invalid source_sealed_manifest_sha256")
    _require(_is_hex64(proj.get("blind_packets_sha256")), "Invalid blind_packets_sha256")
    _require(_is_hex64(proj.get("cif_sha256")), "Invalid cif_sha256")
    if proj.get("public_summary_sha256") is not None:
        _require(_is_hex64(proj.get("public_summary_sha256")), "Invalid public_summary_sha256")

    if expected_source_sha256 is not None:
        _require(proj["source_sealed_manifest_sha256"] == expected_source_sha256, "Projection source_sealed_manifest_sha256 mismatch")
    if expected_public_summary_sha256 is not None:
        _require(proj["public_summary_sha256"] == expected_public_summary_sha256, "Projection public_summary_sha256 mismatch")
    if expected_blind_packets_sha256 is not None:
        _require(proj["blind_packets_sha256"] == expected_blind_packets_sha256, "Projection blind_packets_sha256 mismatch")
    if expected_cif_sha256 is not None:
        _require(proj["cif_sha256"] == expected_cif_sha256, "Projection cif_sha256 mismatch")

    _require(tuple(proj["selected_opaque_ids"]) == expected_selected_oids, f"selected_opaque_ids mismatch: {proj['selected_opaque_ids']!r}")
    o2g = proj["opaque_to_grid"]
    _require(isinstance(o2g, Mapping) and set(o2g.keys()) == set(expected_selected_oids), f"opaque_to_grid keys != selected_opaque_ids: {list(o2g.keys()) if isinstance(o2g, Mapping) else type(o2g)}")
    cells: Set[Tuple[str, str]] = set()
    for oid in expected_selected_oids:
        ent = o2g[oid]
        _require(isinstance(ent, Mapping) and set(ent.keys()) == {"packet_id", "arm_name"}, f"Malformed opaque_to_grid[{oid!r}] keys")
        cell = (str(ent["packet_id"]), str(ent["arm_name"]))
        _require(cell in EXPECTED_4_CELLS, f"Illegal projected cell {cell} for {oid}")
        _require(cell not in cells, f"Duplicate projected cell {cell}")
        cells.add(cell)
    _require(cells == EXPECTED_4_CELLS, f"opaque_to_grid does not cover exact 4 cells: {sorted(cells)}")

    pgc = proj["planned_grid_contract"]
    _require(
        isinstance(pgc, Mapping)
        and set(pgc.keys()) == {"draws", "selected_arms", "structurally_unselected_arms"}
        and pgc["draws"] == ["P1", "P2"]
        and pgc["selected_arms"] == ["Clean", "PermNull"]
        and pgc["structurally_unselected_arms"] == ["Contam20"],
        f"Malformed planned_grid_contract: {pgc!r}",
    )

    if auth_mode == "full_9n9c_with_common":
        pacc = proj["perm_accidental_sat_le_18A_count"]
        _require(isinstance(pacc, Mapping) and set(pacc.keys()) == {"P1", "P2"}, "Malformed perm_accidental_sat_le_18A_count keys")
        for d in ("P1", "P2"):
            v = pacc[d]
            _require((not isinstance(v, bool)) and isinstance(v, int) and 0 <= v <= 5, f"Invalid perm_acc[{d}]={v!r}")

        cme = proj["common_mask_endpoints_by_entity"]
        _require(isinstance(cme, Mapping) and set(cme.keys()) == {"P1", "P2"}, "Malformed common_mask_endpoints_by_entity keys")
        for d in ("P1", "P2"):
            cd = cme[d]
            _require(isinstance(cd, Mapping) and set(cd.keys()) == {"prot", "rna"}, f"Malformed common_mask[{d}] sides")
            _require(isinstance(cd["prot"], Mapping) and set(cd["prot"].keys()) == {"0"}, f"common_mask[{d}].prot must have exact entity key '0'")
            _require(isinstance(cd["rna"], Mapping) and set(cd["rna"].keys()) == {"1"}, f"common_mask[{d}].rna must have exact entity key '1'")
            for side, ek in (("prot", "0"), ("rna", "1")):
                vals = cd[side][ek]
                _require(isinstance(vals, list) and len(vals) > 0 and all((not isinstance(x, bool)) and isinstance(x, int) and x >= 1 for x in vals),
                         f"Invalid endpoint list in common_mask[{d}][{side}][{ek}]")
                _require(vals == sorted(set(vals)), f"Unsorted/duplicate endpoints in common_mask[{d}][{side}][{ek}]")

        ide = proj["iface_denoms_precheck"]
        _require(isinstance(ide, Mapping) and set(ide.keys()) == {"P1", "P2"}, "Malformed iface_denoms_precheck keys")
        for d in ("P1", "P2"):
            id_d = ide[d]
            _require(isinstance(id_d, Mapping) and len(id_d) >= 2, f"Malformed iface_denoms_precheck[{d}]")
            for ik, iv in id_d.items():
                _require(isinstance(iv, Mapping) and set(iv.keys()) == {"total", "common_pm2", "common_pm4"}, f"Malformed iface_denoms[{d}][{ik}]")
                for fk in ("total", "common_pm2", "common_pm4"):
                    fv = iv[fk]
                    _require((not isinstance(fv, bool)) and isinstance(fv, int) and fv >= 0, f"Invalid {fk}={fv!r} in iface_denoms[{d}][{ik}]")
                _require(iv["common_pm4"] <= iv["common_pm2"] <= iv["total"], f"Non-monotonic denoms in iface_denoms[{d}][{ik}]")

    scan_copy = dict(proj)
    scan_copy.pop("planned_grid_contract", None)
    leaks = _recursive_leak_scan(scan_copy, FORBIDDEN_LEAK_TOKENS)
    _require(len(leaks) == 0, f"Projection leak scan failed: {leaks[:5]}")


def project_9n9c_manifest_core(
    source_manifest_path: Path,
    public_summary_path: Optional[Path],
    *,
    expected_source_sha256: str,
    expected_public_summary_sha256: Optional[str],
    expected_blind_packets_sha256: str,
    auth_mode: str = "full_9n9c_with_common",
    selected_oids: Tuple[str, ...] = EXPECTED_SELECTED_OIDS,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Strict order: validate params & public_summary FIRST -> only then STRICT SINGLE-OPEN
    `source_manifest_path` (`os.open` once + `fstat`), verify exact SHA BEFORE JSON parse!
    Returns `(proj, public_sha_snaps, source_meta_only_snaps)` so pre-commit checks rehash
    public summary but check sealed mixed source strictly via `os.stat` (ZERO 2nd open! §150.1).
    """
    _reject_optimized_mode()
    _require(auth_mode in VALID_AUTH_MODES, f"Invalid auth_mode={auth_mode!r}")
    _require(_is_hex64(expected_source_sha256), f"Bad expected_source_sha256: {expected_source_sha256!r}")
    _require(_is_hex64(expected_blind_packets_sha256), f"Bad expected_blind_packets_sha256: {expected_blind_packets_sha256!r}")

    public_snaps: Dict[str, Dict[str, Any]] = {}
    source_meta_snaps: Dict[str, Dict[str, Any]] = {}

    # Step 1: Validate public_summary FIRST (BEFORE ever opening source_manifest_path!)
    pub_t9: Optional[Dict[str, Any]] = None
    pub_sha_actual: Optional[str] = None
    if public_summary_path is not None:
        _require(public_summary_path.exists(), f"Public summary not found: {public_summary_path}")
        pub_raw = public_summary_path.read_bytes()
        pub_sha_actual = _sha256_bytes(pub_raw)
        if expected_public_summary_sha256 is not None:
            _require(pub_sha_actual == expected_public_summary_sha256, f"Public summary SHA mismatch: {pub_sha_actual} != {expected_public_summary_sha256}")
        public_snaps[str(public_summary_path)] = _stat_sig(public_summary_path, pub_sha_actual)
        pub = json.loads(pub_raw.decode("utf-8"))
        _require(isinstance(pub, dict) and "targets" in pub and "9N9C" in pub["targets"], "Public summary missing targets.9N9C")
        pub_t9 = pub["targets"]["9N9C"]
        _require(str(pub_t9.get("blind_packets_sha256", "")) == expected_blind_packets_sha256, "Public summary blind_packets_sha256 mismatch")

    # Step 2: ONLY NOW open source_manifest_path STRICTLY ONCE & verify exact SHA BEFORE JSON parse!
    _require(source_manifest_path.exists(), f"Source manifest not found: {source_manifest_path}")
    raw_bytes, src_meta = _read_single_open_with_fstat(source_manifest_path)
    actual_sha = _sha256_bytes(raw_bytes)
    _require(actual_sha == expected_source_sha256, f"Source manifest SHA mismatch: {actual_sha} != {expected_source_sha256}")
    source_meta_snaps[str(source_manifest_path)] = src_meta

    manifest = json.loads(raw_bytes.decode("utf-8"))
    _require(isinstance(manifest, dict) and "targets" in manifest and "9N9C" in manifest["targets"], "Malformed source manifest")
    t9 = manifest["targets"]["9N9C"]
    _require(isinstance(t9, dict), "Malformed 9N9C entry")

    bp_sha = str(t9.get("blind_packets_sha256", ""))
    _require(bp_sha == expected_blind_packets_sha256, f"9N9C blind_packets_sha256 mismatch: {bp_sha} != {expected_blind_packets_sha256}")
    cif_sha = str(t9.get("cif_sha256", ""))
    _require(_is_hex64(cif_sha), f"9N9C cif_sha256 invalid: {cif_sha!r}")

    opaque_to_arm = t9.get("opaque_to_arm")
    _require(isinstance(opaque_to_arm, dict), "Missing opaque_to_arm in 9N9C entry")

    opaque_to_grid: Dict[str, Dict[str, str]] = {}
    seen_cells: Set[Tuple[str, str]] = set()
    for oid in selected_oids:
        _require(oid in opaque_to_arm, f"Selected opaque_id {oid!r} missing from opaque_to_arm")
        ent = opaque_to_arm[oid]
        _require(isinstance(ent, dict), f"Malformed opaque_to_arm[{oid!r}]")
        pid = str(ent.get("packet_id", ""))
        arm = str(ent.get("arm_name", ""))
        _require((pid, arm) in EXPECTED_4_CELLS, f"Illegal (packet_id, arm_name)=({pid!r}, {arm!r}) for {oid!r}")
        _require((pid, arm) not in seen_cells, f"Duplicate grid cell ({pid}, {arm})")
        seen_cells.add((pid, arm))
        opaque_to_grid[oid] = {"packet_id": pid, "arm_name": arm}
    _require(seen_cells == EXPECTED_4_CELLS, f"Selected opaque_ids do not form exact 4-cell bijection: {sorted(seen_cells)}")

    proj: Dict[str, Any] = {
        "schema": "phase5_card3_stage1c_9n9c_layer2_projection_v1",
        "auth_mode": auth_mode,
        "target_pdb": "9N9C",
        "source_sealed_manifest_sha256": actual_sha,
        "public_summary_sha256": pub_sha_actual,
        "blind_packets_sha256": bp_sha,
        "cif_sha256": cif_sha,
        "selected_opaque_ids": list(selected_oids),
        "opaque_to_grid": opaque_to_grid,
        "planned_grid_contract": {
            "draws": ["P1", "P2"],
            "selected_arms": ["Clean", "PermNull"],
            "structurally_unselected_arms": ["Contam20"],
        },
    }

    if auth_mode == "full_9n9c_with_common":
        pkts = t9.get("packets")
        _require(isinstance(pkts, dict) and "P1" in pkts and "P2" in pkts, "9N9C entry missing packets P1/P2")
        perm_acc: Dict[str, int] = {}
        common_ep: Dict[str, Dict[str, Dict[str, List[int]]]] = {}
        iface_denoms: Dict[str, Dict[str, Dict[str, int]]] = {}
        for draw in ("P1", "P2"):
            pe = pkts[draw]
            _require(isinstance(pe, dict), f"Malformed packets[{draw}]")
            p_acc = int(pe["arms"]["PermNull"]["accidental_sat_le_18A_count"])
            _require(0 <= p_acc <= 5, f"Out-of-range perm_acc={p_acc} on {draw}")
            perm_acc[draw] = p_acc

            cm = pe.get("common_mask_endpoints_by_entity")
            _require(isinstance(cm, dict) and set(cm.keys()) == {"prot", "rna"}, f"Malformed common_mask_endpoints_by_entity on {draw}")
            _require(set(cm["prot"].keys()) == {"0"} and set(cm["rna"].keys()) == {"1"}, f"Unexpected entity keys in common_mask on {draw}")
            common_ep[draw] = {
                "prot": {"0": sorted({int(r) for r in cm["prot"]["0"]})},
                "rna": {"1": sorted({int(r) for r in cm["rna"]["1"]})},
            }

            ide = pe.get("iface_denoms_precheck")
            _require(isinstance(ide, dict) and len(ide) >= 2, f"Missing iface_denoms_precheck on {draw}")
            iface_denoms[draw] = {
                str(ik): {"total": int(iv["total"]), "common_pm2": int(iv["common_pm2"]), "common_pm4": int(iv["common_pm4"])}
                for ik, iv in sorted(ide.items())
            }
            if pub_t9 is not None:
                pk_pub = f"{draw.lower()}_iface_denoms"
                _require(pub_t9.get(pk_pub) == iface_denoms[draw], f"Public summary {pk_pub} mismatch vs source manifest")
                pa_pub = f"{draw.lower()}_perm_acc_le18"
                _require(int(pub_t9.get(pa_pub)) == perm_acc[draw], f"Public summary {pa_pub} mismatch vs source manifest")

        proj["perm_accidental_sat_le_18A_count"] = perm_acc
        proj["common_mask_endpoints_by_entity"] = common_ep
        proj["iface_denoms_precheck"] = iface_denoms

    validate_projection_schema_strict(
        proj,
        expected_auth_mode=auth_mode,
        expected_source_sha256=actual_sha,
        expected_public_summary_sha256=pub_sha_actual,
        expected_blind_packets_sha256=bp_sha,
        expected_cif_sha256=cif_sha,
        expected_selected_oids=selected_oids,
    )
    return proj, public_snaps, source_meta_snaps


def verify_published_projection_roundtrip(
    out_dir: Path,
    *,
    expected_projection_sha256: Optional[str] = None,
    expected_auth_mode: Optional[str] = None,
) -> Dict[str, Any]:
    _reject_optimized_mode()
    man_p = out_dir / "PUBLISH_MANIFEST.json"
    proj_p = out_dir / "9n9c_layer2_projection.json"
    _require(man_p.exists() and proj_p.exists(), "Missing published projection files")
    dir_entries = {p.name for p in out_dir.iterdir()}
    _require(dir_entries == {"PUBLISH_MANIFEST.json", "9n9c_layer2_projection.json"}, f"Unexpected files in projection dir: {sorted(dir_entries)}")
    for fp in (man_p, proj_p):
        mode = stat.S_IMODE(fp.stat().st_mode)
        _require(mode == 0o444, f"{fp.name} mode={oct(mode)} != 0o444")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    _require(man.get("schema") == "phase5_card3_stage1c_projection_manifest_v1", "Bad projection manifest schema")
    _require(man.get("status") == "PUBLISHED_0444_VERIFIED", "Bad projection manifest status")
    _require(set(man.get("files", {}).keys()) == {"9n9c_layer2_projection.json"}, "Unexpected files in projection manifest")
    ent = man["files"]["9n9c_layer2_projection.json"]
    _require(ent.get("mode") == "0444", "Projection manifest file mode != 0444")

    raw = proj_p.read_bytes()
    actual_sha = _sha256_bytes(raw)
    _require(len(raw) == int(ent["size_bytes"]), "Projection size mismatch")
    _require(actual_sha == str(ent["sha256"]), "Projection SHA mismatch vs manifest")
    if expected_projection_sha256 is not None:
        _require(actual_sha == expected_projection_sha256, f"Projection SHA mismatch vs expected: {actual_sha} != {expected_projection_sha256}")

    proj = json.loads(raw.decode("utf-8"))
    _require(proj.get("auth_mode") == man.get("auth_mode"), "Manifest/projection auth_mode mismatch")
    validate_projection_schema_strict(proj, expected_auth_mode=expected_auth_mode)
    return {"roundtrip_ok": True, "auth_mode": proj["auth_mode"], "projection_sha256": actual_sha}


def execute_projection_atomic_0444(
    out_dir: Path,
    source_manifest_path: Path,
    public_summary_path: Optional[Path],
    *,
    expected_source_sha256: str,
    expected_public_summary_sha256: Optional[str],
    expected_blind_packets_sha256: str,
    auth_mode: str = "full_9n9c_with_common",
    selected_oids: Tuple[str, ...] = EXPECTED_SELECTED_OIDS,
    pre_commit_hook: Optional[Any] = None,
) -> Dict[str, Any]:
    """Strict pre-open exclusivity + staging + post-read snapshot check + atomic rollback!"""
    _reject_optimized_mode()
    # 1. Check output exclusivity BEFORE opening ANY file!
    _require(not out_dir.exists(), f"Refusing to overwrite existing output directory: {out_dir}")

    # 2. Validate inputs & extract whitelisted projection (public_summary verified BEFORE single-open source_manifest!)
    proj, public_snaps, source_meta_snaps = project_9n9c_manifest_core(
        source_manifest_path,
        public_summary_path,
        expected_source_sha256=expected_source_sha256,
        expected_public_summary_sha256=expected_public_summary_sha256,
        expected_blind_packets_sha256=expected_blind_packets_sha256,
        auth_mode=auth_mode,
        selected_oids=selected_oids,
    )

    # 3. Claim out_dir in single rollback domain; verify in private staging dir BEFORE publishing VERIFIED!
    out_dir.mkdir(parents=True, exist_ok=False)
    stage_dir = out_dir / ".staging_proj"
    committed = False
    try:
        stage_dir.mkdir(mode=0o700, exist_ok=False)
        pb = _canonical_json_bytes(proj)
        p_sha = _sha256_bytes(pb)
        st_proj = stage_dir / "9n9c_layer2_projection.json"
        st_proj.write_bytes(pb)
        os.chmod(st_proj, 0o444)

        manifest = {
            "schema": "phase5_card3_stage1c_projection_manifest_v1",
            "status": "PUBLISHED_0444_VERIFIED",
            "auth_mode": proj["auth_mode"],
            "files": {
                "9n9c_layer2_projection.json": {"mode": "0444", "size_bytes": len(pb), "sha256": p_sha}
            },
        }
        mb = _canonical_json_bytes(manifest)
        st_man = stage_dir / "PUBLISH_MANIFEST.json"
        st_man.write_bytes(mb)
        os.chmod(st_man, 0o444)

        # Verify full roundtrip INSIDE private staging dir first
        verify_published_projection_roundtrip(stage_dir, expected_projection_sha256=p_sha, expected_auth_mode=auth_mode)
        if pre_commit_hook is not None:
            pre_commit_hook()

        # Verify public_summary SHA unchanged AND sealed mixed source unchanged via stat ONLY (ZERO 2nd open! §150.1)
        for ps, exp in public_snaps.items():
            p = Path(ps)
            cur = _stat_sig(p, _sha256_file(p))
            _require(cur == exp, f"Public summary mutated during projection ({p})")
        for ps, exp_meta in source_meta_snaps.items():
            p = Path(ps)
            cur_meta = _stat_meta_from_st(p.stat())
            _require(cur_meta == exp_meta, f"Source manifest metadata mutated during projection ({p})")

        # Publish atomically from staging to out_dir and remove staging
        os.replace(st_proj, out_dir / "9n9c_layer2_projection.json")
        os.replace(st_man, out_dir / "PUBLISH_MANIFEST.json")
        stage_dir.rmdir()
        committed = True
        return manifest
    except Exception as exc:
        if not committed:
            if stage_dir.exists():
                for child in stage_dir.iterdir():
                    try:
                        os.chmod(child, 0o600)
                    except Exception:
                        pass
                shutil.rmtree(stage_dir, ignore_errors=True)
            for fn in ("9n9c_layer2_projection.json", "PUBLISH_MANIFEST.json"):
                fp = out_dir / fn
                if fp.exists():
                    try:
                        os.chmod(fp, 0o600)
                        fp.unlink()
                    except Exception:
                        pass
            fail_p = out_dir / "RUN_FAILED.json"
            fail_p.write_bytes(_canonical_json_bytes({"status": "RUN_FAILED", "error": f"{type(exc).__name__}: {exc}"}))
            os.chmod(fail_p, 0o444)
        raise


def _make_synthetic_multi_target_manifest() -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    bp_sha = "a" * 64
    cif_sha = "b" * 64
    manifest = {
        "schema": "synthetic_multi_target_manifest",
        "targets": {
            "9N9C": {
                "pdb": "9N9C",
                "cif_sha256": cif_sha,
                "blind_packets_sha256": bp_sha,
                "opaque_to_arm": {
                    "pkt_01": {"packet_id": "P1", "arm_name": "Clean"},
                    "pkt_03": {"packet_id": "P2", "arm_name": "Clean"},
                    "pkt_04": {"packet_id": "P2", "arm_name": "PermNull"},
                    "pkt_06": {"packet_id": "P1", "arm_name": "PermNull"},
                    "pkt_07": {"packet_id": "P1", "arm_name": "Contam20"},
                    "pkt_11": {"packet_id": "P2", "arm_name": "Contam20"},
                },
                "packets": {
                    "P1": {
                        "arms": {
                            "Clean": {"rows": [{"d_nat_min_A": 8.5, "res_a": 10, "res_b": 5}]},
                            "Drop1": {"rows": []},
                            "Contam20": {"rows": [{"d_nat_min_A": 35.0, "res_a": 99, "res_b": 50}]},
                            "PermNull": {"rows": [{"d_nat_min_A": 25.0}], "accidental_sat_le_18A_count": 0},
                        },
                        "common_mask_endpoints_by_entity": {"prot": {"0": [10, 20, 99]}, "rna": {"1": [5, 15, 50]}},
                        "iface_denoms_precheck": {
                            "A:C": {"total": 20, "common_pm2": 14, "common_pm4": 10},
                            "B:C": {"total": 10, "common_pm2": 7, "common_pm4": 5},
                        },
                    },
                    "P2": {
                        "arms": {
                            "Clean": {"rows": [{"d_nat_min_A": 9.1, "res_a": 30, "res_b": 25}]},
                            "Contam20": {"rows": [{"d_nat_min_A": 36.2, "res_a": 110, "res_b": 60}]},
                            "PermNull": {"rows": [{"d_nat_min_A": 17.5}], "accidental_sat_le_18A_count": 1},
                        },
                        "common_mask_endpoints_by_entity": {"prot": {"0": [30, 40, 110]}, "rna": {"1": [25, 35, 60]}},
                        "iface_denoms_precheck": {
                            "A:C": {"total": 20, "common_pm2": 15, "common_pm4": 11},
                            "B:C": {"total": 10, "common_pm2": 6, "common_pm4": 4},
                        },
                    },
                },
            },
            "8ZQ9": {"pdb": "8ZQ9", "secret": "MUST_NEVER_APPEAR_8ZQ9", "d_nat_min_A": 6.1},
            "8CBO": {"pdb": "8CBO", "secret": "MUST_NEVER_APPEAR_8CBO", "d_nat_min_A": 7.2},
        },
    }
    pub = {
        "targets": {
            "9N9C": {
                "blind_packets_sha256": bp_sha,
                "p1_iface_denoms": manifest["targets"]["9N9C"]["packets"]["P1"]["iface_denoms_precheck"],
                "p2_iface_denoms": manifest["targets"]["9N9C"]["packets"]["P2"]["iface_denoms_precheck"],
                "p1_perm_acc_le18": 0,
                "p2_perm_acc_le18": 1,
            }
        }
    }
    return manifest, pub, bp_sha


def run_smoke_test(out_json: Optional[Path] = None) -> Dict[str, Any]:
    _reject_optimized_mode()
    _install_network_hard_block()
    pos: Dict[str, Any] = {}
    neg: Dict[str, Any] = {}

    # Python audit hook verifying exact OS open() count on mixed source manifest (§150.1)!
    watch_state: Dict[str, Any] = {"target": None, "opens": 0}

    def _audit_open_hook(event: str, args: Tuple[Any, ...]) -> None:
        if event == "open" and watch_state["target"] is not None and len(args) >= 1:
            try:
                p_arg = os.fspath(args[0])
                if str(p_arg) == watch_state["target"]:
                    watch_state["opens"] += 1
            except TypeError:
                pass

    sys.addaudithook(_audit_open_hook)

    with tempfile.TemporaryDirectory(prefix="stage1c_proj_v3_smoke_") as td:
        tmp = Path(td)
        man_obj, pub_obj, bp_sha = _make_synthetic_multi_target_manifest()
        man_p = tmp / "syn_sealed_manifest.json"
        pub_p = tmp / "syn_public_summary.json"
        man_p.write_bytes(_canonical_json_bytes(man_obj))
        pub_p.write_bytes(_canonical_json_bytes(pub_obj))
        man_sha = _sha256_file(man_p)
        pub_sha = _sha256_file(pub_p)

        # Wrap json.loads transiently to verify exact source parse count == 1!
        orig_json_loads = json.loads
        parse_state = {"source_parses": 0}

        def _counting_loads(s: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(s, (str, bytes)) and ("synthetic_multi_target_manifest" in (s if isinstance(s, str) else s.decode("utf-8", errors="ignore"))):
                parse_state["source_parses"] += 1
            return orig_json_loads(s, *args, **kwargs)

        # P1: full_9n9c_with_common -> STRICTLY source_opens == 1, source_parses == 1!
        out_full = tmp / "out_full"
        watch_state["target"] = str(man_p)
        watch_state["opens"] = 0
        parse_state["source_parses"] = 0
        json.loads = _counting_loads  # type: ignore[assignment]
        try:
            m_full = execute_projection_atomic_0444(
                out_full, man_p, pub_p,
                expected_source_sha256=man_sha, expected_public_summary_sha256=pub_sha,
                expected_blind_packets_sha256=bp_sha, auth_mode="full_9n9c_with_common",
            )
        finally:
            json.loads = orig_json_loads  # type: ignore[assignment]
            watch_state["target"] = None
        _require(watch_state["opens"] == 1 and parse_state["source_parses"] == 1,
                 f"P1 mixed-source open/parse count must be (1, 1), got ({watch_state['opens']}, {parse_state['source_parses']})")
        rt_full = verify_published_projection_roundtrip(out_full, expected_projection_sha256=m_full["files"]["9n9c_layer2_projection.json"]["sha256"], expected_auth_mode="full_9n9c_with_common")
        raw_full = (out_full / "9n9c_layer2_projection.json").read_text()
        for bad in ("8ZQ9", "8CBO", "d_nat_min_A", "Drop1", "RNA_BP"):
            _require(bad not in raw_full, f"Leaked {bad}")
        pos["P1_full_with_common_single_open"] = {
            "ok": True, "source_opens": watch_state["opens"], "source_parses": parse_state["source_parses"],
            "projection_sha256": rt_full["projection_sha256"],
        }

        # P2: four_labels_only -> STRICTLY source_opens == 1, source_parses == 1!
        out_4 = tmp / "out_4only"
        watch_state["target"] = str(man_p)
        watch_state["opens"] = 0
        parse_state["source_parses"] = 0
        json.loads = _counting_loads  # type: ignore[assignment]
        try:
            m_4 = execute_projection_atomic_0444(
                out_4, man_p, pub_p,
                expected_source_sha256=man_sha, expected_public_summary_sha256=pub_sha,
                expected_blind_packets_sha256=bp_sha, auth_mode="four_labels_only",
            )
        finally:
            json.loads = orig_json_loads  # type: ignore[assignment]
            watch_state["target"] = None
        _require(watch_state["opens"] == 1 and parse_state["source_parses"] == 1,
                 f"P2 mixed-source open/parse count must be (1, 1), got ({watch_state['opens']}, {parse_state['source_parses']})")
        rt_4 = verify_published_projection_roundtrip(out_4, expected_projection_sha256=m_4["files"]["9n9c_layer2_projection.json"]["sha256"], expected_auth_mode="four_labels_only")
        pos["P2_four_labels_only_single_open"] = {
            "ok": True, "source_opens": watch_state["opens"], "source_parses": parse_state["source_parses"],
            "projection_sha256": rt_4["projection_sha256"],
        }

        # N1: Existing dir refused with ZERO opens of existing source manifest (verified via audit hook!)
        sent = (out_full / "PUBLISH_MANIFEST.json").read_bytes()
        watch_state["target"] = str(man_p)
        watch_state["opens"] = 0
        try:
            execute_projection_atomic_0444(
                out_full, man_p, pub_p,
                expected_source_sha256=man_sha, expected_public_summary_sha256=pub_sha,
                expected_blind_packets_sha256=bp_sha, auth_mode="full_9n9c_with_common",
            )
            raise AssertionError("N1 failed to check out_dir before opening inputs")
        except ValueError as exc:
            _require(watch_state["opens"] == 0 and "Refusing to overwrite" in str(exc) and (out_full / "PUBLISH_MANIFEST.json").read_bytes() == sent, f"N1 wrong: opens={watch_state['opens']} err={exc}")
            neg["N1_existing_dir_zero_source_opens"] = {"ok": True, "source_opens": watch_state["opens"], "error": str(exc).replace(str(tmp), "<TMP>")[:100]}
        finally:
            watch_state["target"] = None

        # N2: Bad public summary SHA fails with ZERO opens of existing source manifest (verified via audit hook!)
        watch_state["target"] = str(man_p)
        watch_state["opens"] = 0
        try:
            execute_projection_atomic_0444(
                tmp / "out_n2_never_created", man_p, pub_p,
                expected_source_sha256=man_sha, expected_public_summary_sha256="0" * 64,
                expected_blind_packets_sha256=bp_sha, auth_mode="full_9n9c_with_common",
            )
            raise AssertionError("N2 failed to reject bad public SHA before opening source")
        except ValueError as exc:
            _require(watch_state["opens"] == 0 and "Public summary SHA mismatch" in str(exc) and not (tmp / "out_n2_never_created").exists(), f"N2 wrong: opens={watch_state['opens']} err={exc}")
            neg["N2_bad_public_sha_zero_source_opens_no_dir"] = {"ok": True, "source_opens": watch_state["opens"], "error": str(exc)[:100]}
        finally:
            watch_state["target"] = None

        # N3: Tampered source SHA rejected before parse & no output dir created
        try:
            execute_projection_atomic_0444(
                tmp / "out_n3_never_created", man_p, pub_p,
                expected_source_sha256="0" * 64, expected_public_summary_sha256=pub_sha,
                expected_blind_packets_sha256=bp_sha, auth_mode="full_9n9c_with_common",
            )
            raise AssertionError("N3 failed")
        except ValueError as exc:
            _require(not (tmp / "out_n3_never_created").exists(), "N3 created out_dir")
            neg["N3_source_sha_tamper_rejected"] = {"ok": True, "error": str(exc)[:100]}

        # N4: Contam20 in selected_oids rejected fail-closed
        bad_m = json.loads(man_p.read_text())
        bad_m["targets"]["9N9C"]["opaque_to_arm"]["pkt_06"] = {"packet_id": "P1", "arm_name": "Contam20"}
        bad_p = tmp / "bad_contam.json"
        bad_p.write_bytes(_canonical_json_bytes(bad_m))
        try:
            execute_projection_atomic_0444(
                tmp / "out_n4", bad_p, pub_p,
                expected_source_sha256=_sha256_file(bad_p), expected_public_summary_sha256=pub_sha,
                expected_blind_packets_sha256=bp_sha, auth_mode="full_9n9c_with_common",
            )
            raise AssertionError("N4 failed")
        except ValueError as exc:
            neg["N4_contam20_in_selected_rejected"] = {"ok": True, "error": str(exc)[:100]}

        # N5: Pre-commit source mutation caught via os.stat ONLY (0 second opens!) -> rolls back to ONLY 0444 RUN_FAILED.json!
        man_n5 = tmp / "man_n5.json"
        man_n5.write_bytes(man_p.read_bytes())
        out_n5 = tmp / "out_n5_rollback"
        watch_state["target"] = str(man_n5)
        watch_state["opens"] = 0
        def _mut_n5() -> None:
            watch_state["target"] = None  # don't count our own test-hook write as a projector open
            man_n5.write_bytes(b"MUTATED")
            watch_state["target"] = str(man_n5)
        try:
            execute_projection_atomic_0444(
                out_n5, man_n5, pub_p,
                expected_source_sha256=man_sha, expected_public_summary_sha256=pub_sha,
                expected_blind_packets_sha256=bp_sha, auth_mode="full_9n9c_with_common",
                pre_commit_hook=_mut_n5,
            )
            raise AssertionError("N5 failed to catch source mutation")
        except ValueError as exc:
            rem = sorted(p.name for p in out_n5.iterdir())
            _require(watch_state["opens"] == 1 and rem == ["RUN_FAILED.json"] and stat.S_IMODE((out_n5 / "RUN_FAILED.json").stat().st_mode) == 0o444,
                     f"N5 bad rollback: opens={watch_state['opens']} rem={rem}")
            neg["N5_precommit_source_mutation_rollback_single_open"] = {"ok": True, "source_opens": watch_state["opens"], "remaining_files": rem}
        finally:
            watch_state["target"] = None

        # N6: Extra key injected into published projection rejected by strict roundtrip validator!
        bad_rt_dir = tmp / "out_n6_extra"
        bad_rt_dir.mkdir()
        pj = json.loads((out_4 / "9n9c_layer2_projection.json").read_text())
        pj["extra_unauthorized_field"] = 123
        pb6 = _canonical_json_bytes(pj)
        (bad_rt_dir / "9n9c_layer2_projection.json").write_bytes(pb6)
        os.chmod(bad_rt_dir / "9n9c_layer2_projection.json", 0o444)
        mb6 = _canonical_json_bytes({
            "schema": "phase5_card3_stage1c_projection_manifest_v1", "status": "PUBLISHED_0444_VERIFIED",
            "auth_mode": "four_labels_only",
            "files": {"9n9c_layer2_projection.json": {"mode": "0444", "size_bytes": len(pb6), "sha256": _sha256_bytes(pb6)}},
        })
        (bad_rt_dir / "PUBLISH_MANIFEST.json").write_bytes(mb6)
        os.chmod(bad_rt_dir / "PUBLISH_MANIFEST.json", 0o444)
        try:
            verify_published_projection_roundtrip(bad_rt_dir)
            raise AssertionError("N6 failed to reject extra key")
        except ValueError as exc:
            neg["N6_extra_key_rejected_on_roundtrip"] = {"ok": True, "error": str(exc)[:100]}

        # N7: python -O rejected with zero writes
        n7_out = tmp / "n7_opt.json"
        p_n7 = subprocess.run([sys.executable, "-O", str(Path(__file__)), "--smoke_test", "--out_json", str(n7_out)], capture_output=True, text=True)
        _require(p_n7.returncode != 0 and not n7_out.exists(), f"N7 failed: rc={p_n7.returncode}")
        neg["N7_python_O_rejected_zero_writes"] = {"ok": True, "rc": p_n7.returncode}

    res = {
        "schema": "phase5_card3_stage1c_projection_smoke_v3",
        "script_sha256": _sha256_file(Path(__file__)),
        "uid": os.getuid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "n_pos": len(pos),
        "n_neg": len(neg),
        "all_passed": True,
        "positive": pos,
        "negative": neg,
    }
    if out_json is not None:
        _require(not out_json.exists(), f"Refusing to overwrite {out_json}")
        out_json.write_bytes(_canonical_json_bytes(res))
        os.chmod(out_json, 0o444)
    return res


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Stage-1C restricted 9N9C-only Layer-2 manifest projector v3")
    ap.add_argument("--smoke_test", action="store_true", help="Run zero-reference offline synthetic tests")
    ap.add_argument("--out_json", type=Path, default=None, help="Optional output JSON for --smoke_test")
    ap.add_argument("--project_9n9c_real", action="store_true", help="Authorized single-shot 9N9C projection from 4cd5ed2c")
    ap.add_argument("--out_dir", type=Path, default=None, help="Fresh output directory for --project_9n9c_real")
    ap.add_argument("--auth_mode", type=str, default="full_9n9c_with_common", choices=list(VALID_AUTH_MODES))
    args = ap.parse_args()

    if args.smoke_test:
        res = run_smoke_test(args.out_json)
        print(f"PROJ_V3_SMOKE_PASS=TRUE pos={res['n_pos']} neg={res['n_neg']}")
        return

    if args.project_9n9c_real:
        _install_network_hard_block()
        _require(args.out_dir is not None, "--out_dir required for --project_9n9c_real")
        man = execute_projection_atomic_0444(
            args.out_dir,
            C2B_DIR / "eval_sealed_2b" / "stage1_sealed_manifest.json",
            C2B_DIR / "stage1_public_packet_summary.json",
            expected_source_sha256=EXPECTED_SOURCE_MANIFEST_SHA256,
            expected_public_summary_sha256=EXPECTED_PUBLIC_SUMMARY_SHA256,
            expected_blind_packets_sha256=EXPECTED_9N9C_BLIND_PACKETS_SHA256,
            auth_mode=args.auth_mode,
        )
        print(f"PROJ_V3_REAL_PASS=TRUE auth_mode={args.auth_mode} proj_sha={man['files']['9n9c_layer2_projection.json']['sha256']}")
        return

    ap.error("Specify --smoke_test or --project_9n9c_real")


if __name__ == "__main__":
    main()
