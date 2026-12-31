#!/usr/bin/env python3
"""Phase 5 Card #3 Stage-1C: Restricted 9N9C-Only Layer-2 Projection Extractor (v1).

Strictly adheres to:
  - PHASE5_CARD3_STAGE1C_REF_DIAGNOSTIC_PRELOCK_v2.md (c9a3d3bd...)
  - PHASE5_CARD3_STAGE1C_PRELOCK_v2_STAT_ADDENDUM_v2.1.md (209412f0...)
  - Codex #1 §144.1 & §146.1 single-buffer SHA verification and strict output whitelist.

Purpose & Security Contract:
  - When explicitly authorized in the future, reads the multi-target Card #2B dev manifest
    (`eval_sealed_2b/stage1_sealed_manifest.json`, SHA `4cd5ed2c...`) in ONE single byte buffer,
    verifies exact SHA-256 BEFORE JSON parsing, validates `9N9C`'s exact 4-cell grid bijection
    `{pkt_01, pkt_03, pkt_04, pkt_06} -> {P1, P2} x {Clean, PermNull}`, and writes an immutable
    `0444` projection JSON (`9n9c_layer2_projection.json`) containing ONLY whitelisted `9N9C`
    fields — ZERO `8ZQ9`/`8CBO` bytes, ZERO per-restraint native distances, ZERO `Drop1`/`Contam20`/
    `RNA_BP` row tables.
  - Supports explicit authorization modes:
      * `full_9n9c_with_common`: 4-ID grid + `cif_sha256` + `perm_accidental_sat_le_18A_count` +
        `P1/P2` `common_mask_endpoints_by_entity` + `iface_denoms_precheck` (cross-checked vs public summary).
      * `four_labels_only`: strictly 4-ID grid + `cif_sha256` + provenance SHAs (no extra fields).
  - `--smoke_test`: 100% offline, pure-CPU, zero-reference, `nobody`-safe synthetic verification suite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import stat
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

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


def project_9n9c_manifest_core(
    source_manifest_path: Path,
    public_summary_path: Optional[Path],
    *,
    expected_source_sha256: str,
    expected_public_summary_sha256: Optional[str],
    expected_blind_packets_sha256: str,
    auth_mode: str = "full_9n9c_with_common",
    selected_oids: Tuple[str, ...] = EXPECTED_SELECTED_OIDS,
) -> Dict[str, Any]:
    """Single-buffer SHA-verified projection producing a strict whitelisted 9N9C-only dict."""
    _reject_optimized_mode()
    _require(auth_mode in VALID_AUTH_MODES, f"Invalid auth_mode={auth_mode!r}; expected one of {VALID_AUTH_MODES}")
    _require(_is_hex64(expected_source_sha256), f"Bad expected_source_sha256: {expected_source_sha256!r}")
    _require(_is_hex64(expected_blind_packets_sha256), f"Bad expected_blind_packets_sha256: {expected_blind_packets_sha256!r}")
    _require(source_manifest_path.exists(), f"Source manifest not found: {source_manifest_path}")

    # Single-buffer read & SHA-256 verification BEFORE parsing!
    raw_bytes = source_manifest_path.read_bytes()
    actual_sha = _sha256_bytes(raw_bytes)
    _require(actual_sha == expected_source_sha256, f"Source manifest SHA mismatch: {actual_sha} != {expected_source_sha256}")
    manifest = json.loads(raw_bytes.decode("utf-8"))
    _require(isinstance(manifest, dict) and "targets" in manifest, "Malformed source manifest: missing targets")
    _require("9N9C" in manifest["targets"], "Source manifest missing 9N9C entry")
    t9 = manifest["targets"]["9N9C"]
    _require(isinstance(t9, dict), "Malformed 9N9C entry")

    bp_sha = str(t9.get("blind_packets_sha256", ""))
    _require(bp_sha == expected_blind_packets_sha256, f"9N9C blind_packets_sha256 mismatch: {bp_sha} != {expected_blind_packets_sha256}")
    cif_sha = str(t9.get("cif_sha256", ""))
    _require(_is_hex64(cif_sha), f"9N9C cif_sha256 invalid: {cif_sha!r}")

    pub_t9: Optional[Dict[str, Any]] = None
    pub_sha_actual: Optional[str] = None
    if public_summary_path is not None:
        _require(public_summary_path.exists(), f"Public summary not found: {public_summary_path}")
        pub_raw = public_summary_path.read_bytes()
        pub_sha_actual = _sha256_bytes(pub_raw)
        if expected_public_summary_sha256 is not None:
            _require(pub_sha_actual == expected_public_summary_sha256, f"Public summary SHA mismatch: {pub_sha_actual} != {expected_public_summary_sha256}")
        pub = json.loads(pub_raw.decode("utf-8"))
        _require("targets" in pub and "9N9C" in pub["targets"], "Public summary missing targets.9N9C")
        pub_t9 = pub["targets"]["9N9C"]
        _require(str(pub_t9.get("blind_packets_sha256", "")) == expected_blind_packets_sha256, "Public summary blind_packets_sha256 mismatch")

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
        _require((pid, arm) in EXPECTED_4_CELLS, f"Illegal (packet_id, arm_name)=({pid!r}, {arm!r}) for {oid!r}; expected in {sorted(EXPECTED_4_CELLS)}")
        _require((pid, arm) not in seen_cells, f"Duplicate grid cell ({pid}, {arm}) across selected_oids")
        seen_cells.add((pid, arm))
        opaque_to_grid[oid] = {"packet_id": pid, "arm_name": arm}

    _require(seen_cells == EXPECTED_4_CELLS, f"Selected opaque_ids do not form exact 4-cell bijection: got {sorted(seen_cells)}")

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
            common_ep[draw] = {
                side: {str(ek): sorted(int(r) for r in vals) for ek, vals in sorted(cm[side].items())}
                for side in ("prot", "rna")
            }

            ide = pe.get("iface_denoms_precheck")
            _require(isinstance(ide, dict) and len(ide) > 0, f"Missing iface_denoms_precheck on {draw}")
            iface_denoms[draw] = {
                str(ik): {
                    "total": int(iv["total"]),
                    "common_pm2": int(iv["common_pm2"]),
                    "common_pm4": int(iv["common_pm4"]),
                }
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

    # Explicit leak scan (excluding known structural schema key string "Contam20" inside planned_grid_contract only)
    scan_copy = dict(proj)
    scan_copy.pop("planned_grid_contract", None)
    leaks = _recursive_leak_scan(scan_copy, FORBIDDEN_LEAK_TOKENS)
    _require(len(leaks) == 0, f"Projection whitelist violation (leak scan failed): {leaks[:5]}")
    return proj


def write_projection_atomic_0444(out_dir: Path, proj: Dict[str, Any]) -> Dict[str, Any]:
    _reject_optimized_mode()
    _require(not out_dir.exists(), f"Refusing to overwrite existing output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    proj_p = out_dir / "9n9c_layer2_projection.json"
    man_p = out_dir / "PUBLISH_MANIFEST.json"
    try:
        pb = _canonical_json_bytes(proj)
        proj_p.write_bytes(pb)
        os.chmod(proj_p, 0o444)
        manifest = {
            "schema": "phase5_card3_stage1c_projection_manifest_v1",
            "status": "PUBLISHED_0444_VERIFIED",
            "auth_mode": proj["auth_mode"],
            "files": {
                "9n9c_layer2_projection.json": {
                    "mode": "0444",
                    "size_bytes": len(pb),
                    "sha256": _sha256_bytes(pb),
                }
            },
        }
        mb = _canonical_json_bytes(manifest)
        man_p.write_bytes(mb)
        os.chmod(man_p, 0o444)
        verify_published_projection_roundtrip(out_dir)
        return manifest
    except Exception as exc:
        for fp in (proj_p, man_p):
            if fp.exists():
                try:
                    os.chmod(fp, 0o600)
                    fp.unlink()
                except Exception:
                    pass
        fail_p = out_dir / "RUN_FAILED.json"
        fail_b = _canonical_json_bytes({"status": "RUN_FAILED", "error": f"{type(exc).__name__}: {exc}"})
        fail_p.write_bytes(fail_b)
        os.chmod(fail_p, 0o444)
        raise


def verify_published_projection_roundtrip(out_dir: Path) -> Dict[str, Any]:
    _reject_optimized_mode()
    man_p = out_dir / "PUBLISH_MANIFEST.json"
    proj_p = out_dir / "9n9c_layer2_projection.json"
    _require(man_p.exists() and proj_p.exists(), "Missing published projection files")
    for fp in (man_p, proj_p):
        mode = stat.S_IMODE(fp.stat().st_mode)
        _require(mode == 0o444, f"{fp.name} mode={oct(mode)} != 0o444")
    man = json.loads(man_p.read_text())
    _require(man.get("status") == "PUBLISHED_0444_VERIFIED", "Bad manifest status")
    ent = man["files"]["9n9c_layer2_projection.json"]
    raw = proj_p.read_bytes()
    _require(len(raw) == int(ent["size_bytes"]), "Projection size mismatch")
    _require(_sha256_bytes(raw) == str(ent["sha256"]), "Projection SHA mismatch")
    proj = json.loads(raw.decode("utf-8"))
    _require(proj.get("schema") == "phase5_card3_stage1c_9n9c_layer2_projection_v1", "Bad projection schema")
    _require(proj.get("auth_mode") in VALID_AUTH_MODES, "Bad projection auth_mode")
    _require(proj.get("auth_mode") == man.get("auth_mode"), "Manifest/projection auth_mode mismatch")
    _require(tuple(proj.get("selected_opaque_ids", [])) == EXPECTED_SELECTED_OIDS, "Bad selected_opaque_ids")
    cells = {(v["packet_id"], v["arm_name"]) for v in proj["opaque_to_grid"].values()}
    _require(cells == EXPECTED_4_CELLS and len(proj["opaque_to_grid"]) == 4, "Invalid 4-cell bijection in projection")
    if proj["auth_mode"] == "four_labels_only":
        for forbidden_k in ("perm_accidental_sat_le_18A_count", "common_mask_endpoints_by_entity", "iface_denoms_precheck"):
            _require(forbidden_k not in proj, f"Extra unauthorized field {forbidden_k} in four_labels_only mode")
    else:
        for req_k in ("perm_accidental_sat_le_18A_count", "common_mask_endpoints_by_entity", "iface_denoms_precheck"):
            _require(req_k in proj, f"Missing required field {req_k} in full_9n9c_with_common mode")
    scan_copy = dict(proj)
    scan_copy.pop("planned_grid_contract", None)
    leaks = _recursive_leak_scan(scan_copy, FORBIDDEN_LEAK_TOKENS)
    _require(len(leaks) == 0, f"Leak scan failed on readback: {leaks[:5]}")
    return {"roundtrip_ok": True, "auth_mode": proj["auth_mode"], "projection_sha256": ent["sha256"]}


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

    with tempfile.TemporaryDirectory(prefix="stage1c_proj_smoke_") as td:
        tmp = Path(td)
        man_obj, pub_obj, bp_sha = _make_synthetic_multi_target_manifest()
        man_p = tmp / "syn_sealed_manifest.json"
        pub_p = tmp / "syn_public_summary.json"
        man_p.write_bytes(_canonical_json_bytes(man_obj))
        pub_p.write_bytes(_canonical_json_bytes(pub_obj))
        man_sha = _sha256_file(man_p)
        pub_sha = _sha256_file(pub_p)

        # P1: full_9n9c_with_common + atomic 0444 + roundtrip + leak exclusion
        proj_full = project_9n9c_manifest_core(
            man_p, pub_p, expected_source_sha256=man_sha, expected_public_summary_sha256=pub_sha,
            expected_blind_packets_sha256=bp_sha, auth_mode="full_9n9c_with_common",
        )
        out_full = tmp / "out_full"
        write_projection_atomic_0444(out_full, proj_full)
        rt_full = verify_published_projection_roundtrip(out_full)
        raw_text_full = (out_full / "9n9c_layer2_projection.json").read_text()
        for bad in ("8ZQ9", "8CBO", "d_nat_min_A", "Drop1", "RNA_BP"):
            _require(bad not in raw_text_full, f"Leaked {bad} in full projection")
        pos["P1_full_with_common_isolated"] = {"ok": True, "projection_sha256": rt_full["projection_sha256"]}

        # P2: four_labels_only excludes common_mask / perm_acc / iface_denoms
        proj_4 = project_9n9c_manifest_core(
            man_p, pub_p, expected_source_sha256=man_sha, expected_public_summary_sha256=pub_sha,
            expected_blind_packets_sha256=bp_sha, auth_mode="four_labels_only",
        )
        out_4 = tmp / "out_4only"
        write_projection_atomic_0444(out_4, proj_4)
        rt_4 = verify_published_projection_roundtrip(out_4)
        pos["P2_four_labels_only_minimal"] = {"ok": True, "projection_sha256": rt_4["projection_sha256"]}

        # N1: Tampered source SHA rejected before parse
        try:
            project_9n9c_manifest_core(
                man_p, pub_p, expected_source_sha256="0" * 64, expected_public_summary_sha256=pub_sha,
                expected_blind_packets_sha256=bp_sha, auth_mode="full_9n9c_with_common",
            )
            raise AssertionError("N1 failed to reject SHA mismatch")
        except ValueError as exc:
            neg["N1_source_sha_tamper_rejected"] = {"ok": True, "error": str(exc)[:100]}

        # N2: Contam20 in selected_oids rejected fail-closed
        bad_m = json.loads(man_p.read_text())
        bad_m["targets"]["9N9C"]["opaque_to_arm"]["pkt_06"] = {"packet_id": "P1", "arm_name": "Contam20"}
        bad_p = tmp / "bad_contam.json"
        bad_p.write_bytes(_canonical_json_bytes(bad_m))
        try:
            project_9n9c_manifest_core(
                bad_p, pub_p, expected_source_sha256=_sha256_file(bad_p), expected_public_summary_sha256=pub_sha,
                expected_blind_packets_sha256=bp_sha, auth_mode="full_9n9c_with_common",
            )
            raise AssertionError("N2 failed to reject Contam20")
        except ValueError as exc:
            neg["N2_contam20_in_selected_rejected"] = {"ok": True, "error": str(exc)[:100]}

        # N3: Public summary denom mismatch rejected
        bad_pub = json.loads(pub_p.read_text())
        bad_pub["targets"]["9N9C"]["p1_iface_denoms"]["A:C"]["common_pm2"] = 999
        bad_pub_p = tmp / "bad_pub.json"
        bad_pub_p.write_bytes(_canonical_json_bytes(bad_pub))
        try:
            project_9n9c_manifest_core(
                man_p, bad_pub_p, expected_source_sha256=man_sha, expected_public_summary_sha256=_sha256_file(bad_pub_p),
                expected_blind_packets_sha256=bp_sha, auth_mode="full_9n9c_with_common",
            )
            raise AssertionError("N3 failed to reject public denom mismatch")
        except ValueError as exc:
            neg["N3_public_denom_mismatch_rejected"] = {"ok": True, "error": str(exc)[:100]}

        # N4: Existing output dir overwrite refused untouched
        sentinel = (out_full / "PUBLISH_MANIFEST.json").read_bytes()
        try:
            write_projection_atomic_0444(out_full, proj_full)
            raise AssertionError("N4 failed to refuse overwrite")
        except ValueError as exc:
            _require((out_full / "PUBLISH_MANIFEST.json").read_bytes() == sentinel, "N4 mutated existing dir")
            neg["N4_existing_dir_overwrite_rejected"] = {"ok": True, "error": str(exc).replace(str(tmp), "<TMP>")[:100]}

        # N5: python -O rejected with zero writes
        import subprocess
        n5_out = tmp / "n5_proj_opt.json"
        p_n5 = subprocess.run([sys.executable, "-O", str(Path(__file__)), "--smoke_test", "--out_json", str(n5_out)], capture_output=True, text=True)
        _require(p_n5.returncode != 0 and not n5_out.exists(), f"N5 failed: rc={p_n5.returncode}")
        neg["N5_python_O_rejected_zero_writes"] = {"ok": True, "rc": p_n5.returncode}

    res = {
        "schema": "phase5_card3_stage1c_projection_smoke_v1",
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
    ap = argparse.ArgumentParser(description="Stage-1C restricted 9N9C-only Layer-2 manifest projector")
    ap.add_argument("--smoke_test", action="store_true", help="Run zero-reference offline synthetic tests")
    ap.add_argument("--out_json", type=Path, default=None, help="Optional output JSON for --smoke_test")
    ap.add_argument("--project_9n9c_real", action="store_true", help="Authorized single-shot 9N9C projection from 4cd5ed2c")
    ap.add_argument("--out_dir", type=Path, default=None, help="Fresh output directory for --project_9n9c_real")
    ap.add_argument("--auth_mode", type=str, default="full_9n9c_with_common", choices=list(VALID_AUTH_MODES))
    args = ap.parse_args()

    if args.smoke_test:
        res = run_smoke_test(args.out_json)
        print(f"PROJ_SMOKE_PASS=TRUE pos={res['n_pos']} neg={res['n_neg']}")
        return

    if args.project_9n9c_real:
        _install_network_hard_block()
        _require(args.out_dir is not None, "--out_dir required for --project_9n9c_real")
        proj = project_9n9c_manifest_core(
            C2B_DIR / "eval_sealed_2b" / "stage1_sealed_manifest.json",
            C2B_DIR / "stage1_public_packet_summary.json",
            expected_source_sha256=EXPECTED_SOURCE_MANIFEST_SHA256,
            expected_public_summary_sha256=EXPECTED_PUBLIC_SUMMARY_SHA256,
            expected_blind_packets_sha256=EXPECTED_9N9C_BLIND_PACKETS_SHA256,
            auth_mode=args.auth_mode,
        )
        man = write_projection_atomic_0444(args.out_dir, proj)
        print(f"PROJ_REAL_PASS=TRUE auth_mode={args.auth_mode} proj_sha={man['files']['9n9c_layer2_projection.json']['sha256']}")
        return

    ap.error("Specify --smoke_test or --project_9n9c_real")


if __name__ == "__main__":
    main()
